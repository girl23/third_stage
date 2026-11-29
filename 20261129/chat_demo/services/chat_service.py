"""聊天业务编排服务。

职责：
    在会话锁保护下：读历史 → 建提示词 → 调模型 → 写回记忆；并提供查/清历史。
输入：
    构造时注入 prompt_builder、model、memory_repository、history_limit；
    chat/get_history/clear_history 接收 user_id、session_id（及 message）。
输出：
    ChatResult / MemoryMessage 列表 / 删除行数；流水线失败抛 ChatPipelineError。
依赖：
    asyncio、logging；langchain_core.messages.AIMessage；prompts.builder；repositories.memory。
"""

# 推迟注解求值
from __future__ import annotations

# 会话锁与 to_thread：把阻塞 IO/CPU 丢到线程池，避免卡住事件循环
import asyncio
# 记录失败堆栈与成功摘要
import logging
# 不可变结果对象
from dataclasses import dataclass
# Any：兼容 LangChain 多样输入；Protocol：模型鸭子类型
from typing import Any, Protocol

# 模型异步调用的返回消息类型
from langchain_core.messages import AIMessage

# 提示词构建器
from day2.chat_demo.prompts.builder import ChatPromptBuilder
# 记忆仓储协议与消息模型
from day2.chat_demo.repositories.memory import (
    ChatMemoryRepository,
    MemoryMessage,
)


# 本模块专用 logger，便于按名字过滤日志
logger = logging.getLogger(__name__)


class ChatModel(Protocol):
    """聊天模型协议：只要提供 ainvoke 即可，生产用 ChatOllama，测试用 FakeModel。"""

    async def ainvoke(
        self,
        # 通常为 ChatPromptValue 或消息列表
        input: Any,
        # 可选运行配置
        config: Any = None,
        # 透传其余关键字参数
        **kwargs: Any,
    ) -> AIMessage: ...


class ChatPipelineError(RuntimeError):
    """提示词选择或模型生成失败时抛出，供 API 层映射为 503。"""


@dataclass(frozen=True, slots=True)
class ChatResult:
    """一轮聊天的领域结果，供路由转换为 HTTP 响应。"""

    # 助手回复纯文本
    reply: str
    # 本轮选用的 few-shot 示例
    used_examples: tuple[dict[str, str], ...]
    # 拼进提示词的历史消息条数
    history_messages_used: int


class ChatService:
    """协调「隔离记忆 + 提示词 + 生成」，并按会话串行化写路径。"""

    def __init__(
        self,
        # 负责组 prompt
        prompt_builder: ChatPromptBuilder,
        # 负责生成
        model: ChatModel,
        # 负责持久化
        memory_repository: ChatMemoryRepository,
        # 每次最多取多少条历史
        history_limit: int,
    ) -> None:
        # 保存协作对象
        self._prompt_builder = prompt_builder
        self._model = model
        self._memory_repository = memory_repository
        self._history_limit = history_limit
        # 每个 (user_id, session_id) 一把锁，防止同会话并发读写交错
        self._session_locks: dict[tuple[str, str], asyncio.Lock] = {}

    def _lock_for(self, user_id: str, session_id: str) -> asyncio.Lock:
        """懒创建并返回指定会话的 asyncio.Lock。"""
        # 复合键保证不同用户即使 session 同名也不互斥
        key = (user_id, session_id)
        # 已有则复用，保持同一会话互斥
        lock = self._session_locks.get(key)
        if lock is None:
            # 首次访问该会话时创建锁
            lock = asyncio.Lock()
            self._session_locks[key] = lock
        return lock

    async def chat(
        self,
        user_id: str,
        session_id: str,
        message: str,
    ) -> ChatResult:
        """完成一轮对话：读历史、生成回复、原子写入用户与助手消息。"""
        # 同会话串行，避免「读到半截历史」或「写乱顺序」
        async with self._lock_for(user_id, session_id):
            # SQLite 同步 API 放到线程池，避免阻塞事件循环
            history = await asyncio.to_thread(
                self._memory_repository.get_history,
                user_id,
                session_id,
                self._history_limit,
            )

            try:
                # 选示例 + 组 prompt 也可能含同步嵌入调用，同样卸到线程
                prompt_result = await asyncio.to_thread(
                    self._prompt_builder.build,
                    message,
                    history,
                )
                # 异步调用本地/远程模型生成回复
                response = await self._model.ainvoke(prompt_result.prompt)
            except Exception as exc:
                # 记录完整堆栈，便于排查 Ollama/网络/嵌入问题
                logger.exception(
                    "chat pipeline failed user_id=%s session_id=%s",
                    user_id,
                    session_id,
                )
                # 对上层隐藏细节，统一成可映射 HTTP 的领域异常
                raise ChatPipelineError(
                    "Failed to select examples or generate a model response"
                ) from exc

            # 把 AIMessage.content（可能是 str 或分块 list）规整为纯文本
            reply = _content_to_text(response.content)
            # 空回复视为失败，避免把空助手消息写入历史
            if not reply:
                raise ChatPipelineError("The model returned an empty response")

            # 成功后落库本轮交换，供后续轮次作为上下文
            await asyncio.to_thread(
                self._memory_repository.append_exchange,
                user_id,
                session_id,
                message,
                reply,
            )

        # 锁外打成功日志，减少持锁时间
        logger.info(
            "chat completed user_id=%s session_id=%s history_messages=%d",
            user_id,
            session_id,
            len(history),
        )
        # 组装领域结果返回给 API
        return ChatResult(
            reply=reply,
            used_examples=prompt_result.used_examples,
            history_messages_used=len(history),
        )

    async def get_history(
        self,
        user_id: str,
        session_id: str,
    ) -> list[MemoryMessage]:
        """只读查询会话历史；条数受构造时 history_limit 限制。"""
        # 只读路径不抢写锁，降低读延迟（写路径自带锁保护一致性）
        return await asyncio.to_thread(
            self._memory_repository.get_history,
            user_id,
            session_id,
            self._history_limit,
        )

    async def clear_history(self, user_id: str, session_id: str) -> int:
        """清空指定会话；与 chat 共用锁，避免清的同时有人写入。"""
        async with self._lock_for(user_id, session_id):
            return await asyncio.to_thread(
                self._memory_repository.clear_session,
                user_id,
                session_id,
            )


def _content_to_text(content: Any) -> str:
    """把模型返回的 content 统一成去首尾空白的纯文本字符串。"""
    # 最常见：直接字符串
    if isinstance(content, str):
        return content.strip()

    # 部分模型返回分块列表（字符串或 {"text": ...}）
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            # 块本身是字符串则直接收集
            if isinstance(block, str):
                text_parts.append(block)
            # 块是字典时尝试取 text 字段
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        # 多块用换行拼接，保持可读性
        return "\n".join(text_parts).strip()

    # 其他类型尽量 str()；None 则空串
    return str(content).strip() if content is not None else ""
