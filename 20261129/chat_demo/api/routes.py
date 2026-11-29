"""聊天相关 REST 路由。

职责：
    暴露发消息、查历史、清历史三个接口，并把 HTTP 层错误映射为合适状态码。
输入：
    路径参数 / JSON 体（经 schemas 校验）；Depends 注入的 ChatService。
输出：
    ChatResponse / HistoryResponse / ClearHistoryResponse；模型故障时 503。
依赖：
    fastapi；api.dependencies、api.schemas；services.chat_service。
"""

# 推迟注解求值
from __future__ import annotations

# APIRouter：分组路由；Depends：依赖注入；HTTPException：业务转 HTTP 错误
from fastapi import APIRouter, Depends, HTTPException, status

# 从 app.state 取 ChatService
from day2.chat_demo.api.dependencies import get_chat_service
# 请求/响应模型
from day2.chat_demo.api.schemas import (
    ChatRequest,
    ChatResponse,
    ClearHistoryResponse,
    ExampleItem,
    HistoryResponse,
    MessageItem,
)
# 业务异常与服务接口
from day2.chat_demo.services.chat_service import (
    ChatPipelineError,
    ChatService,
)


# 统一前缀 /api/v1，OpenAPI 归到 chat 标签
router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    # 自动校验并解析 JSON 体
    payload: ChatRequest,
    # 注入已初始化的聊天服务
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """处理一轮用户消息：选示例、带历史生成、落库，并返回回复。"""
    try:
        # 调用领域服务完成完整聊天流水线
        result = await service.chat(
            # 多用户隔离键
            user_id=payload.user_id,
            # 多会话隔离键
            session_id=payload.session_id,
            # 本轮用户文本
            message=payload.message,
        )
    except ChatPipelineError as exc:
        # 模型/示例选择失败对客户端表现为服务暂不可用
        raise HTTPException(
            # 503：依赖（Ollama）侧问题，而非请求格式错误
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            # 给用户可操作的中文提示
            detail="模型服务暂时不可用，请确认 Ollama 和模型名称。",
        ) from exc

    # 把领域结果映射为 HTTP 响应模型
    return ChatResponse(
        # 回显用户 ID
        user_id=payload.user_id,
        # 回显会话 ID
        session_id=payload.session_id,
        # 助手回复正文
        reply=result.reply,
        # 将 dict 示例转为 ExampleItem，保证响应 schema 稳定
        used_examples=[
            ExampleItem(**example) for example in result.used_examples
        ],
        # 本轮使用的历史条数，便于调试上下文是否生效
        history_messages_used=result.history_messages_used,
    )


@router.get(
    # RESTful：资源定位到某用户某会话的历史
    "/users/{user_id}/sessions/{session_id}/history",
    response_model=HistoryResponse,
)
async def get_history(
    # 路径中的用户 ID
    user_id: str,
    # 路径中的会话 ID
    session_id: str,
    # 注入聊天服务
    service: ChatService = Depends(get_chat_service),
) -> HistoryResponse:
    """返回指定用户会话的历史消息（条数受 history_limit 约束）。"""
    # 委托服务层读仓储（含线程卸载）
    messages = await service.get_history(user_id, session_id)
    # 组装响应，并把仓储对象转为 API 模型
    return HistoryResponse(
        user_id=user_id,
        session_id=session_id,
        messages=[
            MessageItem(
                # 角色原样传递
                role=message.role,
                # 文本内容
                content=message.content,
                # 创建时间 ISO 字符串
                created_at=message.created_at,
            )
            # 按服务返回的时间正序逐条转换
            for message in messages
        ],
    )


@router.delete(
    # 与 GET 同一资源路径，语义为删除该会话历史
    "/users/{user_id}/sessions/{session_id}/history",
    response_model=ClearHistoryResponse,
)
async def clear_history(
    # 要清空的用户
    user_id: str,
    # 要清空的会话
    session_id: str,
    # 注入聊天服务
    service: ChatService = Depends(get_chat_service),
) -> ClearHistoryResponse:
    """删除指定会话全部消息，不影响同用户其他会话。"""
    # 返回删除行数，便于客户端确认是否清干净
    deleted_messages = await service.clear_history(user_id, session_id)
    # 组装确认响应
    return ClearHistoryResponse(
        user_id=user_id,
        session_id=session_id,
        deleted_messages=deleted_messages,
    )
