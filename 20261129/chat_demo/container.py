"""依赖组装（简单 Composition Root）。

职责：
    根据 Settings 创建嵌入模型、语义示例选择器、提示词构建器、ChatOllama、
    SQLite 记忆仓储，并注入 ChatService。
输入：
    Settings（含模型名、Ollama 地址、DB 路径、历史/示例/输出上限等）。
输出：
    装配完成、可直接处理聊天请求的 ChatService 实例。
依赖：
    langchain_community.FAISS；SemanticSimilarityExampleSelector；
    langchain_ollama.ChatOllama/OllamaEmbeddings；本包 prompts、repositories、services。
"""

from __future__ import annotations
from langchain_community.vectorstores import FAISS
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
# ChatOllama：对话模型；OllamaEmbeddings：文本向量化
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 运行配置
from day2.chat_demo.config import Settings
# 把示例、历史、系统规则拼成 ChatPrompt
from day2.chat_demo.prompts.builder import ChatPromptBuilder
# 语义检索用的静态示例库
from day2.chat_demo.prompts.examples import SEMANTIC_EXAMPLES
# 按 user_id + session_id 持久化对话
from day2.chat_demo.repositories.memory import SqliteChatMemoryRepository
# 对外业务编排入口
from day2.chat_demo.services.chat_service import ChatService


def create_chat_service(settings: Settings) -> ChatService:
    """把基础设施对象接线成 ChatService，集中管理「谁依赖谁」。"""
    # 嵌入客户端：把示例与用户问题编成向量，供相似度选择
    embeddings = OllamaEmbeddings(
        # 使用配置中的嵌入模型
        model=settings.embedding_model,
        # 指向本机或远程 Ollama
        base_url=settings.ollama_base_url,
    )
    # 用示例集构建选择器；首次会调用嵌入模型为示例建索引
    selector = SemanticSimilarityExampleSelector.from_examples(
        # 静态风格示例，不是真实用户记忆
        examples=SEMANTIC_EXAMPLES,
        # 上面创建的嵌入模型
        embeddings=embeddings,
        # 用 FAISS 存向量并做近邻检索
        vectorstore_cls=FAISS,
        # 每次选 k 条最相似示例
        k=settings.semantic_example_count,
    )
    # 提示词构建器只依赖选择器协议，不直接碰 Ollama/DB
    prompt_builder = ChatPromptBuilder(selector)

    # 聊天模型：低温度偏稳定；关闭 reasoning 以适配本 demo 的直接回答风格
    model = ChatOllama(
        # 对话模型名
        model=settings.chat_model,
        # Ollama 服务地址
        base_url=settings.ollama_base_url,
        # 较低温度，减少胡编，利于 demo 演示
        temperature=0.2,
        # nucleus sampling，与温度配合控制多样性
        top_p=0.9,
        # 上下文窗口：容纳系统提示、示例与历史
        num_ctx=32_768,
        # 单次回答长度上限
        num_predict=settings.max_output_tokens,
        # 关闭额外推理链输出，保持回复简洁
        reasoning=False,
    )
    # SQLite 仓储：按路径打开/创建库文件
    memory_repository = SqliteChatMemoryRepository(
        settings.memory_db_path
    )
    # 注入全部协作对象，并限制拼进提示词的历史条数
    return ChatService(
        # 负责选示例 + 组 prompt
        prompt_builder=prompt_builder,
        # 负责真正生成回复
        model=model,
        # 负责读写会话记忆
        memory_repository=memory_repository,
        # 每次最多取多少条历史参与生成
        history_limit=settings.history_limit,
    )
