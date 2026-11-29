"""FastAPI 应用工厂与 ASGI 入口。

职责：
    创建 FastAPI 应用、注册生命周期钩子与路由，并暴露模块级 `app` 供 uvicorn 加载。
输入：
    可选的 `service_factory`（测试时可注入假服务）；生命周期内读取 Settings。
输出：
    FastAPI 应用实例；`/health` 返回服务状态与模型名；业务路由由 api.routes 提供。
依赖：
    fastapi；logging；day2.chat_demo.api.routes、config、container、services.chat_service。
"""

# 推迟注解求值，避免循环引用与前向引用问题
from __future__ import annotations

# 配置根日志，便于观察启动与请求处理过程
import logging
# AsyncIterator：lifespan 异步生成器类型；Callable：服务工厂签名
from collections.abc import AsyncIterator, Callable
# 将启动/关闭逻辑写成 async context manager，接入 FastAPI lifespan
from contextlib import asynccontextmanager

# FastAPI 应用本体；Request 用于健康检查读取 app.state
from fastapi import FastAPI, Request

# 业务 API 路由（聊天、历史查询与清理）
from day2.chat_demo.api.routes import router
# 环境配置数据类
from day2.chat_demo.config import Settings
# 生产环境默认：组装真实 ChatService（Ollama + SQLite + 提示词）
from day2.chat_demo.container import create_chat_service
# 聊天编排服务类型，用于工厂与 app.state 注解
from day2.chat_demo.services.chat_service import ChatService


# 统一日志格式，方便本地排查；INFO 足够覆盖关键生命周期事件
logging.basicConfig(
    # 信息级别：既有启动信息，又不过于嘈杂
    level=logging.INFO,
    # 时间 + 级别 + logger 名 + 消息，便于过滤
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

# 服务工厂类型别名：输入 Settings，输出 ChatService（或测试替身）
ServiceFactory = Callable[[Settings], ChatService]


def create_app(
    # 默认真装配；测试可传入 lambda 返回 FakeChatService，隔离外部依赖
    service_factory: ServiceFactory = create_chat_service,
) -> FastAPI:
    """创建可注入依赖的 FastAPI 应用，便于生产与测试共用同一入口。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """应用启动时初始化配置与聊天服务，关闭时由上下文自动收尾。"""
        # 启动时读取一次配置，供路由与健康检查共享
        settings = Settings.from_env()
        # 挂到 app.state，避免全局单例，便于多实例/测试隔离
        app.state.settings = settings
        # 通过工厂创建服务：生产走真实依赖，测试可替换
        app.state.chat_service = service_factory(settings)
        # yield 之前为启动，之后为关闭；本 demo 无额外清理逻辑
        yield

    # 创建应用，并把 lifespan 交给 FastAPI 管理启停
    application = FastAPI(
        # OpenAPI 文档标题
        title="Multi-user Ollama Chat Demo",
        # 版本号，便于客户端与文档对齐
        version="1.0.0",
        # 绑定上面的启动/关闭钩子
        lifespan=lifespan,
    )
    # 挂载 /api/v1 下的聊天相关路由
    application.include_router(router)

    @application.get("/health", tags=["system"])
    async def health(request: Request) -> dict[str, str]:
        """探活接口：确认进程存活，并回显当前使用的模型配置。"""
        # 从 lifespan 写入的 state 读取配置，避免再次解析环境变量
        settings: Settings = request.app.state.settings
        # 返回简单字典，方便编排/监控脚本解析
        return {
            # 固定 ok 表示进程与 lifespan 初始化已完成
            "status": "ok",
            # 便于确认实际加载的聊天模型名
            "chat_model": settings.chat_model,
            # 便于确认语义示例所用的嵌入模型名
            "embedding_model": settings.embedding_model,
        }

    # 把配置完成的应用交给调用方或 uvicorn
    return application


# 模块导入时即创建默认应用，供 `uvicorn day2.chat_demo.main:app` 直接引用
app = create_app()
