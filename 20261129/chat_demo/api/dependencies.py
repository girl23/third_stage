"""FastAPI 依赖注入函数。

职责：
    从当前请求的 app.state 取出已初始化的 ChatService，供路由 Depends 使用。
输入：
    FastAPI Request（含应用 lifespan 写入的 state）。
输出：
    ChatService 实例；若未初始化则抛 RuntimeError。
依赖：
    fastapi.Request；day2.chat_demo.services.chat_service.ChatService。
"""

# 推迟注解求值
from __future__ import annotations

# 通过 Request 访问挂载在应用上的状态
from fastapi import Request

# 业务服务类型
from day2.chat_demo.services.chat_service import ChatService


def get_chat_service(request: Request) -> ChatService:
    """从 app.state 解析 ChatService，保证路由拿到的是 lifespan 已装配对象。"""
    # getattr 避免属性缺失时直接 AttributeError，便于给出明确错误
    service = getattr(request.app.state, "chat_service", None)
    # 若 lifespan 未跑或工厂失败，service 会是 None
    if service is None:
        # 明确失败，避免路由里出现难懂的 NoneType 调用
        raise RuntimeError("Chat service is not initialized")
    # 返回可用服务实例
    return service
