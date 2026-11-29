"""包级命令行启动入口（`python -m day2.chat_demo`）。

职责：
    读取环境配置，用 uvicorn 启动 FastAPI 应用。
输入：
    环境变量（经 Settings.from_env 读取，如 APP_HOST、APP_PORT）。
输出：
    阻塞运行 HTTP 服务进程，直到进程被终止；无函数返回值给调用方。
依赖：
    uvicorn；day2.chat_demo.config.Settings；间接依赖 day2.chat_demo.main:app。
"""

# 启用推迟求值的注解，便于类型提示引用尚未定义或仅作字符串的类型
from __future__ import annotations

# ASGI 服务器：真正监听端口并处理 HTTP 请求
import uvicorn

# 从环境变量加载监听地址、端口等运行配置
from day2.chat_demo.config import Settings


def main() -> None:
    """组装配置并启动 uvicorn，使包可作为模块直接运行。"""
    # 读取环境变量，得到 host/port 等；避免在代码里写死部署参数
    settings = Settings.from_env()
    # 按字符串路径导入 app，支持 reload 等场景下重新加载模块
    uvicorn.run(
        # 指向 main 模块中的 FastAPI 实例，而不是本文件内创建 app
        "day2.chat_demo.main:app",
        # 绑定地址：默认本机回环，降低误暴露到公网的风险
        host=settings.app_host,
        # 监听端口：可由 APP_PORT 覆盖，便于本地多服务并存
        port=settings.app_port,
    )


# 仅在直接执行本文件时启动；被 import 时不自动起服务
if __name__ == "__main__":
    # 调用上方入口，统一启动逻辑
    main()
