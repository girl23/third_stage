"""运行时配置：从环境变量加载并做基础校验。

职责：
    集中定义 Ollama、SQLite、历史条数、示例数、监听地址等配置，并提供 from_env。
输入：
    进程环境变量（可选）；未设置时使用安全的本地默认值。
输出：
    不可变 Settings 实例（frozen dataclass），供 container/main/服务层读取。
依赖：
    标准库 os、dataclasses、pathlib；无第三方包。
"""

from __future__ import annotations
import os
# 用 dataclass 声明配置字段，减少样板代码
from dataclasses import dataclass
# Path 用于跨平台处理 SQLite 文件路径
from pathlib import Path


# 包目录绝对路径：作为相对数据库路径的解析根，避免依赖进程 cwd
_PACKAGE_DIR = Path(__file__).resolve().parent


def _read_int(name: str, default: int, minimum: int) -> int:
    """把环境变量解析为整数，并强制不低于 minimum，防止非法配置拖垮服务。"""
    # 未设置则用默认值，保持开箱即用
    raw_value = os.getenv(name)
    if raw_value is None:
        # 直接返回默认，不抛错
        return default

    try:
        # 尝试转为整数；非数字应尽早失败
        value = int(raw_value)
    except ValueError as exc:
        # 明确指出哪个变量非法，便于运维排查
        raise ValueError(f"{name} must be an integer") from exc

    # 下限校验：例如端口、历史条数不能为 0 或负数
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    # 校验通过后返回可用整数
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """不可变配置快照：启动后各组件只读同一份，避免运行中被意外改写。"""

    # Ollama HTTP 根地址；本地默认 11434
    ollama_base_url: str = "http://localhost:11434"
    # 对话生成所用模型名
    chat_model: str = "qwen3.5:9b"
    # 语义示例选择所用嵌入模型名
    embedding_model: str = "qwen3-embedding:0.6b"
    # SQLite 文件路径；默认放在包内 data/，方便 demo 自包含
    memory_db_path: Path = _PACKAGE_DIR / "data" / "chat_memory.sqlite3"
    # 拼进提示词的最近历史消息条数上限
    history_limit: int = 20
    # 每次提问选取的语义相似示例个数
    semantic_example_count: int = 2
    # 模型单次生成的最大 token 数（映射到 ChatOllama.num_predict）
    max_output_tokens: int = 1024
    # HTTP 服务绑定地址
    app_host: str = "127.0.0.1"
    # HTTP 服务监听端口
    app_port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        """从环境变量构造 Settings；相对路径相对于包目录解析为绝对路径。"""
        # 可选覆盖数据库路径；未设置则用包内默认文件
        database_value = os.getenv("CHAT_MEMORY_DB")
        # 有值则展开 ~；无值则落回包内 data 目录
        database_path = (
            Path(database_value).expanduser()
            if database_value
            else _PACKAGE_DIR / "data" / "chat_memory.sqlite3"
        )
        # 相对路径统一挂到包目录下，避免因启动 cwd 不同而写到别处
        if not database_path.is_absolute():
            database_path = _PACKAGE_DIR / database_path
        # resolve 消除 .. 与符号链接，得到规范绝对路径
        database_path = database_path.resolve()

        # 按字段从环境读取并组装不可变配置对象
        return cls(
            # 去掉末尾 /，避免后续拼接 URL 时出现双斜杠
            ollama_base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ).rstrip("/"),
            # 允许切换聊天模型而不改代码
            chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:9b"),
            # 允许切换嵌入模型
            embedding_model=os.getenv(
                "OLLAMA_EMBEDDING_MODEL",
                "qwen3-embedding:0.6b",
            ),
            # 使用上面解析好的绝对数据库路径
            memory_db_path=database_path,
            # 历史至少 2 条才有「一问一答」的上下文意义
            history_limit=_read_int("CHAT_HISTORY_LIMIT", 20, 2),
            # 示例数至少 1，否则 few-shot 无意义
            semantic_example_count=_read_int(
                "SEMANTIC_EXAMPLE_COUNT",
                2,
                1,
            ),
            # 输出 token 下限 64，避免配成过小导致几乎无法回答
            max_output_tokens=_read_int("CHAT_MAX_OUTPUT_TOKENS", 1024, 64),
            # 默认只监听本机
            app_host=os.getenv("APP_HOST", "127.0.0.1"),
            # 端口至少为 1
            app_port=_read_int("APP_PORT", 8000, 1),
        )
