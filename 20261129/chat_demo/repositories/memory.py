"""基于 SQLite 的多用户会话记忆仓储。

职责：
    按 user_id + session_id 追加一问一答、读取最近历史、清空指定会话。
依赖：
    标准库 sqlite3、dataclasses、datetime、pathlib、typing、contextlib。
"""

from __future__ import annotations

import sqlite3
# 上下文管理器 yield 的连接类型
from collections.abc import Iterator
# 把连接获取/关闭封装为 with 可用
from contextlib import contextmanager
# 不可变消息对象
from dataclasses import dataclass
# UTC 时间戳，避免本地时区混乱
from datetime import UTC, datetime
# 数据库路径
from pathlib import Path
# Literal 限制角色；Protocol 定义仓储接口
from typing import Literal, Protocol


# 消息角色只允许用户或助手，与表 CHECK 约束一致
Role = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class MemoryMessage:
    """单条持久化消息的只读视图。"""

    # 发送角色
    role: Role
    # 文本内容
    content: str
    # ISO8601 创建时间（UTC）
    created_at: str


class ChatMemoryRepository(Protocol):
    """记忆仓储协议：服务层只依赖此接口，便于替换实现或测试替身。"""

    def append_exchange(
        self,
        # 用户隔离键
        user_id: str,
        # 会话隔离键
        session_id: str,
        # 用户本轮输入
        user_message: str,
        # 助手本轮回复
        assistant_message: str,
    ) -> None: ...

    def get_history(
        self,
        user_id: str,
        session_id: str,
        # 最多返回多少条（含用户+助手消息）
        limit: int,
    ) -> list[MemoryMessage]: ...

    def clear_session(self, user_id: str, session_id: str) -> int: ...


class SqliteChatMemoryRepository:
    """SQLite 实现：所有读写都以 (user_id, session_id) 为复合隔离键。"""

    def __init__(self, database_path: Path | str) -> None:
        # 规范化为 Path，后续 mkdir/connect 统一使用
        self._database_path = Path(database_path)
        # 确保父目录存在，避免首次启动因缺目录失败
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        # 建表与索引，保证后续 SQL 可执行
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        """打开一个配置好的连接：超时等待锁，允许跨线程移交连接对象。"""
        connection = sqlite3.connect(
            # 数据库文件路径
            self._database_path,
            # 忙等待秒数，缓解短时写冲突
            timeout=10,
            # FastAPI 可能在不同线程用 to_thread 访问，关闭同线程限制
            check_same_thread=False,
        )
        # 行结果支持 row["column"] 访问，代码更清晰
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """提供事务上下文：with 块成功则 commit，异常则 rollback，并始终关闭连接。"""
        # 新建连接
        connection = self._connect()
        try:
            # connection 作为上下文管理器时自动提交/回滚事务
            with connection:
                yield connection
        finally:
            # 无论成败都关闭，防止连接泄漏
            connection.close()

    def _initialize(self) -> None:
        """幂等初始化：开启 WAL，并确保消息表与会话查询索引存在。"""
        with self._connection() as connection:
            # WAL 提升并发读性能，适合「读历史 + 写新消息」场景
            connection.execute("PRAGMA journal_mode = WAL")
            # 建表：复合业务键 + 角色约束 + 时间戳
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # 按用户会话 + id 排序检索，加速「最近 N 条」查询
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages (user_id, session_id, id)
                """
            )

    def append_exchange(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """在同一事务中写入用户消息与助手回复，保证一轮交换原子落库。"""
        # 两行共用同一时间戳，表示同一次交换
        created_at = datetime.now(UTC).isoformat()
        with self._connection() as connection:
            # executemany 一次插入两行，减少往返
            connection.executemany(
                """
                INSERT INTO chat_messages
                    (user_id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    # 先写用户消息
                    (
                        user_id,
                        session_id,
                        "user",
                        user_message,
                        created_at,
                    ),
                    # 再写助手回复
                    (
                        user_id,
                        session_id,
                        "assistant",
                        assistant_message,
                        created_at,
                    ),
                ],
            )

    def get_history(
        self,
        user_id: str,
        session_id: str,
        limit: int,
    ) -> list[MemoryMessage]:
        """读取指定会话最近 limit 条消息，并按时间正序返回（旧→新）。"""
        # 非法 limit 直接失败，避免无意义全表或负 LIMIT
        if limit < 1:
            raise ValueError("limit must be greater than zero")

        with self._connection() as connection:
            # 先按 id 倒序取最近 N 条
            rows = connection.execute(
                """
                SELECT role, content, created_at
                FROM chat_messages
                WHERE user_id = ? AND session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, session_id, limit),
            ).fetchall()

        # 倒序取完再 reversed，得到对话自然顺序供提示词使用
        return [
            MemoryMessage(
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in reversed(rows)
        ]

    def clear_session(self, user_id: str, session_id: str) -> int:
        """仅删除该用户该会话的消息，返回删除行数；不影响其他会话。"""
        with self._connection() as connection:
            # 按复合键删除，保证隔离
            cursor = connection.execute(
                """
                DELETE FROM chat_messages
                WHERE user_id = ? AND session_id = ?
                """,
                (user_id, session_id),
            )
            # rowcount 告知调用方删了多少条
            return cursor.rowcount
