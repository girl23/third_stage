"""终端交互式聊天客户端。

职责：
    通过 HTTP 调用已启动的 FastAPI 服务，在控制台完成多轮对话与历史查看。
输入：
    命令行参数（--base-url/--user/--session）或交互输入；用户键入的消息与斜杠命令。
输出：
    在 stdout 打印助手回复与历史；错误写入 stderr；进程退出码由运行环境决定。
依赖：
    标准库 argparse/json/sys/uuid/urllib；运行时依赖本机已启动的 chat_demo HTTP 服务。
"""

# 推迟注解求值
from __future__ import annotations

# 解析命令行参数
import argparse
# 序列化请求体与解析响应 JSON
import json
# 将错误打印到 stderr
import sys
# 未指定会话时生成随机 session_id
import uuid
# JSON 载荷与解析结果的类型标注
from typing import Any
# 区分 HTTP 层错误与网络连接失败
from urllib.error import HTTPError, URLError
# 对路径中的 user_id/session_id 做 URL 编码，避免特殊字符破坏路径
from urllib.parse import quote
# 构造并发出 HTTP 请求
from urllib.request import Request, urlopen


def _request_json(
    # HTTP 方法：GET/POST 等
    method: str,
    # 完整请求 URL
    url: str,
    # 可选 JSON 体；GET 历史时为 None
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """发送 JSON HTTP 请求并解析响应；失败时抛出带可读信息的 RuntimeError。"""
    # 有载荷则序列化为 UTF-8 字节；无载荷则 data=None（适合 GET）
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    # 组装 Request：指定方法与 JSON Content-Type
    request = Request(
        # 目标地址
        url=url,
        # 请求体字节或 None
        data=data,
        # 显式方法，避免仅靠 data 推断
        method=method,
        # 告知服务端正文为 JSON
        headers={"Content-Type": "application/json"},
    )
    try:
        # 超时 180 秒：生成模型可能较慢，避免过早断开
        with urlopen(request, timeout=180) as response:
            # 读完全部响应并按 UTF-8 解析为 dict
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        # 读取服务端错误正文，方便定位 4xx/5xx 原因
        detail = exc.read().decode("utf-8", errors="replace")
        # 包装为 RuntimeError，上层统一打印「错误：…」
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        # 连接失败通常是服务未启动或地址写错
        raise RuntimeError(f"无法连接聊天服务：{exc.reason}") from exc


def _print_history(base_url: str, user_id: str, session_id: str) -> None:
    """拉取并打印指定用户会话的历史消息。"""
    # 编码 user_id，防止中文或特殊字符破坏 URL 路径
    user_path = quote(user_id, safe="")
    # 同样编码 session_id
    session_path = quote(session_id, safe="")
    # 调用历史查询接口
    result = _request_json(
        "GET",
        (
            f"{base_url}/api/v1/users/{user_path}"
            f"/sessions/{session_path}/history"
        ),
    )
    # 取出消息列表；缺省为空列表
    messages = result.get("messages", [])
    # 无历史时给用户明确提示
    if not messages:
        print("当前会话尚无历史消息。")
        return

    # 按顺序打印每条消息，区分用户与助手
    for message in messages:
        # role 映射成更友好的中文标签
        label = "你" if message["role"] == "user" else "助手"
        # 输出「标签: 内容」
        print(f"{label}: {message['content']}")


def _parse_args() -> argparse.Namespace:
    """定义并解析控制台客户端支持的命令行参数。"""
    # 创建解析器，description 会显示在 -h 帮助里
    parser = argparse.ArgumentParser(description="Ollama 多用户聊天控制台客户端")
    # 服务根地址，默认本地 8000
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI 服务地址",
    )
    # 可选用户 ID；未传则稍后交互询问
    parser.add_argument("--user", help="用户 ID")
    # 可选会话 ID；未传则询问或随机生成
    parser.add_argument("--session", help="会话 ID")
    # 解析 sys.argv 并返回结果对象
    return parser.parse_args()


def main() -> None:
    """进入交互循环：发消息、看历史、新建会话或退出。"""
    # 先解析命令行，得到可选的地址/用户/会话
    args = _parse_args()
    # 优先用 --user；否则交互输入
    user_id = args.user or input("用户 ID（默认 console-user）：").strip()
    # 空输入回落到默认用户名，保证请求体非空
    user_id = user_id or "console-user"
    # 优先用 --session；否则交互输入
    session_id = args.session or input(
        "会话 ID（默认随机生成）："
    ).strip()
    # 空则生成短随机 ID，模拟「新开一场对话」
    session_id = session_id or uuid.uuid4().hex[:12]
    # 去掉 base_url 末尾斜杠，避免拼接出双斜杠
    base_url = args.base_url.rstrip("/")

    # 回显当前身份，方便用户确认隔离键
    print(f"用户：{user_id}  会话：{session_id}")
    # 提示可用斜杠命令
    print("输入 /history 查看历史，/new 新建会话，/quit 退出。")

    # 持续读取用户输入直到退出
    while True:
        try:
            # 读一行并去掉首尾空白
            message = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+C / Ctrl+D：换行后干净退出循环
            print()
            break

        # 空行忽略，避免发无意义请求
        if not message:
            continue
        # 多种退出写法，兼容习惯
        if message in {"/quit", "quit", "exit"}:
            break
        # 新建会话：换 session_id，历史自然隔离
        if message == "/new":
            session_id = uuid.uuid4().hex[:12]
            print(f"已切换到新会话：{session_id}")
            continue
        # 拉取并打印当前会话历史
        if message == "/history":
            try:
                _print_history(base_url, user_id, session_id)
            except RuntimeError as exc:
                # 网络或 HTTP 错误打印到 stderr
                print(f"错误：{exc}", file=sys.stderr)
            continue

        try:
            # 调用聊天接口，发送当前用户/会话/消息
            result = _request_json(
                "POST",
                f"{base_url}/api/v1/chat",
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "message": message,
                },
            )
            # 打印模型回复
            print(f"助手: {result['reply']}")
        except RuntimeError as exc:
            # 聊天失败不退出循环，方便用户重试
            print(f"错误：{exc}", file=sys.stderr)


# 直接运行本文件时进入 main；被 import 时不自动开交互
if __name__ == "__main__":
    main()
