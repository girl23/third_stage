# 多用户 Ollama 聊天示例

这是一个无界面的 FastAPI 聊天服务，使用本地 Ollama 的
`qwen3.5:9b` 生成回答，并将对话历史持久化到 SQLite。

## 功能

- 通过 `user_id + session_id` 隔离不同用户与会话的记忆。
- 每次回答后保存用户消息和助手回复，服务重启后历史仍保留。
- 使用 `ChatOllama(base_url="http://localhost:11434")` 调用本地模型。
- 使用 `SemanticSimilarityExampleSelector` 从示例中挑选语义相关示例。
- 使用 `PromptTemplate`、`FewShotPromptTemplate` 将示例格式化为提示词。
- 使用 `ChatPromptTemplate`、`FewShotChatMessagePromptTemplate` 和
  `MessagesPlaceholder` 组装系统规则、示例及历史消息。
- 提供接口、健康检查、历史查询和历史清理能力。
- 提供控制台客户端，直接输出聊天内容。

## 目录结构

```text
chat_demo/
├── api/                 # FastAPI 路由、请求响应模型、依赖
├── prompts/             # 示例数据与提示词构建
├── repositories/        # SQLite 记忆仓储
├── services/            # 对话业务编排
├── tests/               # 记忆、服务、接口测试
├── config.py            # 环境变量配置
├── container.py         # 依赖组装
├── main.py              # FastAPI 应用入口
└── console_chat.py      # 控制台客户端
```

## 环境准备

当前项目要求 Python 3.12。在项目根目录
`E:\cursor_use` 执行：

```powershell
uv sync
ollama pull qwen3.5:9b
ollama pull qwen3-embedding:0.6b
```

确认 Ollama 已启动：

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

## 启动服务

```powershell
uv run python -m day2.chat_demo
```

服务默认监听 `http://127.0.0.1:8000`，接口文档位于
`http://127.0.0.1:8000/docs`。

也可以直接使用 Uvicorn：

```powershell
uv run uvicorn day2.chat_demo.main:app --host 127.0.0.1 --port 8000
```

首次启动时，语义示例选择器会调用
`qwen3-embedding:0.6b` 为示例生成向量，因此需要 Ollama 正常在线。

## 控制台聊天

另开一个终端：

```powershell
uv run python -m day2.chat_demo.console_chat
```

也可以在启动时指定用户和会话：

```powershell
uv run python -m day2.chat_demo.console_chat `
  --user alice --session project-a
```

控制台支持：

- `/history`：查看当前会话历史。
- `/new`：切换到新的随机会话。
- `/quit`：退出。

## API 示例

发送消息：

```powershell
$body = @{
    user_id = "alice"
    session_id = "project-a"
    message = "请记住：我正在学习 FastAPI。"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/v1/chat `
  -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

后续在同一 `user_id + session_id` 中提问时，服务会自动注入最近历史：

```powershell
$body = @{
    user_id = "alice"
    session_id = "project-a"
    message = "我刚才说我在学习什么？"
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/v1/chat `
  -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

查询和清理历史：

```text
GET    /api/v1/users/{user_id}/sessions/{session_id}/history
DELETE /api/v1/users/{user_id}/sessions/{session_id}/history
```

## 配置

可通过环境变量调整默认值：

| 变量 | 默认值 |
| --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_CHAT_MODEL` | `qwen3.5:9b` |
| `OLLAMA_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` |
| `CHAT_MEMORY_DB` | `day2/chat_demo/data/chat_memory.sqlite3` |
| `CHAT_HISTORY_LIMIT` | `20`，表示最多注入 20 条消息 |
| `SEMANTIC_EXAMPLE_COUNT` | `2` |
| `CHAT_MAX_OUTPUT_TOKENS` | `1024` |
| `APP_HOST` | `127.0.0.1` |
| `APP_PORT` | `8000` |

例如，将数据库和端口换掉：

```powershell
$env:CHAT_MEMORY_DB = "E:\data\chat_memory.sqlite3"
$env:APP_PORT = "8080"
uv run python -m day2.chat_demo
```


测试不调用真实 Ollama 模型，只验证记忆隔离、持久化、提示词注入和
HTTP 接口协议。真实模型联调由控制台客户端或 API 示例完成。
