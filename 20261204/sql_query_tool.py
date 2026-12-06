"""带记忆的 Text-to-SQL Demo：StateGraph 流水线 + InMemory 记忆，不落库不落盘。"""
from __future__ import annotations  # 支持前置类型注解

import re  # 正则解析 SQL 中的表名与字段
import uuid  # 生成记忆条目唯一 key
from dataclasses import dataclass  # 定义可注入的运行时上下文
from typing import Literal  # 路由返回值字面量约束

from pydantic import BaseModel, Field  # 结构化输出与工具入参 schema
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # 消息类型
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # 提示词模板
from langchain_core.runnables import RunnableConfig  # 线程配置注入
from langchain_core.tools import tool  # 声明可被 ToolNode 执行的工具
from langchain_ollama import ChatOllama, OllamaEmbeddings  # 本地对话模型与向量模型
from langchain_community.utilities import SQLDatabase  # MySQL 封装
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool  # 执行 SQL 工具
from langgraph.graph import END, START, StateGraph  # 状态图构建
from langgraph.graph.message import MessagesState  # 消息状态（含 add_messages）
from langgraph.checkpoint.memory import InMemorySaver  # 进程内短期会话记忆
from langgraph.store.base import BaseStore  # Store 抽象基类
from langgraph.store.memory import InMemoryStore  # 进程内长期语义记忆
from langgraph.prebuilt import ToolNode, ToolRuntime  # 工具节点与工具运行时注入
from langgraph.runtime import Runtime  # 图节点运行时（context/store）注入
from sqlalchemy import create_engine, text  # 建库建表用引擎


# ===================== 配置（单一职责：常量） =====================
OLLAMA_URL = "http://localhost:11434"  # 本地 Ollama 服务地址
CHAT_MODEL = "qwen3.5:9b"  # 对话 / SQL 生成模型
EMBED_MODEL = "qwen3-embedding:0.6b"  # 记忆向量模型
DB_HOST_URI = "mysql+pymysql://root:da123456@localhost:13306"  # 无库名连接串（建库用）
DB_NAME = "school_lib"  # 业务库名
DB_URI = f"{DB_HOST_URI}/{DB_NAME}"  # 完整业务库连接串
MAX_RETRY = 3  # SQL 重生成最大次数


# ===================== 上下文 / 状态（高内聚：只描述运行数据） =====================
@dataclass
class AppContext:
    """每次 invoke 注入的不可变上下文。"""
    user_id: str  # 用户 ID，用于隔离记忆命名空间


class SQLState(MessagesState):
    """图状态：对话消息 + Text2SQL 中间产物。"""
    question: str  # 当前用户问题
    table_names: list[str]  # 库中可用表名
    table_schemas: str  # 表结构文本
    sql: str  # 当前生成的 SQL
    feedback: str  # 校验/执行失败反馈，供重生成使用
    exec_result: str  # SQL 执行结果原文
    answer: str  # 最终自然语言回答
    retry_count: int  # 已重试次数
    route: str  # 路由标记：ok / retry / fail


class SqlDraft(BaseModel):
    """模型结构化输出：仅承载一条 SQL。"""
    sql: str = Field(description="仅输出一条可执行的 MySQL SELECT 语句")  # SQL 字段


class MemoryInput(BaseModel):
    """记忆工具入参。"""
    text: str = Field(description="要写入或检索的记忆文本")  # 记忆正文


# ===================== 模型工厂（单一职责：创建客户端） =====================
def build_llm() -> ChatOllama:
    """创建本地聊天模型。"""
    return ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0)  # 低温保证 SQL 稳定


def build_embeddings() -> OllamaEmbeddings:
    """创建本地向量模型。"""
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)  # 用于 InMemoryStore 索引


def build_store(embeddings: OllamaEmbeddings) -> InMemoryStore:
    """创建带语义检索的内存 Store（不落盘）。"""
    return InMemoryStore(  # 进程内长期记忆
        index={"embed": embeddings, "dims": 1024, "fields": ["data"]},  # 对 data 字段建向量索引
    )


def build_db() -> SQLDatabase:
    """创建业务库 SQLDatabase 封装。"""
    return SQLDatabase.from_uri(DB_URI)  # 连接 school_lib


# ===================== 数据准备（单一职责：建库建表灌数） =====================
def prepare_database() -> None:
    """创建库、三张业务表及示例数据（幂等）。"""
    root = create_engine(DB_HOST_URI, isolation_level="AUTOCOMMIT")  # 无库名引擎，便于 CREATE DATABASE
    with root.connect() as conn:  # 打开连接
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {DB_NAME} DEFAULT CHARSET utf8mb4"))  # 建库
    engine = create_engine(DB_URI)  # 切到业务库
    ddl = [  # 三张表 DDL
        """CREATE TABLE IF NOT EXISTS student (
            stu_id INT PRIMARY KEY, name VARCHAR(64), age INT, grade VARCHAR(32),
            class VARCHAR(32), email VARCHAR(128), sex VARCHAR(8)
        )""",  # 学生基本信息表
        """CREATE TABLE IF NOT EXISTS book (
            book_id INT PRIMARY KEY, book_name VARCHAR(128), type VARCHAR(64),
            year INT, state VARCHAR(16)
        )""",  # 图书表
        """CREATE TABLE IF NOT EXISTS borrow_record (
            id INT PRIMARY KEY AUTO_INCREMENT, stu_id INT, book_id INT,
            create_time DATETIME, update_time DATETIME
        )""",  # 借阅中间表
    ]
    seed = [  # 示例数据（忽略重复主键）
        """INSERT IGNORE INTO student VALUES
            (1,'张三',18,'高一','1班','zs@demo.com','男'),
            (2,'李四',19,'高二','2班','ls@demo.com','女'),
            (3,'王五',17,'高一','1班','ww@demo.com','男')""",
        """INSERT IGNORE INTO book VALUES
            (1,'红楼梦','文学',1784,'正常'),
            (2,'算法导论','计算机',2009,'已借出'),
            (3,'三体','科幻',2008,'封存'),
            (4,'史记','历史',0,'其它')""",
        """INSERT IGNORE INTO borrow_record (id,stu_id,book_id,create_time,update_time) VALUES
            (1,1,2,'2024-01-10 09:00:00','2024-01-10 09:00:00'),
            (2,2,1,'2024-02-01 14:00:00','2024-02-01 14:00:00')""",
    ]
    with engine.begin() as conn:  # 事务提交 DDL/DML
        for stmt in ddl + seed:  # 顺序执行
            conn.execute(text(stmt))  # 执行单条


# ===================== 工具层（ToolRuntime 注入 store/context） =====================
def make_tools(db: SQLDatabase):
    """工厂：绑定同一 DB，返回工具列表（低耦合）。"""
    query_tool = QuerySQLDatabaseTool(db=db)  # 官方 SQL 执行工具

    @tool(args_schema=MemoryInput)  # 暴露给 ToolNode / LLM
    def save_memory(text: str, runtime: ToolRuntime) -> str:
        """将文本写入当前用户的长期记忆。"""
        user_id = runtime.context.user_id  # 从注入上下文取用户
        ns = ("memories", user_id)  # 用户级命名空间
        runtime.store.put(ns, str(uuid.uuid4()), {"data": text})  # 写入内存 Store
        return "记忆已保存"  # 返回确认

    @tool(args_schema=MemoryInput)  # 语义检索工具
    def search_memory(text: str, runtime: ToolRuntime) -> str:
        """按语义检索当前用户相关记忆。"""
        user_id = runtime.context.user_id  # 注入用户 ID
        hits = runtime.store.search(("memories", user_id), query=text, limit=3)  # 向量检索
        if not hits:  # 无命中
            return "无相关记忆"  # 空结果提示
        return "\n".join(h.value["data"] for h in hits)  # 拼接记忆正文

    @tool  # 无额外 schema，直接执行查询
    def run_select_sql(sql: str, runtime: ToolRuntime) -> str:
        """执行只读 SELECT；内部委托 QuerySQLDatabaseTool。"""
        _ = runtime.context.user_id  # 触发注入，便于审计扩展
        return query_tool.invoke({"query": sql})  # 统一走官方查询工具

    return [save_memory, search_memory, run_select_sql]  # 返回工具集合


# ===================== 校验层（单一职责：只做 SQL 静态检查） =====================
class SqlValidator:
    """多层 SQL 校验：查询语句 / 表名 / 字段名。"""

    def __init__(self, db: SQLDatabase):
        self.db = db  # 持有库元数据来源

    def _tables(self) -> set[str]:
        """获取小写表名集合。"""
        return {t.lower() for t in self.db.get_usable_table_names()}  # 规范化大小写

    def _columns(self) -> set[str]:
        """从 CREATE TABLE 定义中提取字段名。"""
        info = self.db.get_table_info()  # schema 文本
        cols: set[str] = set()  # 字段集合
        for block in re.split(r"(?i)create table", info):  # 按表定义切分
            for line in block.splitlines():  # 逐行看列定义
                m = re.match(r"\s*`?([a-zA-Z_][\w]*)`?\s+(?:INT|INTEGER|BIGINT|SMALLINT|TINYINT|VARCHAR|CHAR|TEXT|DATETIME|TIMESTAMP|DATE|FLOAT|DOUBLE|DECIMAL|BOOLEAN|BOOL)\b", line, re.I)  # 匹配「列名 + 类型」
                if m:  # 命中列定义
                    cols.add(m.group(1).lower())  # 收集小写字段名
        return cols  # 返回

    def validate(self, sql: str) -> tuple[bool, str]:
        """执行多层校验；失败返回 (False, 原因)。"""
        s = sql.strip().rstrip(";")  # 去空白与末尾分号
        if not re.match(r"(?is)^select\b", s):  # (a) 必须是查询语句
            return False, "SQL不是SELECT查询语句，请重新生成SELECT"  # 反馈给生成节点
        known_tables = self._tables()  # 合法表名
        used_tables = set(re.findall(r"(?is)\b(?:from|join)\s+`?([a-zA-Z_][\w]*)`?", s))  # 抽取 FROM/JOIN 表
        bad_t = {t for t in used_tables if t.lower() not in known_tables}  # (b) 表名是否存在
        if bad_t:  # 存在非法表
            return False, f"表名不存在或不正确: {bad_t}，可用表: {known_tables}"  # 反馈
        known_cols = self._columns()  # 合法字段
        select_part = re.split(r"(?is)\bfrom\b", s, maxsplit=1)[0]  # SELECT 子句
        raw_ids = re.findall(r"[a-zA-Z_][\w]*", select_part)  # SELECT 中标识符
        sql_kw = {  # 聚合/关键字白名单
            "select", "distinct", "as", "count", "sum", "avg", "max", "min", "null", "true", "false",
        }
        cand = {c.lower() for c in raw_ids if c.lower() not in sql_kw}  # 候选字段
        cand |= {c.lower() for c in re.findall(r"(?i)\b[a-zA-Z_][\w]*\.`?([a-zA-Z_][\w]*)`?", s)}  # 合并 table.column
        bad_c = {c for c in cand if c not in known_cols and c not in known_tables}  # (c) 非法字段
        if bad_c:  # 存在错误字段
            return False, f"字段名不存在或不正确: {bad_c}，可用字段示例: {sorted(list(known_cols))[:12]}"  # 反馈
        return True, "ok"  # 校验通过


# ===================== 节点层（Runtime / RunnableConfig 注入） =====================
def make_nodes(llm: ChatOllama, db: SQLDatabase, tools: list):
    """工厂：闭包注入依赖，节点函数保持单一职责。"""
    validator = SqlValidator(db)  # 校验器实例
    query_tool = QuerySQLDatabaseTool(db=db)  # 执行工具
    structured = llm.with_structured_output(SqlDraft)  # 结构化 SQL 输出

    def intent_check(state: SQLState, runtime: Runtime[AppContext], config: RunnableConfig) -> dict:
        """意图/权限校验：仅允许数据查询类问题。"""
        q = state.get("question") or state["messages"][-1].content  # 取问题文本
        _ = config.get("configurable", {}).get("thread_id")  # 读取线程 ID（会话记忆键）
        _ = runtime.context.user_id  # 确认上下文已注入
        bad = any(k in q.lower() for k in ["drop ", "delete ", "update ", "insert ", "alter "])  # 粗拦截写操作意图
        if bad:  # 非只读意图
            return {"question": q, "route": "fail", "answer": "仅支持查询类问题", "messages": [AIMessage("仅支持查询类问题")]}  # 直接失败
        return {"question": q, "route": "ok", "retry_count": 0, "feedback": ""}  # 通过

    def schema_retrieve(state: SQLState, runtime: Runtime[AppContext]) -> dict:
        """获取表名 + 表结构信息。"""
        names = list(db.get_usable_table_names())  # (1) 表名
        schemas = db.get_table_info(names)  # (2) 表结构
        runtime.store.put(("schema", runtime.context.user_id), "latest", {"data": schemas})  # 缓存 schema 到记忆
        return {"table_names": names, "table_schemas": schemas}  # 写入状态

    def sql_generate(state: SQLState, runtime: Runtime[AppContext]) -> dict:
        """根据问题、表名、字段与反馈生成 SQL。"""
        ns = ("memories", runtime.context.user_id)  # 用户记忆空间
        mems = runtime.store.search(ns, query=state["question"], limit=2)  # 检索相关历史
        mem_txt = "\n".join(m.value["data"] for m in mems) if mems else "无"  # 记忆文本
        prompt = ChatPromptTemplate.from_messages(  # 组装提示词
            [
                ("system", "你是 MySQL Text-to-SQL 助手。只生成一条 SELECT。表:\n{tables}\n结构:\n{schemas}\n相关记忆:\n{memory}\n反馈:\n{feedback}"),  # 系统约束
                MessagesPlaceholder("messages"),  # 注入对话历史
                ("human", "问题: {question}"),  # 当前问题
            ]
        )
        chain = prompt | structured  # 提示词 -> 结构化模型
        draft: SqlDraft = chain.invoke(  # (3) 生成 SQL
            {
                "tables": state.get("table_names", []),  # 表名
                "schemas": state.get("table_schemas", ""),  # 结构
                "memory": mem_txt,  # 记忆
                "feedback": state.get("feedback") or "无",  # 失败反馈
                "messages": state["messages"],  # 历史
                "question": state["question"],  # 问题
            }
        )
        return {"sql": draft.sql.strip(), "messages": [AIMessage(content=f"SQL: {draft.sql.strip()}")]}  # 写回 SQL

    def sql_validate(state: SQLState) -> dict:
        """多层 SQL 校验。"""
        ok, msg = validator.validate(state.get("sql", ""))  # (4) a/b/c 校验
        if not ok:  # 失败则准备重试
            retry = int(state.get("retry_count") or 0) + 1  # 累加重试
            route = "retry" if retry <= MAX_RETRY else "fail"  # 超限则失败
            return {"route": route, "feedback": msg, "retry_count": retry}  # 带回反馈
        return {"route": "ok", "feedback": ""}  # 通过

    def plan_execute(state: SQLState, runtime: Runtime[AppContext]) -> dict:
        """先 EXPLAIN，再构造 tool_calls，交给 ToolNode 执行 SELECT。"""
        _ = runtime.context.user_id  # 确认上下文注入
        sql = state["sql"]  # 待执行 SQL
        try:  # EXPLAIN 预检
            explain = query_tool.invoke({"query": f"EXPLAIN {sql}"})  # 执行计划
        except Exception as exc:  # EXPLAIN 失败
            return {"exec_result": f"EXCEPTION:{exc}", "route": "exec_fail"}  # 跳过工具节点
        call_id = str(uuid.uuid4())  # 工具调用 ID
        ai = AIMessage(  # 构造供 ToolNode 消费的工具调用消息
            content="run_select_sql",
            tool_calls=[{"name": "run_select_sql", "args": {"sql": sql}, "id": call_id, "type": "tool_call"}],
        )
        return {"exec_result": f"EXPLAIN:{explain}", "messages": [ai], "route": "exec_ok"}  # 进入 ToolNode

    def collect_result(state: SQLState) -> dict:
        """从 ToolMessage 收集执行结果，拼到 EXPLAIN 之后。"""
        prefix = state.get("exec_result") or ""  # 已有 EXPLAIN 文本
        tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]  # 筛选工具回执
        if not tool_msgs:  # 无工具结果
            return {"exec_result": f"{prefix}\nRESULT:"}  # 视为空
        content = str(tool_msgs[-1].content)  # 最近一次工具输出
        if re.search(r"(?i)error|exception|traceback", content):  # 工具返回错误串
            return {"exec_result": f"EXCEPTION:{content}"}  # 标记失败
        return {"exec_result": f"{prefix}\nRESULT:{content}"}  # 成功拼接

    def result_check(state: SQLState) -> dict:
        """校验返回结果是否为空/异常/失败。"""
        raw = (state.get("exec_result") or "").strip()  # 结果原文
        low = raw.lower()  # 小写便于匹配
        empty = (  # (6a) 空结果判定
            (not raw)
            or raw.endswith("RESULT:")
            or "RESULT:[]" in raw
            or "RESULT:()" in raw
            or re.search(r"RESULT:\s*$", raw) is not None
        )
        failed = any(k in low for k in ["exception:", "error", "traceback", "operationalerror"])  # (6b) 失败
        if empty or failed:  # 需要重生成
            retry = int(state.get("retry_count") or 0) + 1  # 累加
            reason = "结果为空或异常" if empty else f"结果失败: {raw[:200]}"  # 原因文案
            route = "retry" if retry <= MAX_RETRY else "fail"  # 路由
            return {"route": route, "feedback": reason, "retry_count": retry}  # 返回
        return {"route": "ok"}  # 结果可用

    def nl_answer(state: SQLState, runtime: Runtime[AppContext]) -> dict:
        """将查询结果转为自然语言回答，并写入记忆。"""
        prompt = ChatPromptTemplate.from_messages(  # NL 提示词
            [
                ("system", "根据 SQL 与结果，用简洁中文回答用户。不要编造数据。"),  # 约束
                ("human", "问题:{q}\nSQL:{sql}\n结果:{result}"),  # 输入材料
            ]
        )
        text = (prompt | llm).invoke(  # (6c) 自然语言回答
            {"q": state["question"], "sql": state.get("sql", ""), "result": state.get("exec_result", "")}
        ).content  # 取文本
        runtime.store.put(  # 成功问答写入长期记忆
            ("memories", runtime.context.user_id),  # 命名空间
            str(uuid.uuid4()),  # 唯一 key
            {"data": f"Q:{state['question']}; SQL:{state.get('sql')}; A:{text}"},  # 记忆内容
        )
        return {"answer": text, "messages": [AIMessage(content=text)], "route": "ok"}  # 结束态

    def fail_node(state: SQLState) -> dict:
        """统一失败出口。"""
        msg = state.get("feedback") or state.get("answer") or "查询失败"  # 失败信息
        return {"answer": msg, "messages": [AIMessage(content=msg)]}  # 写入消息

    def route_intent(state: SQLState) -> Literal["schema_retrieve", "fail_node"]:
        """意图校验后路由。"""
        return "schema_retrieve" if state.get("route") == "ok" else "fail_node"  # 分支

    def route_validate(state: SQLState) -> Literal["sql_generate", "plan_execute", "fail_node"]:
        """校验后路由：失败重生成 / 通过执行 / 超限失败。"""
        r = state.get("route")  # 路由标记
        if r == "retry":  # 需重试
            return "sql_generate"  # 回到生成
        if r == "fail":  # 超限
            return "fail_node"  # 失败出口
        return "plan_execute"  # 进入 EXPLAIN + ToolNode

    def route_plan(state: SQLState) -> Literal["sql_tools", "result_check"]:
        """EXPLAIN 后路由：成功进 ToolNode，失败直接结果校验。"""
        return "result_check" if state.get("route") == "exec_fail" else "sql_tools"  # 分支

    def route_result(state: SQLState) -> Literal["sql_generate", "nl_answer", "fail_node"]:
        """结果校验后路由。"""
        r = state.get("route")  # 路由
        if r == "retry":  # 空/异常/失败
            return "sql_generate"  # 重生成
        if r == "fail":  # 超限
            return "fail_node"  # 失败
        return "nl_answer"  # 自然语言回答

    return {  # 导出节点与路由函数
        "intent_check": intent_check,
        "schema_retrieve": schema_retrieve,
        "sql_generate": sql_generate,
        "sql_validate": sql_validate,
        "plan_execute": plan_execute,
        "collect_result": collect_result,
        "result_check": result_check,
        "nl_answer": nl_answer,
        "fail_node": fail_node,
        "route_intent": route_intent,
        "route_validate": route_validate,
        "route_plan": route_plan,
        "route_result": route_result,
        "tools": tools,  # 供 ToolNode 挂载
    }


# ===================== 图编排（单一职责：只编排边） =====================
def build_graph(llm: ChatOllama, db: SQLDatabase, store: BaseStore):
    """组装 Text2SQL 状态图，并注入 checkpointer + store。"""
    tools = make_tools(db)  # 创建工具
    nodes = make_nodes(llm, db, tools)  # 创建节点
    g = StateGraph(SQLState, context_schema=AppContext)  # 状态 + 上下文 schema
    g.add_node("intent_check", nodes["intent_check"])  # 意图校验
    g.add_node("schema_retrieve", nodes["schema_retrieve"])  # Schema 检索
    g.add_node("sql_generate", nodes["sql_generate"])  # SQL 生成
    g.add_node("sql_validate", nodes["sql_validate"])  # 多层校验
    g.add_node("plan_execute", nodes["plan_execute"])  # EXPLAIN + 构造 tool_calls
    g.add_node("sql_tools", ToolNode(tools))  # ToolNode 注入 ToolRuntime 执行工具
    g.add_node("collect_result", nodes["collect_result"])  # 收集 ToolMessage
    g.add_node("result_check", nodes["result_check"])  # 结果校验
    g.add_node("nl_answer", nodes["nl_answer"])  # 自然语言回答
    g.add_node("fail_node", nodes["fail_node"])  # 失败出口
    g.add_edge(START, "intent_check")  # 入口
    g.add_conditional_edges("intent_check", nodes["route_intent"])  # 意图分支
    g.add_edge("schema_retrieve", "sql_generate")  # 取结构后生成
    g.add_edge("sql_generate", "sql_validate")  # 生成后校验
    g.add_conditional_edges("sql_validate", nodes["route_validate"])  # 校验分支（可回环）
    g.add_conditional_edges("plan_execute", nodes["route_plan"])  # EXPLAIN 后进 ToolNode 或验结果
    g.add_edge("sql_tools", "collect_result")  # 工具结果回收
    g.add_edge("collect_result", "result_check")  # 进入结果校验
    g.add_conditional_edges("result_check", nodes["route_result"])  # 结果分支（可回环）
    g.add_edge("nl_answer", END)  # 成功结束
    g.add_edge("fail_node", END)  # 失败结束
    checkpointer = InMemorySaver()  # 短期会话记忆（不落盘）
    return g.compile(checkpointer=checkpointer, store=store)  # 注入 store 与 checkpointer


# ===================== 架构图 =====================
def print_architecture_mermaid(app) -> str:
    """打印并返回 LangGraph Mermaid 技术架构图。"""
    mermaid = app.get_graph().draw_mermaid()  # 从图结构生成 mermaid
    print(mermaid)  # 控制台输出
    try:  # 尝试导出 PNG（环境有依赖时）
        app.get_graph().draw_mermaid_png(output_file_path="day6/sql_query_tool_arch.png")  # 保存图片
        print("架构图已保存: day6/sql_query_tool_arch.png")  # 提示路径
    except Exception as exc:  # 导出失败不阻断主流程
        print(f"PNG 导出跳过: {exc}")  # 打印原因
    return mermaid  # 返回文本


# ===================== 交互入口 =====================
def run_demo(app) -> None:
    """命令行多轮问答：同一 thread_id 具备会话记忆。"""
    config: RunnableConfig = {"configurable": {"thread_id": "sql-demo-1"}}  # 会话线程
    ctx = AppContext(user_id="user_001")  # 运行时上下文
    print("SQL 查询工具已启动，输入 exit 退出。")  # 启动提示
    while True:  # 多轮循环
        q = input("你: ").strip()  # 读入问题
        if q.lower() == "exit":  # 退出
            print("再见。")  # 告别
            break  # 结束
        result = app.invoke(  # 执行图
            {"messages": [HumanMessage(content=q)], "question": q, "retry_count": 0},  # 初始状态
            config=config,  # 注入线程记忆
            context=ctx,  # 注入用户上下文
        )
        print(f"助手: {result.get('answer') or result['messages'][-1].content}")  # 打印回答
        if result.get("sql"):  # 若有 SQL
            print(f"SQL: {result['sql']}")  # 打印便于调试


if __name__ == "__main__":  # 仅脚本直跑时执行
    prepare_database()  # 准备表与样例数据
    llm = build_llm()  # 模型
    embeddings = build_embeddings()  # 向量
    store = build_store(embeddings)  # 长期记忆
    db = build_db()  # 数据库
    app = build_graph(llm, db, store)  # 编译图
    print_architecture_mermaid(app)  # 输出架构图
    run_demo(app)  # 启动交互
