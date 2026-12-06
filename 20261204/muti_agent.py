"""多 Agent 分发聊天 Demo：主 Agent 路由，学科子图作答，内存记忆。"""
from typing import Literal  # 路由返回值类型约束

from pydantic import BaseModel, Field  # 工具入参 schema
from langchain_core.tools import tool  # 声明可调用工具
from langchain_ollama import ChatOllama  # 本地 Ollama 模型
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # 提示词模板
from langchain_core.messages import AIMessage  # AI 消息类型
from langgraph.graph import StateGraph, START, END  # 图构建与起止
from langgraph.graph.message import MessagesState  # 消息状态（自带 add_messages）
from langgraph.prebuilt import ToolNode  # 预置工具执行节点
from langgraph.checkpoint.memory import InMemorySaver  # 进程内记忆（不落盘）


# ---------- 模型 ----------
def build_llm() -> ChatOllama:
    """创建本地 qwen 模型客户端。"""
    return ChatOllama(model="qwen3.5:9b", base_url="http://localhost:11434")  # 连接本机 Ollama


LLM = build_llm()  # 全局复用同一模型实例


# ---------- 子图：单一职责 = 只答某一学科 ----------
def build_subject_subgraph(system_prompt: str):
    """按系统提示构建学科子图：START → expert → END。"""

    def expert(state: MessagesState) -> dict:
        """学科专家节点：用专属提示词回答。"""
        prompt = ChatPromptTemplate.from_messages(  # 组装系统提示 + 历史消息
            [
                ("system", system_prompt),  # 学科角色设定
                MessagesPlaceholder(variable_name="messages"),  # 注入对话历史
            ]
        )
        chain = prompt | LLM  # 提示词管道接到模型
        return {"messages": [chain.invoke({"messages": state["messages"]})]}  # 追加 AI 回复

    g = StateGraph(MessagesState)  # 子图状态与主图消息字段对齐
    g.add_node("expert", expert)  # 注册专家节点
    g.add_edge(START, "expert")  # 入口进专家
    g.add_edge("expert", END)  # 答完结束子图
    return g.compile()  # 编译为可嵌套节点


sub_graph_math = build_subject_subgraph("你是数学老师，只解答数学问题，简洁准确。")  # 数学子图
sub_graph_chinese = build_subject_subgraph("你是语文老师，只解答语文问题，简洁准确。")  # 语文子图
sub_graph_english = build_subject_subgraph("你是英语老师，只解答英语问题，简洁准确。")  # 英语子图


# ---------- 分发工具：主 Agent 只负责选路 ----------
class TransferInput(BaseModel):
    """转交学科专家的入参。"""
    reason: str = Field(description="转交原因，一句话说明学科类型")  # 供模型填写的理由


@tool(args_schema=TransferInput)
def transfer_to_math(reason: str) -> str:
    """数学相关问题请调用此工具，转交数学专家。"""
    return f"已转交数学专家：{reason}"  # ToolNode 执行后写入 ToolMessage


@tool(args_schema=TransferInput)
def transfer_to_chinese(reason: str) -> str:
    """语文相关问题请调用此工具，转交语文专家。"""
    return f"已转交语文专家：{reason}"  # 标记语文路由


@tool(args_schema=TransferInput)
def transfer_to_english(reason: str) -> str:
    """英语相关问题请调用此工具，转交英语专家。"""
    return f"已转交英语专家：{reason}"  # 标记英语路由


DISPATCH_TOOLS = [transfer_to_math, transfer_to_chinese, transfer_to_english]  # 工具列表
TOOL_TO_SUBGRAPH = {  # 工具名 → 子图节点名
    "transfer_to_math": "sub_graph_math",
    "transfer_to_chinese": "sub_graph_chinese",
    "transfer_to_english": "sub_graph_english",
}


# ---------- 主 Agent ----------
def supervisor(state: MessagesState) -> dict:
    """主 Agent：能答则答，学科题则调转交工具。"""
    prompt = ChatPromptTemplate.from_messages(  # 主 Agent 系统设定
        [
            (
                "system",
                "你是个人助手。数学题调用 transfer_to_math；"
                "语文题调用 transfer_to_chinese；英语题调用 transfer_to_english；"
                "其它问题你自己简洁回答，不要调用工具。",
            ),
            MessagesPlaceholder(variable_name="messages"),  # 带记忆的对话上下文
        ]
    )
    chain = prompt | LLM.bind_tools(DISPATCH_TOOLS)  # 绑定分发工具
    return {"messages": [chain.invoke({"messages": state["messages"]})]}  # 返回 AI / tool_calls


def route_after_supervisor(state: MessagesState) -> Literal["tool_node", "__end__"]:
    """主 Agent 之后：有工具调用则进 ToolNode，否则结束（主 Agent 已回答）。"""
    last = state["messages"][-1]  # 取最后一条消息
    if isinstance(last, AIMessage) and last.tool_calls:  # 存在 tool_calls
        return "tool_node"  # 去执行分发工具
    return END  # 普通回答直接结束


def route_after_tools(state: MessagesState) -> str:
    """ToolNode 之后：按工具名路由到对应学科子图。"""
    for msg in reversed(state["messages"]):  # 从后往前找最近一次 AI 工具调用
        if isinstance(msg, AIMessage) and msg.tool_calls:  # 定位含 tool_calls 的 AIMessage
            name = msg.tool_calls[0]["name"]  # 取第一个工具名
            return TOOL_TO_SUBGRAPH[name]  # 映射到子图节点
    return END  # 兜底结束


# ---------- 主图组装 ----------
def build_main_graph():
    """组装主图：supervisor → tools → 学科子图。"""
    g = StateGraph(MessagesState)  # 主图状态
    g.add_node("supervisor", supervisor)  # 主 Agent 节点
    g.add_node("tool_node", ToolNode(DISPATCH_TOOLS))  # 工具执行节点
    g.add_node("sub_graph_math", sub_graph_math)  # 嵌套数学子图
    g.add_node("sub_graph_chinese", sub_graph_chinese)  # 嵌套语文子图
    g.add_node("sub_graph_english", sub_graph_english)  # 嵌套英语子图
    g.add_edge(START, "supervisor")  # 入口进主 Agent
    g.add_conditional_edges("supervisor", route_after_supervisor, ["tool_node", END])  # 是否调工具
    g.add_conditional_edges(  # 工具执行后进哪一学科子图
        "tool_node",
        route_after_tools,
        ["sub_graph_math", "sub_graph_chinese", "sub_graph_english", END],
    )
    g.add_edge("sub_graph_math", END)  # 数学答完结束
    g.add_edge("sub_graph_chinese", END)  # 语文答完结束
    g.add_edge("sub_graph_english", END)  # 英语答完结束
    return g.compile(checkpointer=InMemorySaver())  # 编译并挂上内存记忆


graph = build_main_graph()  # 编译后的可运行图


def draw_architecture() -> None:
    """用 LangGraph mermaid 插件导出架构图。"""
    from pathlib import Path  # 定位脚本目录
    out = Path(__file__).with_name("graph_muti_agent.png")  # 与本文件同目录
    graph.get_graph().draw_mermaid_png(output_file_path=str(out))  # 输出 PNG
    print(f"架构图已保存: {out}")  # 打印路径


def main() -> None:
    """交互循环：同一 thread_id 保持多轮记忆。"""
    draw_architecture()  # 先导出架构图
    config = {"configurable": {"thread_id": "multi-agent-demo"}}  # 会话线程 ID
    print("多 Agent 聊天已启动（输入 exit 退出）")  # 提示
    while True:  # 多轮对话
        user_input = input("\n[你] ").strip()  # 读取用户输入
        if user_input.lower() in {"exit", "quit", "q"}:  # 退出命令
            print("再见！")  # 告别
            break  # 结束循环
        result = graph.invoke({"messages": [("user", user_input)]}, config=config)  # 带记忆调用
        print(f"[AI] {result['messages'][-1].content}")  # 打印最终回复


if __name__ == "__main__":  # 脚本入口
    main()  # 启动 Demo
