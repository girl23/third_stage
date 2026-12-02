# LangGraph 有记忆聊天 demo：工具循环 + 内存检查点，不落库、不写本地文件
from typing import Annotated  # 用于给状态字段加 reducer 注解
from typing_extensions import TypedDict  # 定义图状态结构

from langchain_ollama import ChatOllama  # 本地 Ollama 聊天模型封装
from langchain.tools import tool  # 将普通函数装饰为可绑定工具
from langchain_core.messages import HumanMessage, BaseMessage  # 消息类型
from langgraph.graph import StateGraph, START, END  # 状态图与起止节点
from langgraph.graph.message import add_messages  # 消息列表追加合并 reducer
from langgraph.prebuilt import ToolNode, tools_condition  # 预置工具节点与路由条件
from langgraph.checkpoint.memory import InMemorySaver  # 进程内记忆，不写磁盘


# ---------- 模型：单一职责，只负责创建 LLM ----------
def build_model() -> ChatOllama:
    """创建绑定本地 Ollama 的聊天模型。"""
    return ChatOllama(  # 实例化 Ollama 客户端
        model="qwen3.5:9b",  # 使用指定模型
        base_url="http://localhost:11434",  # 本地 Ollama 服务地址
    )


# ---------- 工具：单一职责，每个工具只做一件事 ----------
@tool  # 装饰为 LangChain 工具，自动生成调用 schema
def get_weather(city: str) -> str:
    """根据城市名称查询天气（演示用假数据）。"""
    return f"{city}今天晴，气温 25 度。"  # 返回模拟天气文案


@tool  # 装饰为 LangChain 工具
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b  # 返回加法结果


TOOLS = [get_weather, add]  # 工具列表，集中注册，便于扩展


# ---------- 状态：高内聚，只描述图中流转数据 ----------
class ChatState(TypedDict):
    """图状态：仅维护对话消息列表。"""
    messages: Annotated[list[BaseMessage], add_messages]  # 新消息自动追加到历史


# ---------- 节点：聊天节点只负责调用模型 ----------
def make_chat_node(model: ChatOllama):
    """工厂函数：注入已绑定工具的模型，返回聊天节点。"""
    model_with_tools = model.bind_tools(TOOLS)  # 把工具 schema 绑定到模型
    print('make_chat_node----------')
    def chat_node(state: ChatState) -> dict:
        """根据当前消息历史调用模型，产出新的 AI 回复。"""
        print('chat_node----------')
        response = model_with_tools.invoke(state["messages"])  # 携带完整记忆调用
        return {"messages": [response]}  # 通过 reducer 写入状态

    return chat_node  # 返回闭包节点，保持低耦合


# ---------- 建图：编排路由，不掺杂业务细节 ----------
def build_graph(model: ChatOllama):
    """组装「聊天 <-> 工具」循环图，并挂上内存记忆。"""
    graph = StateGraph(ChatState)  # 创建以 ChatState 为状态的图
    graph.add_node("chat", make_chat_node(model))  # 注册聊天节点
    graph.add_node("tools", ToolNode(TOOLS))  # 注册工具执行节点⭐
    graph.add_edge(START, "chat")  # 入口进入聊天
    graph.add_conditional_edges(  # 按是否有 tool_calls 分支
        "chat",  # 源节点
        tools_condition,  # 有工具调用 -> tools，否则 -> END
        {"tools": "tools", END: END},  # 显式映射目标
    )#⭐
    graph.add_edge("tools", "chat")  # 工具结果回流聊天，形成循环
    memory = InMemorySaver()  # 进程内检查点，跨轮次保留消息
    return graph.compile(checkpointer=memory)  # 编译可执行图


# ---------- 交互：CLI 只负责读写用户输入 ----------
def run_chat(app) -> None:
    """命令行循环：同一 thread_id 下实现有记忆对话。"""
    config = {"configurable": {"thread_id": "demo-user-1"}}  # 会话线程键，隔离记忆
    print("有记忆聊天已启动，输入 exit 退出。")  # 提示启动信息
    while True:  # 持续多轮对话
        user_text = input("你: ").strip()  # 读取用户输入并去空白
        if user_text.lower() == "exit":  # 退出指令
            print("再见。")  # 友好结束提示
            break  # 跳出循环
        result = app.invoke(  # 执行一轮图（内部可能多次工具循环）
            {"messages": [HumanMessage(content=user_text)]},  # 仅追加本轮用户消息
            config=config,  # 同一 thread 自动加载历史
        )
        print(f"助手: {result['messages'][-1].content}")  # 打印最新助手回复


# ---------- 架构图：单一职责，只负责导出 mermaid 图 ----------
def export_architecture(app) -> None:
    """用 LangGraph mermaid 插件导出架构图到项目根目录。"""
    app.get_graph().draw_mermaid_png(output_file_path="./graph_chat.png")  # 绘制 PNG
    print("架构图已保存: ./graph_chat.png")  # 提示输出路径


# ---------- 入口：组装依赖并启动 ----------
if __name__ == "__main__":  # 仅直接运行本文件时执行
    llm = build_model()  # 创建模型
    app = build_graph(llm)  # 编译带记忆的工具循环图
    export_architecture(app)  # 先导出架构图
    run_chat(app)  # 再进入交互聊天
