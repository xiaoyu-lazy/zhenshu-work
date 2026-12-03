"""多 Agent 主从模式：一个主控（supervisor）+ 三个从属（worker）。

图结构：
    START → supervisor ──派活──→ weather_worker ─┐
                        ├────────→ math_worker ───┼→ 回 supervisor → … → END
                        └────────→ doc_worker ────┘

- supervisor：只做编排。理解需求、拆任务、决定交给谁、拿到结果后汇总成一句回答。
- *_worker：每个都是一张独立编译的子图（自己的 system prompt + 自己的工具 + 自己的
  ToolNode 循环），彼此不知道对方存在，只对自己那摊活负责。
- 主从之间的"交接协议"复用工具调用：主控派活 = 一条 AIMessage 里的 tool_call，
  下属干完活 = 一条对应 tool_call_id 的 ToolMessage。所以主控不需要额外发明状态字段，
  MessagesState 本身就装得下整个上下级对话。

用法：
    python main.py            # 交互对话（同 thread_id，保留多轮记忆）
    python main.py --demo     # 跑内置问题，观察完整的分派过程
    python main.py --graph    # 导出图结构（graph.mmd / graph.png）
"""

import os
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

try:  # .env 存在就加载，没有也不影响运行
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------- 模型
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

model = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0.1)


# ---------------------------------------------------------------- 从属工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市今天的天气。"""
    fake = {"北京": "晴，18~26℃", "成都": "多云转小雨，16~22℃", "上海": "阴，20~25℃"}
    return f"{city}今天{fake.get(city, '晴，20~27℃')}"


@tool
def add(a: float, b: float) -> float:
    """两数相加。"""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """两数相乘。"""
    return a * b


NOTES = {
    "子图": "子图就是把一张编译好的图当节点塞进主图，父图与子图各管各的 state，"
            "同名字段自动共享，不同名字段互不可见。",
    "checkpointer": "checkpointer 按 thread_id 保存每一步的 state 快照，"
                    "所以同一个 thread_id 再 invoke 会自动接上历史。",
    "send": "Send 用于在条件边里把一次分叉成 N 个并行任务，每个任务拿到自己的入参。",
    "toolnode": "ToolNode 读取最后一条 AIMessage 的 tool_calls，逐个执行并按 tool_call_id 回写 ToolMessage。",
}


@tool
def search_docs(keyword: str) -> str:
    """在本地 LangGraph 学习笔记里检索概念解释，keyword 传要查的概念名。"""
    for key, text in NOTES.items():
        if key in keyword.lower() or keyword in key:
            return f"《{key}》：{text}"
    return f"笔记里没有「{keyword}」，可查：{'、'.join(NOTES)}"


# ---------------------------------------------------------------- 从属 Agent（子图）
def build_worker(name: str, system_prompt: str, worker_tools: list):
    """把"一个 agent 节点 + 一个 ToolNode"的循环打包成一张可独立运行的子图。"""
    llm = model.bind_tools(worker_tools)

    def agent(state: MessagesState):
        return {"messages": [llm.invoke([SystemMessage(system_prompt), *state["messages"]])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(worker_tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(name=name)


weather_worker = build_worker(
    "weather_worker",
    "你是天气专员。只处理天气相关的问题，必须调用 get_weather 工具拿数据，"
    "不要编造温度，不要回答与天气无关的事。拿到数据后用一句话说清楚城市、天气和气温。",
    [get_weather],
)

math_worker = build_worker(
    "math_worker",
    "你是数学专员。只做数值计算，必须调用 add / multiply 工具算出结果，"
    "先写算式再给结果，不要凭感觉口算。",
    [add, multiply],
)

doc_worker = build_worker(
    "doc_worker",
    "你是资料专员。只回答 LangGraph 的概念类问题，先调用 search_docs 查笔记，"
    "再基于检索到的内容解释，查不到就如实说笔记里没有。",
    [search_docs],
)


# ---------------------------------------------------------------- 主控 Agent
def make_handoff(tool_name: str, description: str, subgraph):
    """把子 Agent 包装成一个"派活工具"：主控看到的是工具，实际跑的是整张子图。"""

    def handoff(task: str) -> str:
        result = subgraph.invoke(
            {"messages": [HumanMessage(content=task)]},
            config={"recursion_limit": 12},
        )
        return result["messages"][-1].content or "（下属没有产出内容）"

    handoff.__name__ = tool_name
    handoff.__doc__ = description
    return tool(handoff)


delegate_weather = make_handoff(
    "delegate_weather",
    "把任务交给天气专员。task 写成一句完整指令，例如「查一下成都今天的天气和气温」。",
    weather_worker,
)

delegate_math = make_handoff(
    "delegate_math",
    "把任务交给数学专员。task 里要带全数字和运算要求，例如「计算 37 加 58，再乘以 2」。",
    math_worker,
)

delegate_doc = make_handoff(
    "delegate_doc",
    "把任务交给资料专员。task 写清要查的概念，例如「解释一下 LangGraph 的 checkpointer」。",
    doc_worker,
)

HANDOFF_TOOLS = [delegate_weather, delegate_math, delegate_doc]
supervisor_llm = model.bind_tools(HANDOFF_TOOLS)

SUPERVISOR_PROMPT = (
    "你是主控 Agent，手下有三个专员：天气专员（delegate_weather）、"
    "数学专员（delegate_math）、资料专员（delegate_doc）。\n"
    "规则：\n"
    "1. 你自己不查天气、不算数、不查笔记，一切具体工作都派给对应专员。\n"
    "2. 一次只派一个任务：一次只能调用一个工具，等下属把结果交回来再决定下一步。\n"
    "3. 派活时把必要背景写进 task（比如用户说的城市名、要算的数字），下属看不到用户的原始提问。\n"
    "4. 下属结果回来后，用中文一两句话汇总给用户，不要复述下属的计算过程。\n"
    "5. 问题与三个专员都无关时，直接自己回答，不要调用任何工具。"
)


def supervisor(state: MessagesState):
    response = supervisor_llm.invoke([SystemMessage(content=SUPERVISOR_PROMPT), *state["messages"]])

    # 主从模式一次只派一个活：模型偶尔一次吐多个 tool_call，
    # 只留第一个，避免出现"有 tool_call 却没有对应 ToolMessage"的悬空调用。
    if len(response.tool_calls) > 1:
        response.tool_calls = response.tool_calls[:1]

    return {"messages": [response]}


NODE_BY_TOOL = {
    "delegate_weather": "weather_worker",
    "delegate_math": "math_worker",
    "delegate_doc": "doc_worker",
}


def route_from_supervisor(state: MessagesState) -> str:
    """没有工具调用 = 主控已经能自己回答 → 结束；否则按工具名跳到对应下属。"""
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    return NODE_BY_TOOL.get(calls[0]["name"], END)


def make_worker_node(handoff_tool, node_name: str):
    """主图里的下属节点：把主控的那条 tool_call 变成一次真实子图运行，再回一条 ToolMessage。"""

    def node(state: MessagesState):
        call = state["messages"][-1].tool_calls[0]
        answer = handoff_tool.invoke(call["args"])
        return {
            "messages": [
                ToolMessage(content=str(answer), tool_call_id=call["id"], name=node_name)
            ]
        }

    node.__name__ = node_name
    return node


# ---------------------------------------------------------------- 组装主图
builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor)
builder.add_node("weather_worker", make_worker_node(delegate_weather, "weather_worker"))
builder.add_node("math_worker", make_worker_node(delegate_math, "math_worker"))
builder.add_node("doc_worker", make_worker_node(delegate_doc, "doc_worker"))

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    ["weather_worker", "math_worker", "doc_worker", END],
)
for worker_node in ("weather_worker", "math_worker", "doc_worker"):
    builder.add_edge(worker_node, "supervisor")

graph = builder.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------- 运行
def run_once(question: str, thread_id: str = "main", verbose: bool = True) -> str:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 24}
    answer = ""

    for step in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config,
        stream_mode="updates",
    ):
        for node, update in step.items():
            msgs = (update or {}).get("messages") or []
            if not msgs:
                continue
            last = msgs[-1]

            if node == "supervisor":
                if getattr(last, "tool_calls", None):
                    call = last.tool_calls[0]
                    if verbose:
                        print(f"  [主控] 派活 → {call['name']}：{call['args'].get('task')}")
                elif last.content:
                    answer = last.content
                    if verbose:
                        print(f"  [主控] 汇总：{last.content}")
            elif verbose:
                print(f"  [{node}] 交回：{last.content}")

    return answer


def export_graph() -> None:
    here = Path(__file__).parent
    mermaid = graph.get_graph().draw_mermaid()
    (here / "graph.mmd").write_text(mermaid, encoding="utf-8")
    print(mermaid)
    try:
        graph.get_graph().draw_mermaid_png(output_file_path=str(here / "graph.png"))
        print(f"\n已导出 {here / 'graph.mmd'} 和 {here / 'graph.png'}")
    except Exception as exc:
        print(f"\n已导出 {here / 'graph.mmd'}（画 PNG 需要联网，跳过：{type(exc).__name__}）")


def main() -> None:
    if "--graph" in sys.argv:
        export_graph()
        return

    if "--demo" in sys.argv:
        questions = [
            "成都今天天气怎么样？",
            "帮我算一下 37 加 58 等于多少",
            "先查一下成都天气，然后再帮我算 16 乘以 3",
            "LangGraph 的 checkpointer 是干嘛的？",
            "讲个冷笑话吧",  # 三个专员都接不了，主控应直接回答
        ]
        for q in questions:
            print(f"\n用户：{q}")
            run_once(q)
        return

    print(f"模型：{MODEL} @ {BASE_URL}（输入 exit 退出）")
    while True:
        question = input("\n用户：").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("再见！")
            break
        if question:
            run_once(question)


if __name__ == "__main__":
    main()