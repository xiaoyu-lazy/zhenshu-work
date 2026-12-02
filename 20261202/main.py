
import os
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
THREAD_ID = "tool-loop-demo"

llm_with_tools = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0.1).bind_tools(TOOLS)


def agent_node(state: MessagesState):
    """大脑节点：带工具调用的模型。返回的 AIMessage 里可能带 tool_calls。"""
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))          # 自动执行 tool_calls，回写 ToolMessage

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    tools_condition,                                 # 有 tool_calls → "tools"，没有 → END
    {"tools": "tools", END: END},
)
builder.add_edge("tools", "agent")                   # 回边，循环的核心

graph = builder.compile(checkpointer=InMemorySaver())


def run_once(question: str, verbose: bool = True) -> str:
    """一轮问答；循环过程用 stream 逐步打印出来。"""
    config = {
        "configurable": {"thread_id": THREAD_ID},
        "recursion_limit": 12,                       # 防止工具死循环
    }
    inputs = {"messages": [HumanMessage(content=question)]}

    answer = ""
    for step in graph.stream(inputs, config, stream_mode="updates"):
        for node, update in step.items():
            msgs = update.get("messages", [])
            if node == "agent":
                last = msgs[-1]
                if last.tool_calls and verbose:
                    for call in last.tool_calls:
                        print(f"  [agent] 决定调用工具 {call['name']}({call['args']})")
                if last.content and verbose:
                    print(f"  [agent] 回答：{last.content}")
                if last.content:
                    answer = last.content
            elif node == "tools" and verbose:
                for msg in msgs:
                    print(f"  [tools] 结果：{msg.content}")
    return answer


def main():
    if "--graph" in sys.argv:
        text = graph.get_graph().draw_mermaid()
        out = Path(__file__).with_name("graph.mmd")
        out.write_text(text, encoding="utf-8")
        print(text)
        print(f"\n已写入 {out}")
        return

    if "--demo" in sys.argv:
        for q in ["今天成都天气怎么样？", "帮我算一下 37 + 58", "现在几点，再把刚才的结果乘以 2 的算式列一下"]:
            print(f"\n用户：{q}")
            run_once(q)
        return

    print(f"模型：{MODEL} @ {BASE_URL}（输入 exit 退出）")
    while True:
        question = input("\n用户：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            run_once(question)


if __name__ == "__main__":
    main()
