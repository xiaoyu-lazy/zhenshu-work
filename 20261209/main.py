import os
import re
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    ModelRequest,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
PRIMARY_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", PRIMARY_MODEL)


def make_model(name: str) -> ChatOllama:
    return ChatOllama(model=name, base_url=OLLAMA_BASE, temperature=0, reasoning=False)


model = make_model(PRIMARY_MODEL)
backup_model = None if FALLBACK_MODEL == PRIMARY_MODEL else make_model(FALLBACK_MODEL)

WEATHER = {
    "北京": "晴，18°C，北风 2 级",
    "上海": "多云，22°C，东风 3 级",
    "广州": "小雨，26°C，南风 2 级",
    "成都": "阴，15°C，微风 1 级",
}

CITY_TZ = {"北京": 8, "上海": 8, "成都": 8, "东京": 9, "伦敦": 0, "纽约": -5}


@tool(description="查询指定城市的当前天气，返回天气、气温和风力。")
def get_weather(city: str) -> str:
    return WEATHER.get(city, f"{city}：晴，20°C，微风 1 级")


@tool(description="计算只含数字和 + - * / ( ) 的算术表达式，例如 18*2。")
def calculate(expression: str) -> str:
    if not expression or not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"无法计算：{exc}"


@tool(description="查询指定城市的当前时间，返回年-月-日 时:分 星期。")
def get_time(city: str) -> str:
    offset = CITY_TZ.get(city.strip())
    if offset is None:
        return f"暂不支持城市：{city}"
    now = datetime.now(timezone(timedelta(hours=offset)))
    return now.strftime("%Y-%m-%d %H:%M ") + "星期" + "一二三四五六日"[now.weekday()]


SUB_SYSTEM = (
    "你是从智能体。只完成 prompt 里明确要求的那一件事，不扩展、不拆解、不再派发任务。"
    "需要天气就查天气，需要时间就查时间，需要算术必须调用 calculate，不许自己心算。"
    "最多调用 2 次工具，然后必须用一句简短中文给出最终结果。"
)

worker_agent = create_agent(model=model, tools=[get_weather, calculate, get_time], system_prompt=SUB_SYSTEM)

PENDING, RUNNING, DONE = "pending", "in_progress", "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


class Todo(BaseModel):
    content: str = Field(description="任务内容，一句话说清要做什么")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    if not isinstance(todos, list):
        raise ValueError("todos 必须是列表")
    if len(todos) > 20:
        raise ValueError("任务最多 20 条")

    checked, running = [], 0
    for index, item in enumerate(todos):
        if isinstance(item, Todo):
            item = item.model_dump()
        if not isinstance(item, dict):
            raise ValueError(f"todos[{index}] 必须是对象")
        content = str(item.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(item.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] 缺少 content")
        if not status:
            raise ValueError(f"todos[{index}] 状态非法：{item.get('status')}")
        running += status == RUNNING
        checked.append({"content": content, "status": status})

    if running > 1:
        raise ValueError("同一时刻只能有一条 in_progress")
    return checked


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "（空）"
    mark = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}
    lines = [f"{mark[t['status']]} {t['content']}" for t in todos]
    lines.append(f"\n({sum(t['status'] == DONE for t in todos)}/{len(todos)} 已完成)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    return Command(update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update})


@tool(description="提交完整任务列表并更新每项状态。每次都提交整表，不要只改一条。")
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    try:
        checked = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"错误：{exc}", runtime.tool_call_id or "")

    note = ""
    if checked and not any(t["status"] == RUNNING for t in checked):
        for item in checked:
            if item["status"] == PENDING:
                item["status"] = RUNNING
                note = f"\n（没有 in_progress，已自动把「{item['content']}」设为进行中）"
                break

    return _reply(render_todos(checked) + note, runtime.tool_call_id or "", todos=checked, rounds_since_todo=0)


def _final_text(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "（从智能体没有给出文字结果）"


@tool(description="把一条自包含的子任务交给从智能体，只拿回它的最终文字。从智能体不能再派发任务。")
def task(prompt: str, runtime: ToolRuntime) -> Command:
    call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("错误：prompt 不能为空", call_id)

    todos = list(runtime.state.get("todos") or [])
    running = [t for t in todos if t["status"] == RUNNING]
    if len(running) != 1:
        return _reply(
            "先别派活：现在没有 in_progress 的任务。" if not running else "in_progress 任务超过一条，无法执行。",
            call_id,
        )

    print("\n  [从智能体启动] " + running[0]["content"])
    result = worker_agent.invoke({"messages": [HumanMessage(content=prompt)]}, config={"recursion_limit": 30})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"    [子] {call['name']}({call['args']})")
    answer = _final_text(result["messages"])
    print("  [从智能体结束] " + answer.replace("\n", " ")[:120])
    return _reply(answer, call_id)


class DuoState(AgentState):
    todos: list[dict]
    rounds_since_todo: int


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数、不看时间，全部交给从智能体。
用 todo_write 维护任务板：每次提交完整列表，每项含 content 和 status（pending / in_progress / completed），同时只能有一条 in_progress，最多 20 条。
用 task 把当前 in_progress 的那条任务派给从智能体。它有一份全新对话，看不到我们之前的聊天，所以 prompt 必须自包含：前面已经拿到的数字要原样写进去。
你只能看到从智能体的最终文字，看不到它的工具过程。

规则：
- 多步任务先 todo_write 建板：一步一条，不要合并，一项 in_progress，其余 pending。
- 再 task 派活：一次只派任务板上那一条 in_progress，prompt 只写这一条要做什么；不要一次把几件事塞进同一个 prompt。
- 一次回复只调用一个工具。
- 拿到结果后重新 todo_write：够用就 completed 并把下一条改成 in_progress，不够就退回 pending。
- 收到 <reminder>Update your todos.</reminder> 时，下一个动作必须是 todo_write。
- 全部 completed 后用中文汇总最终答案，不再调用工具。
"""


@dynamic_prompt
def inject_todos(request: ModelRequest) -> str:
    return f"{MASTER_PROMPT}\n\n当前任务板：\n{render_todos(request.state.get('todos') or [])}"


@wrap_tool_call
def track_rounds(request, handler):
    used_todo = request.tool_call["name"] == "todo_write"
    result = handler(request)

    if used_todo:
        rounds, reminder = 0, None
    else:
        rounds = (request.state.get("rounds_since_todo") or 0) + 1
        reminder = None
        if rounds >= 3:
            reminder = HumanMessage(content="<reminder>Update your todos.</reminder>")
            rounds = 0

    if isinstance(result, Command):
        update = dict(result.update or {})
        messages = list(update.get("messages") or [])
        if reminder:
            messages.append(reminder)
        update["messages"] = messages
        update["rounds_since_todo"] = rounds
        return replace(result, update=update)

    if isinstance(result, ToolMessage):
        return Command(
            update={
                "messages": [result, *([reminder] if reminder else [])],
                "rounds_since_todo": rounds,
            }
        )
    return result


@wrap_model_call
def retry_model(request: ModelRequest, handler):
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as exc:
            print(f"  [中间件] 第 {attempt + 1} 次调用失败：{type(exc).__name__}: {exc}")
    if backup_model is None:
        raise RuntimeError("主模型连续 3 次失败，且未配置 OLLAMA_FALLBACK_MODEL")
    print(f"  [中间件] 降级到备用模型 {FALLBACK_MODEL}")
    return handler(request.override(model=backup_model))


master_agent = create_agent(
    model=model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    middleware=[inject_todos, track_rounds, retry_model],
    state_schema=DuoState,
)


def show(update: dict) -> None:
    if update.get("todos") is not None:
        print("\n  [任务板]")
        for line in render_todos(update["todos"]).splitlines():
            print("    " + line)
    for message in update.get("messages") or []:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  -> {call['name']}({call['args']})")
        if getattr(message, "type", "") == "tool":
            print(f"  <- {message.name}: {str(message.content).replace(chr(10), ' / ')[:160]}")
        elif getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", None):
            print(f"  {message.content}")


def ask(question: str) -> None:
    print(f"\n用户：{question}")
    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)], "todos": [], "rounds_since_todo": 0},
        stream_mode="updates",
        config={"recursion_limit": 80},
    ):
        for node, update in event.items():
            print(f"\n[{node}]")
            show(update or {})


DEMO = "北京今天天气怎么样？气温乘以 2 是多少？顺便告诉我北京现在几点。"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--ask" in sys.argv:
        question = " ".join(args).strip() or input("请输入任务：").strip()
    else:
        question = " ".join(args).strip() or DEMO
    ask(question)


if __name__ == "__main__":
    main()