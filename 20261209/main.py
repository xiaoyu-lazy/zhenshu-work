import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, NotRequired

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_model_call, wrap_tool_call
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BACKUP_NAME = os.getenv("OLLAMA_FALLBACK_MODEL", "").strip()


def make_model(name: str) -> ChatOllama:
    return ChatOllama(model=name, base_url=OLLAMA_BASE, temperature=0, reasoning=False, num_ctx=4096)


def check_env() -> bool:
    try:
        req = urllib.request.Request(OLLAMA_BASE + "/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.load(resp)
    except (urllib.error.URLError, OSError, ValueError):
        print(f"[错误] 连不上 Ollama：{OLLAMA_BASE}")
        print("请先执行 ollama serve，或在 .env 里改 OLLAMA_BASE_URL")
        return False

    names = [m.get("name", "") for m in tags.get("models", [])]
    if MODEL_NAME not in names:
        print(f"[错误] 本地没有模型 {MODEL_NAME}")
        print("当前已有：" + ("、".join(names) if names else "无"))
        print(f"请先执行 ollama pull {MODEL_NAME}")
        return False
    return True


WEATHER = {
    "北京": "晴，18°C，北风 2 级",
    "上海": "多云，22°C，东风 3 级",
    "广州": "小雨，26°C，南风 2 级",
    "成都": "阴，15°C，微风 1 级",
}

CITY_TZ = {"北京": 8, "上海": 8, "成都": 8, "东京": 9, "伦敦": 0, "纽约": -5}


@tool(description="查询指定城市的天气，返回天气、气温和风力。")
def get_weather(city: str) -> str:
    city = (city or "").strip()
    return WEATHER.get(city, f"{city or '该城市'}：晴，20°C，微风 1 级")


@tool(description="计算算术表达式，只支持数字和 + - * / ( )，例如 18*2。")
def calculate(expression: str) -> str:
    expr = (expression or "").strip()
    if not expr:
        return "无法计算：表达式为空"
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        return "无法计算：只允许数字和 + - * / 括号"
    try:
        return f"{expr} = {eval(expr, {'__builtins__': {}}, {})}"
    except ZeroDivisionError:
        return "无法计算：除数不能为 0"
    except Exception:
        return "无法计算：表达式格式不对"


@tool(description="查询指定城市的当前时间，返回年月日、时分和星期。")
def get_time(city: str) -> str:
    city = (city or "").strip()
    offset = CITY_TZ.get(city)
    if offset is None:
        return f"暂不支持城市：{city}"
    now = datetime.now(timezone(timedelta(hours=offset)))
    return now.strftime("%Y-%m-%d %H:%M ") + "星期" + "一二三四五六日"[now.weekday()]


WORKER_BASE_PROMPT = "你是从智能体。只完成这一次交代的一件事，不拆解、不派活，最多调用两次工具，然后用一句中文给出结果。"


@dataclass
class WorkerContext:
    task_focus: str = ""


@dynamic_prompt
def worker_dynamic_prompt(request: ModelRequest) -> str:
    focus = ""
    ctx = getattr(request.runtime, "context", None)
    if ctx is not None:
        focus = (getattr(ctx, "task_focus", None) or "").strip()
    if not focus:
        return WORKER_BASE_PROMPT
    return f"{WORKER_BASE_PROMPT}\n当前任务：{focus}"


worker_agent = create_agent(
    model=make_model(MODEL_NAME),
    tools=[get_weather, calculate, get_time],
    system_prompt=WORKER_BASE_PROMPT,
    middleware=[worker_dynamic_prompt],
    context_schema=WorkerContext,
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


class Todo(BaseModel):
    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def clean_todos(todos: list) -> list[dict]:
    if not isinstance(todos, list):
        return []
    checked, running = [], 0
    for item in todos[:20]:
        if isinstance(item, Todo):
            item = item.model_dump()
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(item.get("status", PENDING)).strip(), "")
        if not content or not status:
            continue
        if status == RUNNING:
            running += 1
            if running > 1:
                status = PENDING
        checked.append({"content": content, "status": status})
    return checked


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    mark = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}
    lines = [f"{mark[t['status']]} {t['content']}" for t in todos]
    lines.append(f"\n({sum(t['status'] == DONE for t in todos)}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    return Command(update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update})


def _final_text(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            if isinstance(content, str) and content.strip():
                return content
    return "从智能体没有返回内容"


@tool(description="提交完整任务列表并更新每项状态。每次都提交整表，不要只改一条。")
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    checked = clean_todos(todos)
    if checked and not any(t["status"] == RUNNING for t in checked):
        for item in checked:
            if item["status"] == PENDING:
                item["status"] = RUNNING
                break
    return _reply(render_todos(checked), runtime.tool_call_id or "", todos=checked, rounds_since_todo=0)


@tool(description="用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。")
def task(prompt: str, runtime: ToolRuntime) -> Command:
    tool_call_id = runtime.tool_call_id or ""
    prompt = (prompt or "").strip()
    if not prompt:
        return _reply("prompt 不能为空", tool_call_id)

    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if not running:
        todos = todos + [{"content": prompt, "status": RUNNING}]
        running = [todos[-1]]
        print("\n  [主智能体] 任务板是空的，已自动补一条进行中")

    print(f"\n  [Subagent started] {running[0]['content']}")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        context=WorkerContext(task_focus=running[0]["content"]),
        config={"recursion_limit": 20},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"    [sub] {call['name']}: {call['args']}")
    print("  [Subagent done]")

    rounds = int(runtime.state.get("rounds_since_todo") or 0) + 1
    return _reply(_final_text(result["messages"]), tool_call_id, rounds_since_todo=rounds, todos=todos)


class MasterState(AgentState):
    todos: NotRequired[list[dict]]
    rounds_since_todo: NotRequired[int]


MASTER_BASE_PROMPT = """你是主智能体，自己不查天气、不算数、不看时间，全部交给 task。
用 todo_write 维护任务板：每次提交完整列表，每项含 content 和 status（pending / in_progress / completed），同时只有一条 in_progress。
用 task 派当前 in_progress 的那一条。从智能体看不到我们的对话，prompt 必须自包含，前面拿到的数字要写进 prompt。

规则：
- 多步任务先 todo_write 建板，一步一条，不要合并。
- 再一次只派一条任务，一次回复只调用一个工具。
- 拿到结果后重新 todo_write：够用改 completed，并把下一条改成 in_progress。
- 全部完成后用中文汇总，不再调用工具。
"""


@dynamic_prompt
def master_dynamic_prompt(request: ModelRequest) -> str:
    todos = list(request.state.get("todos") or [])
    rounds = int(request.state.get("rounds_since_todo") or 0)
    reminder = ""
    if rounds >= 3:
        reminder = "\n<reminder>Update your todos.</reminder> 下一动作必须是 todo_write。"
    return f"{MASTER_BASE_PROMPT}\n当前任务板：\n{render_todos(todos)}\n距上次 todo_write {rounds} 轮。{reminder}"


@wrap_tool_call
def watch_tools(request, handler):
    result = handler(request)
    used_todo = request.tool_call["name"] == "todo_write"
    rounds = 0 if used_todo else int(request.state.get("rounds_since_todo") or 0) + 1
    if isinstance(result, Command):
        update = dict(result.update or {})
        update.setdefault("rounds_since_todo", rounds)
        return Command(update=update)
    return result


def retry_call(request: ModelRequest, handler):
    delay = 1
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as exc:
            print(f"  [重试] 第 {attempt + 1} 次失败：{type(exc).__name__}")
            if attempt == 2:
                if not BACKUP_NAME:
                    raise
                print(f"  [降级] 改用 {BACKUP_NAME}")
                return handler(request.override(model=make_model(BACKUP_NAME)))
            time.sleep(delay)
            delay *= 2


retry_model = wrap_model_call(retry_call)

master_agent = create_agent(
    model=make_model(MODEL_NAME),
    tools=[todo_write, task],
    system_prompt=MASTER_BASE_PROMPT,
    middleware=[master_dynamic_prompt, watch_tools, retry_model],
    state_schema=MasterState,
    checkpointer=InMemorySaver(),
)


def _show(update: dict) -> None:
    if update.get("todos") is not None:
        print("\n  [任务板]")
        for line in render_todos(update["todos"]).splitlines():
            print("    " + line)
    for message in update.get("messages") or []:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  -> {call['name']}({call['args']})")
        if getattr(message, "type", "") == "tool":
            print(f"  <- {message.name}: {str(message.content).splitlines()[0][:100]}")
        elif getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", None):
            print(f"  {message.content}")


def ask(question: str, thread_id: str = "default") -> None:
    print(f"\n用户：{question}")
    try:
        for event in master_agent.stream(
            {"messages": [HumanMessage(content=question)], "todos": [], "rounds_since_todo": 0},
            stream_mode="updates",
            config={"recursion_limit": 40, "configurable": {"thread_id": thread_id}},
        ):
            for node, update in event.items():
                print(f"\n[{node}]")
                _show(update or {})
    except Exception as exc:
        print(f"\n[失败] {type(exc).__name__}: {exc}")
        print("检查 Ollama 是否在运行、模型是否已下载，然后重跑。")


DEMO = "北京今天天气怎么样？气温乘以 2 是多少？顺便告诉我北京现在几点。"


def main() -> None:
    if not check_env():
        sys.exit(2)

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = " ".join(args).strip()

    if "--chat" in sys.argv:
        print("多轮模式，输入 exit 退出。")
        index = 1
        while True:
            try:
                line = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in {"exit", "quit"}:
                break
            ask(line, thread_id=f"chat-{index}")
            index += 1
        return

    if not question:
        question = input("请输入任务（回车用示例）：").strip() if "--ask" in sys.argv else DEMO
    ask(question)


if __name__ == "__main__":
    main()