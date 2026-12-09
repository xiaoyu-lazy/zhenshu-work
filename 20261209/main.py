import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_model_call, wrap_tool_call
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BACKUP_NAME = os.getenv("OLLAMA_FALLBACK_MODEL", "").strip()


def make_model(name: str) -> ChatOllama:
    return ChatOllama(model=name, base_url=BASE_URL, temperature=0, reasoning=False, num_ctx=4096)


def check_ollama() -> bool:
    try:
        req = urllib.request.Request(BASE_URL + "/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.load(resp)
    except (urllib.error.URLError, OSError, ValueError):
        print(f"[错误] 连不上 Ollama：{BASE_URL}")
        print("请先启动 Ollama（ollama serve），或改 .env 里的 OLLAMA_BASE_URL。")
        return False

    names = [m.get("name", "") for m in tags.get("models", [])]
    if MODEL_NAME not in names:
        print(f"[错误] 本地没有模型 {MODEL_NAME}")
        print("现有模型：" + ("、".join(names) if names else "无"))
        print(f"请执行：ollama pull {MODEL_NAME}")
        return False
    return True


WEATHER = {
    "北京": "晴，18°C，北风 2 级",
    "上海": "多云，22°C，东风 3 级",
    "广州": "小雨，26°C，南风 2 级",
    "成都": "阴，15°C，微风 1 级",
}

CITY_TZ = {"北京": 8, "上海": 8, "成都": 8, "东京": 9, "伦敦": 0, "纽约": -5}


@tool(description="查询指定城市的天气，返回天气、气温、风力。支持北京、上海、广州、成都等城市。")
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


WORKER_PROMPT = (
    "你是执行智能体。只完成用户这一次交代的一件事，不要拆解、不要派活。"
    "需要天气用 get_weather，需要时间用 get_time，需要算术必须用 calculate，不要心算。"
    "工具最多调用两次，然后用一句中文给出结果。"
)

worker_agent = create_agent(model=make_model(MODEL_NAME), tools=[get_weather, calculate, get_time], system_prompt=WORKER_PROMPT)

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
    content: str = Field(description="要做的事，一句话")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def clean_todos(todos) -> list:
    if not isinstance(todos, list):
        return []
    result, running = [], 0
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
        result.append({"content": content, "status": status})
    return result


def render_todos(todos: list) -> str:
    if not todos:
        return "（还没有任务）"
    mark = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}
    lines = [f"{mark[t['status']]} {t['content']}" for t in todos]
    lines.append(f"({sum(t['status'] == DONE for t in todos)}/{len(todos)} 已完成)")
    return "\n".join(lines)


def reply(text: str, call_id: str, **update) -> Command:
    return Command(update={"messages": [ToolMessage(content=text, tool_call_id=call_id)], **update})


@tool(description="提交完整的任务列表并更新状态。每次都提交整张表，不要只改一条。")
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    board = clean_todos(todos)
    if board and not any(t["status"] == RUNNING for t in board):
        for item in board:
            if item["status"] == PENDING:
                item["status"] = RUNNING
                break
    return reply(render_todos(board), runtime.tool_call_id or "", todos=board)


def last_text(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) and content.strip() else "（子智能体没有返回内容）"
    return "（子智能体没有返回内容）"


@tool(description="把一件具体的事交给执行智能体去做，拿回它的结果。一次只交一件。")
def task(prompt: str, runtime: ToolRuntime) -> Command:
    call_id = runtime.tool_call_id or ""
    prompt = (prompt or "").strip()
    if not prompt:
        return reply("任务内容不能为空", call_id)

    todos = list(runtime.state.get("todos") or [])
    running = [t for t in todos if t["status"] == RUNNING]
    if not running:
        todos = todos + [{"content": prompt, "status": RUNNING}]
        running = [todos[-1]]
        print("\n  [主智能体] 任务板是空的，自动建了一条任务")

    print(f"\n  [执行] {running[0]['content']}")
    result = worker_agent.invoke({"messages": [HumanMessage(content=prompt)]}, config={"recursion_limit": 20})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"    [工具] {call['name']}({call['args']})")
    answer = last_text(result["messages"])
    print(f"  [结果] {answer.splitlines()[0][:100]}")
    return reply(answer, call_id, todos=todos)


class DuoState(AgentState):
    todos: list
    rounds: int


MASTER_PROMPT = """你是主智能体，自己不算数、不查天气、不查时间，都交给 task 去办。

办事方法：
1. 先把要做的事用 todo_write 列出来，一条 in_progress，其余 pending。
2. 再用 task 派第一件事，prompt 要写清楚这件事本身，因为执行智能体看不到我们的对话；前面得到的数据要写进去。
3. 拿到结果后 todo_write 更新状态，把下一条设为 in_progress。
4. 全部完成后，用中文把结果汇总给用户，不要再调用工具。

注意：一次回复只调用一个工具；任务板只列真正要动手的步骤，汇总不算一条，最多 5 条。
"""


@dynamic_prompt
def show_board(request: ModelRequest) -> str:
    return f"{MASTER_PROMPT}\n当前任务板：\n{render_todos(request.state.get('todos') or [])}"


@wrap_tool_call
def watch_tools(request, handler):
    rounds = int(request.state.get("rounds") or 0)
    name = request.tool_call["name"]
    result = handler(request)
    rounds = 0 if name == "todo_write" else rounds + 1
    if isinstance(result, Command):
        update = dict(result.update or {})
        update["rounds"] = rounds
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
                print(f"  [降级] 换用 {BACKUP_NAME}")
                return handler(request.override(model=make_model(BACKUP_NAME)))
            time.sleep(delay)
            delay *= 2


retry_model = wrap_model_call(retry_call)

master_agent = create_agent(
    model=make_model(MODEL_NAME),
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    middleware=[show_board, watch_tools, retry_model],
    state_schema=DuoState,
)


def print_update(update: dict) -> None:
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


def run(question: str) -> None:
    print(f"\n用户：{question}")
    try:
        for event in master_agent.stream(
            {"messages": [HumanMessage(content=question)], "todos": [], "rounds": 0},
            stream_mode="updates",
            config={"recursion_limit": 40},
        ):
            for node, update in event.items():
                print(f"\n[{node}]")
                print_update(update or {})
    except Exception as exc:
        print(f"\n[失败] {type(exc).__name__}: {exc}")
        print("建议：确认 Ollama 在运行、模型已下载，然后重跑一次。")


DEMO = "北京今天天气怎么样？气温乘以 2 是多少？顺便告诉我北京现在几点。"


def main() -> None:
    if not check_ollama():
        sys.exit(2)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = " ".join(args).strip()
    if not question:
        question = input("请输入任务（直接回车用示例）：").strip() if "--ask" in sys.argv else DEMO
    run(question)


if __name__ == "__main__":
    main()