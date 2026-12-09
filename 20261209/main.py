# =============================================================================
# 20261209 作业：主从协作智能体（create_agent + dynamic_prompt），本地 Ollama 运行
#
# 阅读顺序建议：
#   1. 常量与模型工厂        —— 第 1 段
#   2. 环境自检              —— 第 2 段（先确认 Ollama 和模型在，再谈业务）
#   3. 三个工具（从智能体用）  —— 第 3 段
#   4. 从智能体 + 它的动态提示 —— 第 4 段
#   5. 任务板（Todo）         —— 第 5 段
#   6. 主智能体的两个工具      —— 第 6 段（todo_write / task）
#   7. 主智能体状态与提示词    —— 第 7 段
#   8. 三个中间件             —— 第 8 段
#   9. 组装 + 打印 + 入口      —— 第 9 段
#
# 核心一句话：主智能体只做计划（todo_write）和派活（task），
#            真正干活的是从智能体，两边只通过「工具调用 + 一段文字」通信。
# =============================================================================

# 标准库：json 用来解析 Ollama 返回的 JSON（模型列表）
import json
# 标准库：os 用来读环境变量
import os
# 标准库：re 用正则校验算术表达式，防止 eval 被注入
import re
# 标准库：sys 用来取命令行参数、设置退出码
import sys
# 标准库：time 用于重试时的退避等待
import time
# 标准库：urllib.error 捕获网络异常（连接失败会抛 URLError）
import urllib.error
# 标准库：urllib.request 用来发一个最简单的 HTTP 请求做自检
import urllib.request
# 标准库：dataclass 用来定义 WorkerContext（只想装数据，不想写样板代码）
from dataclasses import dataclass
# 标准库：datetime / timedelta / timezone 用来算各城市当前时间
from datetime import datetime, timedelta, timezone
# 标准库：Literal 限定状态的取值；NotRequired 表示 state 里这个字段可以不传
from typing import Literal, NotRequired

# 第三方：读取 .env 文件，把配置塞进环境变量
from dotenv import load_dotenv
# 第三方：create_agent 是 LangChain 1.x 的高层封装，一行就能得到一个 agent
#        AgentState 是它默认的状态结构（自带 messages 通道）
from langchain.agents import AgentState, create_agent
# 第三方：三个中间件装饰器 + 请求对象
#        ModelRequest 是「调模型前」的上下文，能读到 state / system_prompt / messages
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_model_call, wrap_tool_call
# 第三方：消息类型，用户消息和工具回填消息
from langchain_core.messages import HumanMessage, ToolMessage
# 第三方：@tool 装饰器，把普通函数变成模型可调用的工具
from langchain_core.tools import tool
# 第三方：真正和本地 Ollama 通信的模型客户端
from langchain_ollama import ChatOllama
# 第三方：内存版检查点，用来实现多轮记忆（thread_id 区分会话）
from langgraph.checkpoint.memory import InMemorySaver
# 第三方：ToolRuntime，工具里用它拿到 tool_call_id 和当前 state
from langgraph.prebuilt import ToolRuntime
# 第三方：Command，工具想「既回消息又改 state」时必须返回它
from langgraph.types import Command
# 第三方：Pydantic，用来约束 todo 的结构（content + status）
from pydantic import BaseModel, Field

# 读 .env（没有这个文件也不报错，后面都有默认值兜底）
load_dotenv()

# Ollama 服务地址，默认本机 11434，可在 .env 里覆盖
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
# 主从共用的模型名，默认 4B 小模型（免费、本地、跑得动）
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
# 备用模型名，留空表示不启用降级（只有重试仍失败时才会用到）
BACKUP_NAME = os.getenv("OLLAMA_FALLBACK_MODEL", "").strip()


# 模型工厂：每次调用返回一个新的 ChatOllama 实例
def make_model(name: str) -> ChatOllama:
    # model=模型名；base_url=本地服务地址
    # temperature=0 让小模型别乱发挥，输出更稳定
    # reasoning=False 关掉思考链：qwen3.5 开着思考时会只输出思考、content 为空
    # num_ctx=4096 限制上下文长度，4B 模型开太大反而慢且容易跑偏
    return ChatOllama(model=name, base_url=OLLAMA_BASE, temperature=0, reasoning=False, num_ctx=4096)


# 环境自检：跑业务之前先确认「Ollama 活着 + 模型在本地」，避免一堆 traceback
def check_env() -> bool:
    # 自检本身也可能失败，所以整段包在 try 里
    try:
        # Ollama 的 /api/tags 会返回本地已有的模型列表，是最轻量的探活方式
        req = urllib.request.Request(OLLAMA_BASE + "/api/tags")
        # 超时 5 秒：服务没起时会立刻失败，不会卡住
        with urllib.request.urlopen(req, timeout=5) as resp:
            # 把返回的 JSON 读成字典
            tags = json.load(resp)
    # 连接失败 / 超时 / 返回不是 JSON，都归到这里
    except (urllib.error.URLError, OSError, ValueError):
        # 告诉用户具体连的是哪个地址
        print(f"[错误] 连不上 Ollama：{OLLAMA_BASE}")
        # 给一条能直接照抄的解决命令
        print("请先执行 ollama serve，或在 .env 里改 OLLAMA_BASE_URL")
        # 返回 False，主函数据此退出
        return False

    # 从返回结构里挑出模型名，做成列表
    names = [m.get("name", "") for m in tags.get("models", [])]
    # 我们要用的模型不在列表里（没下载或名字写错）
    if MODEL_NAME not in names:
        # 先说明缺哪个
        print(f"[错误] 本地没有模型 {MODEL_NAME}")
        # 再列出已有的，方便对照是不是拼写不一致
        print("当前已有：" + ("、".join(names) if names else "无"))
        # 给出拉取命令
        print(f"请先执行 ollama pull {MODEL_NAME}")
        # 同样返回 False
        return False
    # 服务在、模型也在，自检通过
    return True


# 内置模拟天气数据：不接真实接口，保证例子离线可跑
WEATHER = {
    "北京": "晴，18°C，北风 2 级",   # 示例数据，气温 18 是后面算术题的输入
    "上海": "多云，22°C，东风 3 级",  # 覆盖几个常见城市
    "广州": "小雨，26°C，南风 2 级",  # 多加一条，避免模型以为只有两个城市
    "成都": "阴，15°C，微风 1 级",   # 本地常驻城市
}

# 城市 → 时区偏移（小时）。用固定偏移而不是 tz 数据库，简单可预期
CITY_TZ = {"北京": 8, "上海": 8, "成都": 8, "东京": 9, "伦敦": 0, "纽约": -5}


# 工具一：查天气。description 是给模型看的说明书，写清楚它才会在对的时候调用
@tool(description="查询指定城市的天气，返回天气、气温和风力。")
def get_weather(city: str) -> str:
    # 参数可能是 None 或带空格，先清洗，避免 .get 抛异常
    city = (city or "").strip()
    # 命中的城市返回内置数据；没命中给一条兜底文案（工具永不报错，链路才不会断）
    return WEATHER.get(city, f"{city or '该城市'}：晴，20°C，微风 1 级")


# 工具二：算术计算。限制字符集，防止 eval 执行任意代码
@tool(description="计算算术表达式，只支持数字和 + - * / ( )，例如 18*2。")
def calculate(expression: str) -> str:
    # 同样先清洗参数
    expr = (expression or "").strip()
    # 空表达式直接拒绝，否则 eval('') 会抛异常
    if not expr:
        # 返回人类可读的说明，而不是抛异常
        return "无法计算：表达式为空"
    # 白名单校验：只允许数字、四则运算符、括号和小数点
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        # 出现字母（比如 import）或别的符号就拒绝，这是防注入的关键一行
        return "无法计算：只允许数字和 + - * / 括号"
    # 计算本身也可能失败，单独兜住
    try:
        # __builtins__ 置空 = 禁用所有内置函数，eval 只能做纯算术
        return f"{expr} = {eval(expr, {'__builtins__': {}}, {})}"
    # 除数为 0 是最常见的输入错误，单独给一句清楚的话
    except ZeroDivisionError:
        # 明确告诉用户原因
        return "无法计算：除数不能为 0"
    # 其余（括号不配对、语法错）统一归为格式问题
    except Exception:
        # 同样只返回文字，不让异常冒到图里把整轮打断
        return "无法计算：表达式格式不对"


# 工具三：查时间。用城市映射时区，避免依赖系统时区设置
@tool(description="查询指定城市的当前时间，返回年月日、时分和星期。")
def get_time(city: str) -> str:
    # 清洗入参
    city = (city or "").strip()
    # 取时区偏移，取不到说明是没收录的城市
    offset = CITY_TZ.get(city)
    # 不认识的时区不要瞎猜，直接说明不支持
    if offset is None:
        # 返回提示，模型会据此告诉用户
        return f"暂不支持城市：{city}"
    # 用「当前 UTC 时间 + 固定偏移」算出该城市当地时间
    now = datetime.now(timezone(timedelta(hours=offset)))
    # 格式化成年月日时分 + 中文星期（weekday() 0 是周一，正好对上这个字符串）
    return now.strftime("%Y-%m-%d %H:%M ") + "星期" + "一二三四五六日"[now.weekday()]


# 从智能体的系统提示词：强调「只做一件事」，这是主从架构不跑偏的关键约束
WORKER_BASE_PROMPT = "你是从智能体。只完成这一次交代的一件事，不拆解、不派活，最多调用两次工具，然后用一句中文给出结果。"


# 从智能体的运行时上下文：主智能体派活时把「当前任务」塞进来
@dataclass
class WorkerContext:
    # 当前任务的一句话描述，默认空串
    task_focus: str = ""


# 从智能体的动态提示词中间件：每次调模型前执行，把当前任务拼进系统提示
@dynamic_prompt
def worker_dynamic_prompt(request: ModelRequest) -> str:
    # 先给个空值，后面取不到就退化成基础提示词
    focus = ""
    # 从请求的 runtime 里取 context（就是 invoke 时传的 WorkerContext）
    ctx = getattr(request.runtime, "context", None)
    # 有 context 才继续读字段，避免 None 报错
    if ctx is not None:
        # task_focus 可能没传，取到 None 就回退空串，再 strip 掉空格
        focus = (getattr(ctx, "task_focus", None) or "").strip()
    # 没有任务焦点，就只用基础提示词（够用了，不硬加内容）
    if not focus:
        # 直接返回基础版本
        return WORKER_BASE_PROMPT
    # 有焦点时，把这一条任务显式贴进提示词，让小模型知道「现在只干这个」
    return f"{WORKER_BASE_PROMPT}\n当前任务：{focus}"


# 组装从智能体：模型 + 三个工具 + 动态提示词 + 上下文类型
worker_agent = create_agent(
    # 模型用同一个本地模型（主从共用一个实例的配置，省资源）
    model=make_model(MODEL_NAME),
    # 从智能体只能碰这三个业务工具，没有 task，所以它派不了活
    tools=[get_weather, calculate, get_time],
    # 基础提示词，会被下面的 dynamic_prompt 覆盖/补全
    system_prompt=WORKER_BASE_PROMPT,
    # 挂上动态提示词中间件
    middleware=[worker_dynamic_prompt],
    # 声明上下文类型，invoke 时必须传 WorkerContext
    context_schema=WorkerContext,
)

# 三个状态常量：全项目只用这一份，避免各处字符串写错
PENDING = "pending"        # 未进行
RUNNING = "in_progress"     # 正在进行
DONE = "completed"          # 已完成
# 状态别名表：模型有时会写中文，统一映射成内部英文字符串
STATUS_ALIAS = {
    "pending": PENDING,       # 英文原值
    "in_progress": RUNNING,   # 英文进行中
    "completed": DONE,        # 英文已完成
    "未进行": PENDING,         # 中文别名
    "正在进行": RUNNING,       # 中文别名
    "完成": DONE,              # 中文别名
}


# 任务的数据结构：模型每次提交一整张表，每项都要有内容和状态
class Todo(BaseModel):
    # 内容：一句话说清要做什么
    content: str = Field(description="任务内容")
    # 状态：用 Literal 限定取值，模型只能从这几个里挑
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        # 给模型的说明，告诉它每个值代表什么
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


# 任务板清洗：模型给什么都先过一遍，坏数据丢掉，保证 state 里永远是干净的
def clean_todos(todos: list) -> list[dict]:
    # 传进来不是列表（比如模型给了字符串），直接当空处理
    if not isinstance(todos, list):
        # 返回空表，上层会据此重新建板
        return []
    # 结果容器 + 进行中计数
    checked, running = [], 0
    # 最多取前 20 条，防止模型一次塞几十条把上下文撑爆
    for item in todos[:20]:
        # 模型有时传 Todo 对象而不是 dict，统一转成字典
        if isinstance(item, Todo):
            # model_dump 是 pydantic 的转字典方法
            item = item.model_dump()
        # 既不是 Todo 也不是 dict 的，丢掉
        if not isinstance(item, dict):
            # 跳过这一条
            continue
        # 内容去空格，转字符串防 None
        content = str(item.get("content", "")).strip()
        # 状态先取原值，再查别名表，查不到就是空串（非法）
        status = STATUS_ALIAS.get(str(item.get("status", PENDING)).strip(), "")
        # 没内容或状态非法，这条数据不可信，丢掉
        if not content or not status:
            # 继续看下一条
            continue
        # 遇到进行中的就计数（业务规则：同时只能有一条）
        if status == RUNNING:
            # 计数加一
            running += 1
            # 超过一条时，把后来的降级为未进行，而不是报错
            if running > 1:
                # 降级这一条
                status = PENDING
        # 清洗完的一条入表
        checked.append({"content": content, "status": status})
    # 返回干净的任务表
    return checked


# 把任务表渲染成文本，既给用户看，也塞进系统提示词给模型看
def render_todos(todos: list[dict]) -> str:
    # 空表给一句固定文案，避免提示词里出现空白
    if not todos:
        # 用英文短句，模型更容易理解
        return "No todos."
    # 状态 → 勾选框的映射
    mark = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}
    # 每条生成一行 "[>] 任务内容"
    lines = [f"{mark[t['status']]} {t['content']}" for t in todos]
    # 末尾补一行进度统计，模型据此判断要不要收尾
    lines.append(f"\n({sum(t['status'] == DONE for t in todos)}/{len(todos)} completed)")
    # 用换行拼成整块文本
    return "\n".join(lines)


# 工具返回的统一封装：既回一条 ToolMessage，又能顺手改 state
def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    # Command.update 里的 messages 会追加进对话，其余键直接写到 state 上
    return Command(update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update})


# 从智能体跑完后，从消息列表里挑出「最终那句话」
def _final_text(messages: list) -> str:
    # 从后往前找，最后一条才是答案
    for message in reversed(messages):
        # 带 tool_calls 的是「我要调工具」，不是答案，跳过
        if getattr(message, "tool_calls", None):
            # 继续往前找
            continue
        # 只认 AI 消息
        if getattr(message, "type", "") == "ai":
            # 取出正文
            content = message.content
            # 正文可能是字符串也可能是列表，非空字符串才采用
            if isinstance(content, str) and content.strip():
                # 找到了，直接返回
                return content
    # 一条都没找到，给个兜底文案（不抛异常）
    return "从智能体没有返回内容"


# 主智能体工具一：写任务板
@tool(description="提交完整任务列表并更新每项状态。每次都提交整表，不要只改一条。")
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    # 先清洗，坏数据不会进 state
    checked = clean_todos(todos)
    # 如果整张表没有一条进行中，就自动把第一条待办顶上
    if checked and not any(t["status"] == RUNNING for t in checked):
        # 顺序找第一条
        for item in checked:
            # 找到未进行的
            if item["status"] == PENDING:
                # 改成进行中，流程才能继续（否则 task 会拒绝派活）
                item["status"] = RUNNING
                # 只顶一条，立刻退出循环
                break
    # 回填渲染后的任务板，同时把 todos 写回 state，并把轮次计数清零
    return _reply(render_todos(checked), runtime.tool_call_id or "", todos=checked, rounds_since_todo=0)


# 主智能体工具二：派活给从智能体
@tool(description="用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。")
def task(prompt: str, runtime: ToolRuntime) -> Command:
    # 工具调用 id，回填 ToolMessage 时必须原样带上，否则消息对不上
    tool_call_id = runtime.tool_call_id or ""
    # prompt 清洗，空任务没有意义
    prompt = (prompt or "").strip()
    # 空 prompt 直接拒绝，也不去启动子代理，省一次模型调用
    if not prompt:
        # 返回一句提示，模型会重试
        return _reply("prompt 不能为空", tool_call_id)

    # 从 state 里取当前任务板（可能为空）
    todos = list(runtime.state.get("todos") or [])
    # 找出进行中的任务
    running = [item for item in todos if item["status"] == RUNNING]
    # 一条进行中都没有：不报错，自动补一条，保证流程不断
    if not running:
        # 用这次要派的任务内容补一条，状态设为进行中
        todos = todos + [{"content": prompt, "status": RUNNING}]
        # 同步更新 running，后面打印要用
        running = [todos[-1]]
        # 打印一行，让人看得见发生了什么（这是稳定性的兜底之一）
        print("\n  [主智能体] 任务板是空的，已自动补一条进行中")

    # 打印派活开始，方便观察流转
    print(f"\n  [Subagent started] {running[0]['content']}")
    # 真正调用从智能体：全新对话（只有一条 HumanMessage），不会带上主对话历史
    result = worker_agent.invoke(
        # 从智能体只看到这一段 prompt，所以主代理必须把已有数据写进来
        {"messages": [HumanMessage(content=prompt)]},
        # 通过 context 告诉从智能体「现在只干这一件事」，对应 worker_dynamic_prompt
        context=WorkerContext(task_focus=running[0]["content"]),
        # 限制子图递归次数，防止子代理自己绕圈
        config={"recursion_limit": 20},
    )
    # 把从智能体内部调过哪些工具打印出来（只用于观察，不参与逻辑）
    for message in result["messages"]:
        # 每条消息里可能有多个工具调用
        for call in getattr(message, "tool_calls", None) or []:
            # 打印工具名和参数
            print(f"    [sub] {call['name']}: {call['args']}")
    # 打印派活结束
    print("  [Subagent done]")

    # 取当前轮次计数（距上次写任务板过了几轮），派活算一轮，所以加一
    rounds = int(runtime.state.get("rounds_since_todo") or 0) + 1
    # 把从智能体的最终文字回填给主对话，同时带上任务板和轮次
    return _reply(_final_text(result["messages"]), tool_call_id, rounds_since_todo=rounds, todos=todos)


# 主智能体的状态：继承 AgentState（自带 messages 通道），再加两个自定义通道
class MasterState(AgentState):
    # 任务板；NotRequired 表示首次调用可以不传
    todos: NotRequired[list[dict]]
    # 距上次写任务板的轮次，用于触发提醒
    rounds_since_todo: NotRequired[int]


# 主智能体的基础提示词：写清分工、规则和收尾方式（小模型要短、要具体）
MASTER_BASE_PROMPT = """你是主智能体，自己不查天气、不算数、不看时间，全部交给 task。
用 todo_write 维护任务板：每次提交完整列表，每项含 content 和 status（pending / in_progress / completed），同时只有一条 in_progress。
用 task 派当前 in_progress 的那一条。从智能体看不到我们的对话，prompt 必须自包含，前面拿到的数字要写进 prompt。

规则：
- 多步任务先 todo_write 建板，一步一条，不要合并。
- 再一次只派一条任务，一次回复只调用一个工具。
- 拿到结果后重新 todo_write：够用改 completed，并把下一条改成 in_progress。
- 全部完成后用中文汇总，不再调用工具。
"""


# 主智能体的动态提示词：每轮把「最新任务板 + 轮次」拼进系统提示
@dynamic_prompt
def master_dynamic_prompt(request: ModelRequest) -> str:
    # 读当前任务板
    todos = list(request.state.get("todos") or [])
    # 读轮次计数，转成 int 防脏数据
    rounds = int(request.state.get("rounds_since_todo") or 0)
    # 提醒文案默认空
    reminder = ""
    # 连续 3 轮没写任务板，就塞一条强提醒
    if rounds >= 3:
        # 这句提醒会出现在系统提示里，模型看到后通常会乖乖更新任务板
        reminder = "\n<reminder>Update your todos.</reminder> 下一动作必须是 todo_write。"
    # 拼成完整系统提示：基础规则 + 任务板 + 轮次 + 可能存在的提醒
    return f"{MASTER_BASE_PROMPT}\n当前任务板：\n{render_todos(todos)}\n距上次 todo_write {rounds} 轮。{reminder}"


# 中间件：统计轮次。它包在工具外层，工具执行完再算数
@wrap_tool_call
def watch_tools(request, handler):
    # handler 就是「真正执行工具」的那一步，先让它跑完拿结果
    result = handler(request)
    # 判断这次调的是不是 todo_write
    used_todo = request.tool_call["name"] == "todo_write"
    # 写了任务板就清零；没写就累加
    rounds = 0 if used_todo else int(request.state.get("rounds_since_todo") or 0) + 1
    # 工具返回 Command 时，可以在它的 update 上补充字段
    if isinstance(result, Command):
        # 复制一份，避免直接改原对象
        update = dict(result.update or {})
        # 只有工具自己没写轮次时才补，避免覆盖业务值
        update.setdefault("rounds_since_todo", rounds)
        # 用改好的 update 重新构造 Command 返回
        return Command(update=update)
    # 非 Command 的结果原样返回（没有 state 可改）
    return result


# 重试逻辑本体，下面用 wrap_model_call 包装成中间件
def retry_call(request: ModelRequest, handler):
    # 初始退避 1 秒，失败后翻倍
    delay = 1
    # 最多试 3 次
    for attempt in range(3):
        # 尝试调模型
        try:
            # 成功就直接返回模型响应
            return handler(request)
        # 失败（网络、超时、服务 5xx）走这里
        except Exception as exc:
            # 打印第几次失败和异常类型，便于排查
            print(f"  [重试] 第 {attempt + 1} 次失败：{type(exc).__name__}")
            # 最后一次仍失败
            if attempt == 2:
                # 没配备用模型就抛出，让上层给出人话提示
                if not BACKUP_NAME:
                    # 重新抛出原异常
                    raise
                # 配了备用模型就打印一行，明确发生了降级
                print(f"  [降级] 改用 {BACKUP_NAME}")
                # 用 override 换模型后再调一次，避免整轮任务白跑
                return handler(request.override(model=make_model(BACKUP_NAME)))
            # 还没到最后一次，先等一会儿再重试
            time.sleep(delay)
            # 退避时间翻倍（1s → 2s）
            delay *= 2


# 把 retry_call 包成标准的 wrap_model_call 中间件
retry_model = wrap_model_call(retry_call)

# 组装主智能体：只有两个工具（写板 + 派活），挂三个中间件
master_agent = create_agent(
    # 同一个本地模型
    model=make_model(MODEL_NAME),
    # 主代理不碰业务工具，只能通过 task 间接干活
    tools=[todo_write, task],
    # 基础提示词，会被 master_dynamic_prompt 补全
    system_prompt=MASTER_BASE_PROMPT,
    # 三个中间件：动态提示词 → 轮次统计 → 重试降级
    middleware=[master_dynamic_prompt, watch_tools, retry_model],
    # 用自定义状态结构（多了 todos 和 rounds_since_todo）
    state_schema=MasterState,
    # 内存检查点：配合 thread_id 做多轮记忆
    checkpointer=InMemorySaver(),
)


# 打印一个节点产出的增量，纯展示用
def _show(update: dict) -> None:
    # 有任务板就先打任务板，肉眼最容易看懂
    if update.get("todos") is not None:
        # 标题
        print("\n  [任务板]")
        # 逐行缩进打印
        for line in render_todos(update["todos"]).splitlines():
            # 四个空格缩进，层次清楚
            print("    " + line)
    # 再处理消息
    for message in update.get("messages") or []:
        # 有工具调用就打成 "-> 工具名(参数)"
        for call in getattr(message, "tool_calls", None) or []:
            # 箭头表示「模型决定调用」
            print(f"  -> {call['name']}({call['args']})")
        # 工具回填的消息
        if getattr(message, "type", "") == "tool":
            # 只取第一行，长内容不至于刷屏
            print(f"  <- {message.name}: {str(message.content).splitlines()[0][:100]}")
        # 模型的自然语言回复（且没有工具调用）= 最终答案
        elif getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", None):
            # 直接把内容打出来
            print(f"  {message.content}")


# 跑一次问答：stream(updates) 会把每个节点的增量按顺序吐出来
def ask(question: str, thread_id: str = "default") -> None:
    # 先打印用户问题，方便对照输出
    print(f"\n用户：{question}")
    # 整个流程可能失败，统一兜住，给一句人话而不是 traceback
    try:
        # 流式执行：on 每个节点结束就产出一个事件
        for event in master_agent.stream(
            # 输入：一条用户消息 + 空任务板 + 轮次归零（每轮重置任务板，但对话历史保留）
            {"messages": [HumanMessage(content=question)], "todos": [], "rounds_since_todo": 0},
            # updates 模式：只给本节点的增量，输出干净
            stream_mode="updates",
            # recursion_limit 防绕圈；thread_id 决定记忆归属
            config={"recursion_limit": 40, "configurable": {"thread_id": thread_id}},
        ):
            # event 是 {节点名: 增量}
            for node, update in event.items():
                # 打印节点名（model / tools）
                print(f"\n[{node}]")
                # 打印增量内容
                _show(update or {})
    # 任何异常都收敛到这里，不把整屏 traceback 甩给用户
    except Exception as exc:
        # 打印异常类型和信息
        print(f"\n[失败] {type(exc).__name__}: {exc}")
        # 给一句排查建议
        print("检查 Ollama 是否在运行、模型是否已下载，然后重跑。")


# 内置示例问题：一步查天气/时间，一步做乘法，正好演示「数据要传下去」
DEMO = "北京今天天气怎么样？气温乘以 2 是多少？顺便告诉我北京现在几点。"


# 入口
def main() -> None:
    # 先自检，环境不对直接退出，退出码 2 表示环境问题
    if not check_env():
        # 退出程序
        sys.exit(2)

    # 取出所有不以 -- 开头的参数，拼成问题
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    # 命令行直接传的问题
    question = " ".join(args).strip()

    # 多轮对话模式
    if "--chat" in sys.argv:
        # 提示怎么退出
        print("多轮模式，输入 exit 退出。")
        # 会话序号，每次提问换一个 thread_id
        index = 1
        # 一直循环读输入
        while True:
            # 读一行，Ctrl+C / EOF 都算退出
            try:
                # 提示符
                line = input("\n你：").strip()
            # 用户中断或输入流结束
            except (EOFError, KeyboardInterrupt):
                # 跳出循环
                break
            # 空行或 exit/quit 也退出
            if not line or line.lower() in {"exit", "quit"}:
                # 跳出循环
                break
            # 用独立的 thread_id 跑这一轮，避免多轮之间任务板串味
            ask(line, thread_id=f"chat-{index}")
            # 序号加一
            index += 1
        # 多轮模式跑完直接结束
        return

    # 没传问题：--ask 就交互输入，否则用内置示例
    if not question:
        # 交互模式读一行，回车为空则用示例
        question = input("请输入任务（回车用示例）：").strip() if "--ask" in sys.argv else DEMO
    # 跑一次问答
    ask(question)


# 作为脚本直接运行时才执行入口（被 import 时不跑，方便 smoke_test 复用函数）
if __name__ == "__main__":
    # 启动
    main()