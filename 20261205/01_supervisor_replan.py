# -*- coding: utf-8 -*-

import json  # 导入 json：解析模型返回的任务计划
import operator  # 导入 operator：给 facts 通道提供 add 归约器
import re  # 导入 re：从模型输出里抠 JSON 数组
import sys  # 导入 sys：读命令行参数
from typing import Annotated, Any, Literal, TypedDict  # 导入类型工具：Annotated 挂归约器、TypedDict 定义 state

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: F401
from langchain_core.tools import tool  # 导入 tool 装饰器：把普通函数变成子 agent 能调的工具
from langgraph.checkpoint.memory import InMemorySaver  # 导入内存 checkpointer：按 thread_id 存 state，支撑断点续跑
from langgraph.graph import END, START, MessagesState, StateGraph  # 导入建图组件：START/END 端点、消息态、StateGraph
from langgraph.prebuilt import ToolNode  # 导入 ToolNode：自动执行模型发起的 tool_calls
from langgraph.types import Command, Overwrite, interrupt  # 导入断点与覆写工具：Command 续跑、Overwrite 顶旧事实、interrupt 挂起

try:  # 尝试加载 .env，没装 python-dotenv 也不影响运行
    from dotenv import load_dotenv  # 导入 load_dotenv：从 .env 读模型配置

    load_dotenv()  # 把 .env 里的 OLLAMA_* 读进环境变量
except ImportError:  # 没装 dotenv 就静默跳过
    pass  # 什么都不做，继续往下执行

import os  # 导入 os：读环境变量、拼文件路径

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")  # 模型名：默认 qwen3.5:4b，可用 .env 覆盖
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")  # Ollama 地址：默认本机 11434 端口

# 大模型按需初始化：没装 / 连不上就整体走离线兜底，保证 demo 一定能跑
_LLM = None  # 模型实例的缓存位，第一次用到才创建
_LLM_OK = None  # 探活结果：None 未测 / True 可用 / False 不可用


def get_llm():  # 按需获取模型实例，拿不到就返回 None
    global _LLM, _LLM_OK  # 声明要修改的是模块级变量
    if _LLM_OK is False:  # 上次已确认连不上，直接返回，不再浪费超时
        return None  # 返回 None，让调用方走离线兜底
    if _LLM is None:  # 还没有创建过实例
        try:  # 尝试导入并创建模型
            from langchain_ollama import ChatOllama  # 延迟导入：没装 langchain-ollama 也不影响其它功能

            _LLM = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0.1)  # 建实例：temperature 调低，让规划输出稳一点
        except Exception:  # 导入或创建失败
            _LLM_OK = False  # 标记模型不可用
            return None  # 返回 None 交给兜底逻辑
    if _LLM_OK is None:  # 第一次真正探活，避免每轮都白等超时
        try:  # 发一次最小请求试连接
            _LLM.invoke("ping")  # ping 一下，只为确认服务活着
            _LLM_OK = True  # 标记可用
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")  # 打印连上的模型与地址
        except Exception as error:  # 连接抛异常
            _LLM_OK = False  # 标记不可用
            print(f"[模型] 不可用（{type(error).__name__}），改用离线兜底逻辑，机制照样完整")  # 提示已切换离线兜底
            return None  # 返回 None
    return _LLM  # 探活通过，返回模型实例


# ============================================================================
# 1. 从属 Agent 的工具（主 agent 只负责规划，干活全靠这些工具）
# ============================================================================

DOCS = {  # 假数据源一：本地"网页检索"库里放了几段材料
    "nba": (  # NBA 材料，对应第一个 demo
        "2025年NBA总冠军是俄克拉荷马城雷霆队（Oklahoma City Thunder）。"  # 第一句：冠军球队
        "总决赛4-3击败印第安纳步行者，抢七103-91拿下队史首冠。"  # 总决赛比分与结果
        "主力球员：谢伊·吉尔杰斯-亚历山大（场均30.3分，总决赛MVP）、杰伦·威廉姆斯、"  # 主力球员列表，换行拼接
        "切特·霍姆格伦、卢·多尔特。"  # 最后一名主力球员
    ),  # 闭合 NBA 材料
    "天气": "成都明天多云转小雨，16~22℃，降水概率70%，东北风2级。",  # 天气材料，给"新增任务"演示用
    "通勤": "成都明天早高峰天府大道、二环高架易积水，地铁1号线运力充足，建议地铁出行。",  # 通勤材料，同上
}  # 闭合 DOCS 字典
# 第二个数据源：故意的"换源"通道，用来演示第一步查不到时 replan 插入重试任务
WIKI = {  # 假数据源二：维基口径，只放了一条
    "诺贝尔": "2024年诺贝尔物理学奖授予John Hopfield与Geoffrey Hinton，表彰其在人工神经网络与机器学习方面的奠基性发现。",  # 诺贝尔奖材料
}  # 闭合 WIKI 字典


@tool  # 声明成子 agent 可调用的工具
def search_web(query: str) -> str:  # 联网检索工具：按关键词命中材料
    """联网检索资料。query 传要查的内容，返回命中的原文片段；查不到返回空字符串。"""  # 工具说明：模型靠这段描述决定要不要调它
    hits = [text for key, text in DOCS.items() if key.lower() in query.lower()]  # 遍历材料库，命中关键词的就收下
    return "\n".join(hits)  # 多条命中用换行拼成一段返回


@tool  # 声明备用检索工具
def search_wiki(query: str) -> str:  # 换源检索：search_web 查不到时再试它
    """备用检索源（维基口径）。当 search_web 查不到时换这个源再试一次。"""  # 工具说明：明确它是备用源
    hits = [text for key, text in WIKI.items() if key in query]  # 遍历备用源
    return "\n".join(hits)  # 同样用换行拼接返回


@tool  # 声明计算工具
def calculator(expression: str) -> str:  # 四则运算工具
    """做四则运算。expression 传算式，例如 3*4+1。"""  # 工具说明：告诉模型参数是一个算式
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):  # 白名单校验：只允许数字、空格和四则运算符
        return "只支持四则运算"  # 不合法就回绝，不执行 eval
    try:  # 进入计算
        return str(eval(expression, {"__builtins__": {}}, {}))  # 受限 eval：清空内置函数，防注入
    except Exception as error:  # 算不出来
        return f"算不了：{error}"  # 把异常信息如实返回


TOOLS = [search_web, search_wiki, calculator]  # 三个工具收成一个列表，供绑定和 ToolNode 使用
TOOL_MAP = {item.name: item for item in TOOLS}  # 名字到函数的映射，离线兜底时按名字取工具


# ============================================================================
# 2. 从属 Agent：每个任务都跑一张"agent + 工具"的子图
# ============================================================================

class WorkerState(MessagesState, total=False):  # 子图状态：消息 + 当前任务
    task: dict  # 当前要执行的那个任务（主 agent 派下来的活）


def build_worker(name: str = "worker"):  # 建子图：agent 想、ToolNode 执行，循环到不用工具为止
    """子图：agent 节点负责想/调工具，ToolNode 负责执行，循环到不用工具为止。"""  # 子图说明：一次只干一个任务

    def agent_node(state: WorkerState):  # 子图里的 agent 节点：决定调哪个工具
        task = state.get("task") or {}  # 取出被派的任务
        llm = get_llm()  # 拿模型，拿不到就走离线执行
        if llm is not None:  # 模型可用时走真实推理
            system = SystemMessage(  # 系统提示：只干这一件事、必须调工具、不许编造
                "你是执行专员，只完成派给你的这一件事。必须调用工具拿数据，"  # 提示词第一段
                "不要编造。查不到就如实说查不到。用一两句话给出结论。"  # 提示词第二段
            )  # 结束系统消息
            human = HumanMessage(f"任务：{task.get('title', '')}\n要求：{task.get('detail', '')}")  # 把任务标题与要求拼成人类消息
            return {"messages": [llm.bind_tools(TOOLS).invoke([system, human])]}  # 绑定工具后调用模型，消息原样进子图

        # 离线兜底：直接按任务指定的工具跑一次，把工具输出当结论
        tool_name = task.get("tool") or "search_web"  # 取任务建议的工具，默认联网检索
        fn = TOOL_MAP.get(tool_name, search_web)  # 按名字找函数，找不到就用 search_web
        arg_name = next(iter(fn.args), "query")  # 取工具的第一个参数名，默认 query
        try:  # 进入执行
            output = fn.invoke({arg_name: task.get("title", "")})  # 直接调工具，把任务标题当查询词
        except Exception as error:  # 工具本身报错
            output = f"工具执行失败：{error}"  # 把错误当结果，流程不中断
        return {"messages": [AIMessage(content=str(output).strip())]}  # 把工具输出包成 AI 消息返回

    def route(state: WorkerState):  # 子图的条件边函数：控制循环何时收口
        """子 agent 内部的循环控制：最多调 2 次工具就必须收口，防止小模型反复调工具空转。"""  # 子图循环说明：最多调 2 次工具，防小模型空转
        messages = state["messages"]  # 取出消息列表
        tool_rounds = sum(1 for m in messages if getattr(m, "type", "") == "tool")  # 数一下已经出现了几条工具回执
        last = messages[-1] if messages else None  # 取最后一条消息
        if getattr(last, "tool_calls", None) and tool_rounds < 2:  # 还有工具调用、且没超过 2 轮，继续调工具
            return "tools"  # 返回 tools 分支
        if getattr(last, "type", "") == "tool":  # 最后一条是工具回执，回到 agent 收口
            return "agent"  # 返回 agent 分支
        return END  # 否则结束子图

    graph = StateGraph(WorkerState)  # 创建子图构造器
    graph.add_node("agent", agent_node)  # 注册 agent 节点
    graph.add_node("tools", ToolNode(TOOLS))  # 注册工具节点，ToolNode 自动执行 tool_calls
    graph.add_edge(START, "agent")  # 从 START 进 agent
    graph.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", END: END})  # 条件边：按 route 结果去 tools / agent / 结束
    graph.add_edge("tools", "agent")  # 工具执行完必回 agent，形成循环
    return graph.compile(name=name)  # 编译子图并命名


worker_graph = build_worker()  # 模块级编译一次，主图里复用同一张子图


# ============================================================================
# 3. 主图状态
# ============================================================================

class Task(TypedDict, total=False):  # 单个任务的结构定义
    id: str           # T1、T2……
    title: str        # 一句话说清干什么
    detail: str       # 给子 agent 的补充说明
    tool: str         # 建议用哪个工具
    status: str       # pending / running / done / skipped
    result: str       # 中间结果
    note: str         # 备注：为什么被跳过 / 为什么被插入
    expect: list      # 验收关键词：这些词都出现在已有结果里，就说明这活不用再干了
    attempts: int     # 这个任务试过几次


class PlanState(TypedDict, total=False):  # 主图状态定义
    goal: str  # 用户目标
    # 关键：tasks 不挂归约器 → 节点返回 {"tasks": [...]} 就是整表替换，天然支持"重写"
    tasks: list[Task]  # 任务列表，整表重写
    # facts 挂了 operator.add → 只能追加；要去掉旧结论必须用 Overwrite
    facts: Annotated[list[str], operator.add]  # 已确认的事实，追加型
    log: Annotated[list[str], operator.add]  # 执行日志，追加型
    plan_round: int          # 计划改到第几版
    steps: int               # 一共派了几次活（防抖动的硬上限）
    last_done_id: str        # 刚执行完的那个任务 id（写事实用）
    need_approval: bool      # 是否每次都人工确认（人工断点）
    final: str  # 最终答案


MAX_ROUND = 8  # 最多派活 8 次，防止 replan 抖成死循环


def _new_task(task_id: str, title: str, detail: str = "", tool: str = "search_web",  # 构造一个新任务，统一默认值，避免字段漏填
              note: str = "", expect: list | None = None) -> Task:  # 续行：note 与 expect 也是可选的
    return {"id": task_id, "title": title, "detail": detail, "tool": tool,  # 返回完整任务字典：状态默认 pending、次数 0
            "status": "pending", "result": "", "note": note,  # 续行：detail / tool / status / result / note
            "expect": list(expect or []), "attempts": 0}  # 续行：expect 拷贝一份，避免外部列表被改


def _first_pending(tasks: list[Task]) -> Task | None:  # 找第一个 pending 任务，串行执行的入口
    return next((t for t in tasks if t.get("status") == "pending"), None)  # 返回第一个 pending，没有就返回 None


# ============================================================================
# 4. 规划节点：主 agent 只拆任务，不干活
# ============================================================================

PLAN_PROMPT = """你是任务规划器。把用户的目标拆成有先后依赖的任务清单。

规则：
1. 只拆真正需要的步骤，3~5 步，不要硬凑。
2. 每步一个动作，写成一句话。
3. tool 只能是 search_web（联网查资料）/ search_wiki（备用资料源）/ calculator（算数）。
4. 只输出 JSON 数组，不要解释，不要 Markdown 代码块。格式：
[{"id":"T1","title":"...","detail":"...","tool":"search_web","expect":["该任务结果里应出现的1~2个关键词"]}]

用户目标：{goal}"""


def _fallback_plan(goal: str) -> list[Task]:  # 离线兜底的规划：按关键词套模板
    """离线兜底：按关键词套模板。保证没有大模型时也能演示完整的重写流程。"""  # 说明：保证没有模型时也能演示完整重写流程
    if "NBA" in goal.upper() or "总冠军" in goal:  # 命中 NBA 类目标
        return [  # 三步计划：冠军 → 主力 → 比分
            _new_task("T1", "查2025年NBA总冠军是哪支球队", expect=["总冠军"]),  # 第一步：查冠军，验收词"总冠军"
            _new_task("T2", "查这支球队的主力球员名单", expect=["主力球员"]),  # 第二步：查主力球员
            _new_task("T3", "查总决赛的比分", expect=["总决赛"]),  # 第三步：查比分
        ]  # 结束返回
    if "诺贝尔" in goal or "诺奖" in goal:  # 命中诺贝尔类目标
        return [  # 只给一步
            _new_task("T1", "查2024年诺贝尔物理学奖的获奖成果", tool="search_web", expect=["诺贝尔"]),  # 一步：查获奖成果，走联网检索
        ]  # 结束返回
    if "天气" in goal:  # 命中天气类目标
        return [  # 两步计划
            _new_task("T1", "查成都明天的天气", expect=["降水概率"]),  # 第一步：查天气，验收词"降水概率"
            _new_task("T2", "根据天气给出出行建议", expect=["建议"]),  # 第二步：给出行建议
        ]  # 结束返回
    return [_new_task("T1", f"查询：{goal}")]  # 其它目标：兜底一步


def _parse_plan(text: str) -> list[Task]:  # 解析模型返回的 JSON 计划
    match = re.search(r"\[.*\]", text, re.S)  # 只抓第一个 JSON 数组
    if not match:  # 没抓到
        return []  # 直接返回空
    try:  # 尝试解析
        raw = json.loads(match.group(0))  # 解析 JSON
    except json.JSONDecodeError:  # 解析失败
        return []  # 返回空，交给兜底
    tasks = []  # 结果容器
    for index, item in enumerate(raw, start=1):  # 逐条遍历，序号从 1 开始用于补 id
        if not isinstance(item, dict) or not item.get("title"):  # 字段不合法就跳过
            continue  # 继续下一条
        tasks.append(_new_task(  # 组装成标准任务
            str(item.get("id") or f"T{index}"),  # id 缺失就用序号补
            str(item["title"]),  # 标题转字符串
            str(item.get("detail", "")),  # 细节可空
            str(item.get("tool") or "search_web"),  # 工具缺省联网检索
            expect=[str(k) for k in (item.get("expect") or [])],  # 验收关键词统一转字符串
        ))  # 结束组装
    return tasks  # 返回任务列表


def node_plan(state: PlanState):  # 第一版计划节点
    """第一版计划：大模型拆，拆不动就用模板。"""  # 说明：模型拆，拆不动用模板
    goal = state["goal"]  # 取目标
    tasks: list[Task] = []  # 先给空列表
    llm = get_llm()  # 拿模型
    if llm is not None:  # 模型可用
        try:  # 尝试让模型拆
            tasks = _parse_plan(llm.invoke(PLAN_PROMPT.format(goal=goal)).content)  # 调用规划提示词并解析结果
        except Exception:  # 模型输出异常
            tasks = []  # 当作没拆出来
    if not tasks:  # 没拆出来
        tasks = _fallback_plan(goal)  # 用模板兜底
    print(f"\n[规划] 第 1 版计划，共 {len(tasks)} 个任务")  # 打印第一版计划
    for task in tasks:  # 逐个打印
        print(f"   {task['id']}  {task['title']}")  # 缩进打印 id 与标题
    return {"tasks": tasks, "plan_round": 1,  # 写回 state：任务表与版本号
            "log": [f"规划 v1：{len(tasks)} 个任务"]}  # 日志加一条


# ============================================================================
# 5. 派活节点：保证同一时刻只有一个 running
# ============================================================================

def node_dispatch(state: PlanState):  # 派活节点：挑一个 pending 置为 running
    tasks = [dict(t) for t in state["tasks"]]  # 深拷贝任务表，避免直接改 state 里的对象
    steps = state.get("steps", 0)  # 已派活次数

    # 状态机约束：running 只能有一个。发现残留（上一轮异常）就退回 pending 重新派
    stray = [t for t in tasks if t.get("status") == "running"]  # 找出残留的 running，上一轮异常会留下
    for task in stray:  # 逐个处理
        task["status"] = "pending"  # 退回 pending，重新派

    target = _first_pending(tasks)  # 找第一个待执行任务
    if target is None:  # 没有待办
        return {"tasks": tasks, "log": ["没有待执行任务，进入汇总"]}  # 直接返回，交给路由去汇总

    if steps >= MAX_ROUND:  # 硬上限，防止 replan 反复插入任务导致图跑不完
        for task in tasks:  # 遍历任务
            if task["status"] == "pending":  # 还有 pending 的
                task["status"] = "skipped"  # 全部标成 skipped
                task["note"] = f"超过最大执行轮次 {MAX_ROUND}"  # 写上原因
        return {"tasks": tasks, "steps": steps, "log": [f"触发上限 {MAX_ROUND}，剩余任务全部跳过"]}  # 返回并记录日志

    target["status"] = "running"  # 把目标任务置为 running
    print(f"\n[派活] {target['id']} {target['title']}  → 子 agent（工具：{target.get('tool')}）")  # 打印派活信息
    return {"tasks": tasks, "steps": steps + 1, "log": [f"派活 {target['id']}"]}  # 写回任务表，steps 加一


def route_after_dispatch(state: PlanState) -> str:  # 派活之后的路由
    has_running = any(t.get("status") == "running" for t in state["tasks"])  # 是否有正在执行的任务
    return "worker" if has_running else "summarizer"  # 有就执行，没有就汇总


# ============================================================================
# 6. 执行节点：调子图，把结果写回任务
# ============================================================================

def node_worker(state: PlanState):  # 执行节点：调子图干活，把结果写回任务
    tasks = [dict(t) for t in state["tasks"]]  # 深拷贝任务表
    running = next(t for t in tasks if t.get("status") == "running")  # 取出那个 running 任务，保证只有一个

    output = worker_graph.invoke(  # 调子图：传空消息历史 + 当前任务
        {"messages": [], "task": running},  # 子图输入
        {"configurable": {"thread_id": f"{running['id']}-{state.get('plan_round', 1)}"}},  # thread_id 用 任务id-版本号，避免多轮串味
    )  # 结束调用

    # 小模型常常"只调工具不写总结"：优先取最后的文字结论，没有就拿工具回执当结论
    text = ""  # 结论文本先置空
    for message in reversed(output["messages"]):  # 从后往前找
        content = (getattr(message, "content", "") or "").strip()  # 取这条消息的文本
        if getattr(message, "type", "") == "ai" and content:  # 是 AI 消息且有内容
            text = content  # 当结论
            break  # 跳出
        if getattr(message, "type", "") == "tool" and content:  # 是工具回执且有内容
            text = content  # 拿工具回执当结论
            break  # 跳出

    running["status"] = "done"  # 任务标记完成
    running["result"] = text  # 写回结果
    running["attempts"] = running.get("attempts", 0) + 1  # 尝试次数加一
    if not text:  # 结果为空
        running["note"] = "空结果"  # 备注空结果
    print(f"[执行] {running['id']}（第 {running['attempts']} 次）结果：{(text or '空')[:60]}")  # 打印这次的结果，截断 60 字
    return {"tasks": tasks, "last_done_id": running["id"], "log": [f"完成 {running['id']}"]}  # 写回任务表、记录刚完成的 id、加日志


# ============================================================================
# 7. 重写节点：根据中间结果重排剩余任务（本作业的重点）
# ============================================================================

REPLAN_PROMPT = """你是任务调度器。一个子任务刚执行完，你要根据它的真实结果重写"剩余任务列表"。

当前目标：{goal}
已完成（含结果）：
{done}

剩余任务（可能为空）：
{remaining}

重写规则：
1. 如果某个剩余任务要的信息已经包含在上一步结果里，就不要再做了。
2. 如果上一步结果为空 / 失败，插入一条换资料源的重试任务（同一个 id，tool 换成 search_wiki）。
3. 如果结果触发了新的必要步骤，可以新增任务（id 顺延）。
4. 保留下来的任务继续 pending；被跳过的任务原样返回并带 skip=true 和 note。
5. 只输出 JSON 数组，不要解释：
[{{"id":"T2","title":"...","tool":"search_web","skip":false,"note":""}}]

如果剩余任务一个都不用改，原样返回即可。"""


def _covered(expect: list, material: str) -> bool:  # 判断结果是否已覆盖该任务
    """结果是否已经覆盖该任务：任务规划时声明的验收关键词全都出现了，就不用再干一次。"""  # 说明：验收关键词全出现就算覆盖
    keys = [k for k in (expect or []) if k]  # 过滤掉空关键词
    return bool(keys) and all(key in material for key in keys)  # 有关键词且全部命中才算覆盖


def _fallback_replan(state: PlanState, material: str) -> list[Task]:  # 离线兜底的重写：规则版
    """离线兜底的重写逻辑：规则版，行为和有模型时一致。"""  # 说明：行为和模型版一致
    tasks = [dict(t) for t in state["tasks"]]  # 深拷贝任务表
    just_done = next((t for t in tasks if t["id"] == state.get("last_done_id")), None)  # 找到刚完成的任务
    if just_done is None:  # 找不到
        return tasks  # 原样返回
    result = just_done.get("result", "")  # 取它的结果

    # 规则一：结果为空 → 换源重试一次（沿用同一个 id，便于用 Overwrite 顶掉旧事实）
    if not result.strip():  # 结果为空
        if just_done.get("attempts", 1) >= 2:  # 换源也查不到，就别再重试了
            just_done["status"] = "skipped"  # 标记跳过
            just_done["note"] = "两个资料源都没查到"  # 写原因
            return tasks  # 返回
        retry = _new_task(just_done["id"], just_done["title"],  # 构造同 id 的重试任务
                          "上一次没有查到内容，换备用资料源再查一次",  # 细节说明为什么要重试
                          "search_wiki", note="上一步结果为空，插入重试")  # 换备用资料源
        retry["attempts"] = just_done.get("attempts", 1)  # 尝试次数沿用
        tasks[tasks.index(just_done)] = retry  # 用新任务替换旧任务
        return tasks  # 返回

    # 规则二：后续任务要的信息已经在已有结果里 → 直接跳过
    for task in tasks:  # 遍历任务
        if task.get("status") == "pending" and _covered(task.get("expect"), material):  # pending 且已被覆盖
            task["status"] = "skipped"  # 标记跳过
            task["note"] = f"已被 {just_done['id']} 的结果覆盖"  # 写清楚被谁覆盖

    # 规则三：结果触发了新步骤 → 新增任务
    if ("降水概率" in result or "小雨" in result) and not any("伞" in t["title"] for t in tasks):  # 天气结果触发新步骤，且还没加过
        tasks.append(_new_task("T9", "提示用户是否需要带伞",  # 追加"带伞提示"任务
                               "降水概率不为 0，提醒带伞", "search_web", note="结果触发新增"))  # 任务细节
    return tasks  # 返回任务表


def _apply_replan(tasks: list[Task]) -> list[Task]:  # 把重写结果合并回全表，并守住状态机
    """把模型/规则给的剩余任务合并回全表，并守住状态机约束。"""  # 说明：模型给的任务要补齐字段
    for task in tasks:  # 逐条处理
        task.setdefault("status", "skipped" if task.pop("skip", False) else "pending")  # 把 skip 字段翻译成 status
        task.pop("skip", None)  # 删掉临时字段 skip
        task.setdefault("result", "")  # 补齐 result 默认值
    # 全表最多一个 running
    running = [t for t in tasks if t.get("status") == "running"]  # 找出所有 running
    for extra in running[1:]:  # 多出来的
        extra["status"] = "pending"  # 退回 pending
    return tasks  # 返回任务表


def _rewrite_tasks_with_llm(state: PlanState, material: str) -> list[Task] | None:  # 让模型重写剩余任务，失败返回 None
    llm = get_llm()  # 拿模型
    if llm is None:  # 没有模型
        return None  # 返回 None，交给规则兜底
    done = [f"- {t['id']} {t['title']}：{t['result'][:300]}" for t in state["tasks"] if t["status"] == "done"]  # 把已完成任务拼成文本
    remaining = [{"id": t["id"], "title": t["title"], "tool": t.get("tool", ""), "expect": t.get("expect")}  # 把 pending 任务整理成 JSON 列表
                 for t in state["tasks"] if t["status"] == "pending"]  # 续行：只挑待执行任务
    try:  # 尝试调用
        text = llm.invoke(REPLAN_PROMPT.format(  # 填模板
            goal=state["goal"], done="\n".join(done) or "（无）",  # 目标、已完成、剩余三个占位
            remaining=json.dumps(remaining, ensure_ascii=False),  # 剩余任务转 JSON
        )).content  # 取返回文本
    except Exception:  # 调用失败
        return None  # 返回 None
    match = re.search(r"\[.*\]", text, re.S)  # 抓 JSON 数组
    if not match:  # 没抓到
        return None  # 返回 None
    try:  # 尝试解析
        raw = json.loads(match.group(0))  # 解析 JSON
    except json.JSONDecodeError:  # 解析失败
        return None  # 返回 None

    by_id = {t["id"]: dict(t) for t in state["tasks"]}  # 按 id 建索引，便于保留原字段
    merged: list[Task] = [t for t in state["tasks"] if t["status"] in ("done", "running")]  # 已完成与正在执行的先放进结果
    for index, item in enumerate(raw, start=1):  # 遍历模型给的任务
        task_id = str(item.get("id") or f"X{index}")  # id 缺失用序号补
        if item.get("skip"):  # 标记跳过
            base = by_id.get(task_id) or _new_task(task_id, item.get("title", ""))  # 找到原任务或新建
            base["status"] = "skipped"  # 置为 skipped
            base["note"] = item.get("note") or "模型判断已被覆盖"  # 写原因
            merged.append(base)  # 加入结果
        elif task_id in by_id and by_id[task_id]["status"] == "pending":  # 原任务存在且仍是 pending
            merged.append(by_id[task_id])  # 保留原任务，别丢 result / note
        else:  # 否则
            merged.append(_new_task(task_id, item.get("title", ""), item.get("detail", ""),  # 按模型给的信息新建任务
                                    item.get("tool") or "search_web", item.get("note", ""),  # 标题、细节、工具
                                    expect=item.get("expect")))  # 备注与验收词
    return _apply_replan(merged)  # 合并后过一遍状态机校验


def node_replan(state: PlanState):  # 重写节点，本作业的核心
    tasks_in = [dict(t) for t in state["tasks"]]  # 拷贝任务表
    before = [(t["id"], t["status"]) for t in tasks_in]  # 记下重写前的 (id, 状态)，用于判断有没有变化

    # 先把刚执行完的任务写成事实；facts 带 add 归约器，同一 id 二次写入必须用 Overwrite
    update: dict[str, Any] = {}  # 本次要写回 state 的增量
    facts = list(state.get("facts", []))  # 取已有事实
    last_done = next((t for t in tasks_in if t["id"] == state.get("last_done_id")), None)  # 找到刚完成的任务
    if last_done is not None:  # 找到了
        prefix = f"[{last_done['id']}]"  # 事实前缀，用任务 id 标记
        fact = f"{prefix} {last_done['title']} → {last_done['result'][:300]}"  # 拼出这条事实，结果截断 300 字
        if any(item.startswith(prefix) for item in facts):  # 已经有过同 id 的事实
            kept = [item for item in facts if not item.startswith(prefix)]  # 先剔除旧的
            update["facts"] = Overwrite(kept + [fact])  # 覆写：整段替换，旧结论不再留在 state 里
            print(f"[覆写] {last_done['id']} 的旧结论被整条替换")  # 打印覆写提示
        else:  # 没有旧事实
            update["facts"] = [fact]  # 直接追加
        facts = [item for item in facts if not item.startswith(prefix)] + [fact]  # 同步更新本地 facts，供本节点后续判断

    material = "\n".join(facts)  # 把事实拼成一段材料
    new_tasks = _rewrite_tasks_with_llm(state, material) or _fallback_replan(state, material)  # 优先让模型重写，失败退回规则版
    new_tasks = _apply_replan(new_tasks)  # 再过一遍状态机校验

    for task in new_tasks:  # 遍历新任务
        if task["status"] == "done":  # 已完成的
            task["replan_seen"] = True  # 打个标记，调试用

    after = [(t["id"], t["status"]) for t in new_tasks]  # 记下重写后的 (id, 状态)
    changed = before != after  # 前后对比，判断计划有没有变
    summary = "；".join(f"{i}:{s}" for i, s in after)  # 拼出摘要字符串
    print(f"[重写] 计划 v{state.get('plan_round', 1) + 1}{'（有变化）' if changed else '（无变化）'} → {summary}")  # 打印第几版、有没有变化、各任务状态

    update.update({"tasks": new_tasks,  # 写回 state：新任务表
                   "plan_round": state.get("plan_round", 1) + 1,  # 版本号加一
                   "log": [f"重写 v{state.get('plan_round', 1) + 1}：{'有变化' if changed else '无变化'}"]})  # 日志加一条
    return update


# ============================================================================
# 8. 人工断点：计划变了就停下来等确认（--approve 时启用）
# ============================================================================

def node_approval(state: PlanState):  # 人工确认节点，--approve 时启用
    if not state.get("need_approval"):  # 没开人工确认
        return {}  # 什么都不改，直接放行
    pending = [{"id": t["id"], "title": t["title"], "status": t["status"]} for t in state["tasks"]]  # 把当前任务精简成清单
    decision = interrupt({"asks": "计划已重写，是否继续执行？", "tasks": pending})  # 挂起，等外部 resume 传回决定
    if str(decision).strip().lower() in ("no", "n", "reject", "取消", "回滚"):  # 决定是拒绝或回滚
        print("[人工] 已回滚到重写前的计划，直接汇总")  # 打印回滚提示
        return {"tasks": [dict(t, status="skipped", note="人工回滚")  # 把 pending 全部标成 skipped
                          if t["status"] == "pending" else t for t in state["tasks"]]}  # 续行：不是 pending 的保持原样
    return {}  # 放行


# ============================================================================
# 9. 汇总节点
# ============================================================================

def node_summarize(state: PlanState):  # 汇总节点
    blocks = []  # 结果块容器
    for task in state["tasks"]:  # 遍历任务
        if task["status"] == "done" and task.get("result"):  # 已完成且有结果
            blocks.append(f"{task['title']}：{task['result']}")  # 写进汇总材料
        elif task["status"] == "skipped":  # 被跳过的
            blocks.append(f"{task['title']}：{task.get('note') or '跳过'}")  # 写上跳过原因
    material = "\n".join(blocks) or "（没有拿到任何有效结果）"  # 拼成材料，全空就给提示

    llm = get_llm()  # 拿模型
    final = ""  # 最终答案先置空
    if llm is not None:  # 模型可用
        try:  # 尝试让模型润色
            final = llm.invoke(  # 提示词：只依据结果、不许编造
                f"根据下面的执行结果回答用户目标，用中文，不要编造结果里没有的内容。\n"  # 第一段
                f"目标：{state['goal']}\n结果：\n{material}"  # 第二段：目标与结果
            ).content.strip()  # 取回答
        except Exception:  # 调用异常
            final = ""  # 当作没润色
    if not final:  # 没有润色结果
        final = f"目标：{state['goal']}\n" + "\n".join(f"- {line}" for line in blocks)  # 用模板拼一份
    print("\n[汇总]\n" + final)  # 打印最终答案
    return {"final": final}  # 写回 final


# ============================================================================
# 10. 组装图
# ============================================================================

def build_graph(checkpointer=None):  # 建图函数，可传 checkpointer
    builder = StateGraph(PlanState)  # 创建图构造器
    builder.add_node("planner", node_plan)  # 注册规划节点
    builder.add_node("dispatch", node_dispatch)  # 注册派活节点
    builder.add_node("worker", node_worker)  # 注册执行节点
    builder.add_node("replan", node_replan)  # 注册重写节点
    builder.add_node("approval", node_approval)  # 注册人工确认节点
    builder.add_node("summarizer", node_summarize)  # 注册汇总节点

    builder.add_edge(START, "planner")  # 起点接规划
    builder.add_edge("planner", "dispatch")  # 规划接派活
    builder.add_conditional_edges("dispatch", route_after_dispatch,  # 派活后条件路由
                                 {"worker": "worker", "summarizer": "summarizer"})  # 两个去处：执行 / 汇总
    builder.add_edge("worker", "replan")  # 执行完接重写
    builder.add_edge("replan", "approval")  # 重写完接人工确认
    builder.add_edge("approval", "dispatch")   # 回到派活：计划重写后重新选任务
    builder.add_edge("summarizer", END)  # 汇总接终点

    return builder.compile(checkpointer=checkpointer)  # 编译并返回图


# ============================================================================
# 11. 命令行
# ============================================================================

DEMOS = [  # 内置两个演示目标
    "帮我查一下2025年NBA总冠军是哪支球队、主力球员都有谁、总决赛比分是多少",  # 第一个：NBA，演示一次搜索覆盖三步
    "2024年诺贝尔物理学奖颁给了谁，主要贡献是什么",  # 第二个：诺贝尔，演示查不到→换源→覆写
]

TITLES = {  # 节点名到中文标题的映射，流式打印用
    "planner": "规划", "dispatch": "派活", "worker": "执行",  # 第一行映射
    "replan": "重写计划", "approval": "人工确认", "summarizer": "汇总",  # 第二行映射
}


def run(goal: str, stream: bool, approve: bool):  # 单次运行的封装
    saver = InMemorySaver()  # 内存 checkpointer
    app = build_graph(saver)  # 建图
    config = {"configurable": {"thread_id": f"goal-{abs(hash(goal)) % 10000}"}, "recursion_limit": 60}  # 线程配置：thread_id 按目标哈希，recursion_limit 放宽到 60
    payload = {"goal": goal, "facts": [], "log": [], "plan_round": 1, "need_approval": approve}  # 初始 state：目标、空事实、空日志、第一版、是否人工确认

    print("=" * 70)  # 打印分隔线
    print("目标：" + goal)  # 打印目标

    if stream:  # 流式模式
        # 流式：每次节点执行完立刻打印它的增量，边跑边看计划怎么变
        stream_input: Any = payload  # 流式输入先放初始 state
        while True:  # 循环，直到没有断点
            interrupted = None  # 断点信息先清空
            for chunk in app.stream(stream_input, config, stream_mode="updates"):  # 流式跑，每步拿增量
                for node, update in chunk.items():  # chunk 是 节点名 到 增量的映射
                    if node == "__interrupt__":  # 遇到断点
                        interrupted = update  # 记下断点
                        continue  # 跳过
                    keys = list(update) if isinstance(update, dict) else []  # 取增量里的字段名
                    print(f"[{TITLES.get(node, node)}] 更新字段：{keys}")  # 打印这个节点更新了哪些字段
            if not interrupted:  # 没有断点
                break  # 结束循环
            print(f"\n[人工断点] {interrupted[0].value}")  # 有断点就打印问题
            answer = input("继续执行？(y/n) ").strip() or "y"  # 问用户继续还是回滚
            stream_input = Command(resume=answer)  # 从断点处续跑，state 是 checkpointer 里存的
        state = app.get_state(config).values  # 取最终 state
        return state.get("final", "")  # 返回最终答案

    result = app.invoke(payload, config)  # 非流式：一次跑完

    while "__interrupt__" in result:  # 人工断点：等用户点头再放行
        print(f"\n[人工断点] {result['__interrupt__'][0].value}")  # 打印断点问题
        answer = input("继续执行？(y/n) ").strip() or "y"  # 读取用户输入，默认 y
        result = app.invoke(Command(resume=answer), config)  # 带上 resume 再跑一次

    return result.get("final", "")  # 返回最终答案


if __name__ == "__main__":  # 脚本入口
    argv = sys.argv[1:]  # 取命令行参数
    if "--graph" in argv:  # 导出图结构
        app = build_graph()  # 建图
        mermaid = app.get_graph().draw_mermaid()  # 画成 Mermaid
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph.mmd")  # 输出路径
        with open(path, "w", encoding="utf-8") as handle:  # 写文件
            handle.write(mermaid)  # 写入内容
        print("图结构已导出：" + path)  # 打印路径
        sys.exit(0)  # 退出

    if "--ask" in argv:  # 交互模式
        run(input("请输入目标：").strip(), "--stream" in argv, "--approve" in argv)  # 读用户输入的目标再跑
    elif "--demo" in argv or not argv:  # 默认跑内置 demo
        for demo in DEMOS:  # 逐个跑
            run(demo, "--stream" in argv, "--approve" in argv)  # 跑一个目标
    else:  # 否则
        run(" ".join(a for a in argv if not a.startswith("--")),  # 把非 -- 开头的参数拼成目标
            "--stream" in argv, "--approve" in argv)
