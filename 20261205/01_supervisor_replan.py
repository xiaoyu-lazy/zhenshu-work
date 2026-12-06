# -*- coding: utf-8 -*-
"""作业一：主从架构 + 计划重写（Replan）/ 状态覆写（Overwrite）

图结构：

    START → planner ─→ dispatch ─(还有 pending 任务)─→ worker（子图）─→ replan ─┐
                ▲                       │                                      │
                └───────────────────────┴──────────────────────────────────────┘
                                        │(没有 pending 任务了)
                                        ▼
                                    summarizer → END

三个关键点，对应课上讲的"拆任务 + 随结果改变"：

1. 任务状态机：每个任务带 status，只允许 pending / running / done / skipped 四态，
   并且全表同一时刻最多一个 running（老师明确要求的约束）。
2. 重写（Replan）：worker 干完一步，replan 节点拿着"这一步的真实结果 + 剩余任务"
   重新生成剩余任务列表——可以跳过、合并、新增、换工具，planner 不会预设到底几步。
3. 覆写（Overwrite）：facts 通道带 operator.add 归约器，只能追加不能删。
   当同一个任务被重试、旧结论作废时，必须用 langgraph.types.Overwrite 整段顶掉，
   否则 state 里会同时留着"旧错误结论"和"新结论"。

运行：
    python 01_supervisor_replan.py            # 跑内置两个 demo（无需大模型也能跑）
    python 01_supervisor_replan.py --ask      # 交互输入目标
    python 01_supervisor_replan.py --stream   # 一边执行一边打印每个节点的增量（流式）
    python 01_supervisor_replan.py --approve  # 每次重写计划都要人工确认（人工断点 interrupt）
    python 01_supervisor_replan.py --graph    # 导出 graph.mmd
"""

import json
import operator
import re
import sys
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: F401
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Overwrite, interrupt

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import os

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 大模型按需初始化：没装 / 连不上就整体走离线兜底，保证 demo 一定能跑
_LLM = None
_LLM_OK = None


def get_llm():
    global _LLM, _LLM_OK
    if _LLM_OK is False:
        return None
    if _LLM is None:
        try:
            from langchain_ollama import ChatOllama

            _LLM = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0.1)
        except Exception:
            _LLM_OK = False
            return None
    if _LLM_OK is None:  # 第一次真正探活，避免每轮都白等超时
        try:
            _LLM.invoke("ping")
            _LLM_OK = True
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")
        except Exception as error:
            _LLM_OK = False
            print(f"[模型] 不可用（{type(error).__name__}），改用离线兜底逻辑，机制照样完整")
            return None
    return _LLM


# ============================================================================
# 1. 从属 Agent 的工具（主 agent 只负责规划，干活全靠这些工具）
# ============================================================================

DOCS = {
    "nba": (
        "2025年NBA总冠军是俄克拉荷马城雷霆队（Oklahoma City Thunder）。"
        "总决赛4-3击败印第安纳步行者，抢七103-91拿下队史首冠。"
        "主力球员：谢伊·吉尔杰斯-亚历山大（场均30.3分，总决赛MVP）、杰伦·威廉姆斯、"
        "切特·霍姆格伦、卢·多尔特。"
    ),
    "天气": "成都明天多云转小雨，16~22℃，降水概率70%，东北风2级。",
    "通勤": "成都明天早高峰天府大道、二环高架易积水，地铁1号线运力充足，建议地铁出行。",
}
# 第二个数据源：故意的"换源"通道，用来演示第一步查不到时 replan 插入重试任务
WIKI = {
    "诺贝尔": "2024年诺贝尔物理学奖授予John Hopfield与Geoffrey Hinton，表彰其在人工神经网络与机器学习方面的奠基性发现。",
}


@tool
def search_web(query: str) -> str:
    """联网检索资料。query 传要查的内容，返回命中的原文片段；查不到返回空字符串。"""
    hits = [text for key, text in DOCS.items() if key.lower() in query.lower()]
    return "\n".join(hits)


@tool
def search_wiki(query: str) -> str:
    """备用检索源（维基口径）。当 search_web 查不到时换这个源再试一次。"""
    hits = [text for key, text in WIKI.items() if key in query]
    return "\n".join(hits)


@tool
def calculator(expression: str) -> str:
    """做四则运算。expression 传算式，例如 3*4+1。"""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "只支持四则运算"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as error:
        return f"算不了：{error}"


TOOLS = [search_web, search_wiki, calculator]
TOOL_MAP = {item.name: item for item in TOOLS}


# ============================================================================
# 2. 从属 Agent：每个任务都跑一张"agent + 工具"的子图
# ============================================================================

class WorkerState(MessagesState, total=False):
    task: dict  # 当前要执行的那个任务（主 agent 派下来的活）


def build_worker(name: str = "worker"):
    """子图：agent 节点负责想/调工具，ToolNode 负责执行，循环到不用工具为止。"""

    def agent_node(state: WorkerState):
        task = state.get("task") or {}
        llm = get_llm()
        if llm is not None:
            system = SystemMessage(
                "你是执行专员，只完成派给你的这一件事。必须调用工具拿数据，"
                "不要编造。查不到就如实说查不到。用一两句话给出结论。"
            )
            human = HumanMessage(f"任务：{task.get('title', '')}\n要求：{task.get('detail', '')}")
            return {"messages": [llm.bind_tools(TOOLS).invoke([system, human])]}

        # 离线兜底：直接按任务指定的工具跑一次，把工具输出当结论
        tool_name = task.get("tool") or "search_web"
        fn = TOOL_MAP.get(tool_name, search_web)
        arg_name = next(iter(fn.args), "query")
        try:
            output = fn.invoke({arg_name: task.get("title", "")})
        except Exception as error:
            output = f"工具执行失败：{error}"
        return {"messages": [AIMessage(content=str(output).strip())]}

    def route(state: WorkerState):
        """子 agent 内部的循环控制：最多调 2 次工具就必须收口，防止小模型反复调工具空转。"""
        messages = state["messages"]
        tool_rounds = sum(1 for m in messages if getattr(m, "type", "") == "tool")
        last = messages[-1] if messages else None
        if getattr(last, "tool_calls", None) and tool_rounds < 2:
            return "tools"
        if getattr(last, "type", "") == "tool":
            return "agent"
        return END

    graph = StateGraph(WorkerState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(name=name)


worker_graph = build_worker()


# ============================================================================
# 3. 主图状态
# ============================================================================

class Task(TypedDict, total=False):
    id: str           # T1、T2……
    title: str        # 一句话说清干什么
    detail: str       # 给子 agent 的补充说明
    tool: str         # 建议用哪个工具
    status: str       # pending / running / done / skipped
    result: str       # 中间结果
    note: str         # 备注：为什么被跳过 / 为什么被插入
    expect: list      # 验收关键词：这些词都出现在已有结果里，就说明这活不用再干了
    attempts: int     # 这个任务试过几次


class PlanState(TypedDict, total=False):
    goal: str
    # 关键：tasks 不挂归约器 → 节点返回 {"tasks": [...]} 就是整表替换，天然支持"重写"
    tasks: list[Task]
    # facts 挂了 operator.add → 只能追加；要去掉旧结论必须用 Overwrite
    facts: Annotated[list[str], operator.add]
    log: Annotated[list[str], operator.add]
    plan_round: int          # 计划改到第几版
    steps: int               # 一共派了几次活（防抖动的硬上限）
    last_done_id: str        # 刚执行完的那个任务 id（写事实用）
    need_approval: bool      # 是否每次都人工确认（人工断点）
    final: str


MAX_ROUND = 8  # 最多派活 8 次，防止 replan 抖成死循环


def _new_task(task_id: str, title: str, detail: str = "", tool: str = "search_web",
              note: str = "", expect: list | None = None) -> Task:
    return {"id": task_id, "title": title, "detail": detail, "tool": tool,
            "status": "pending", "result": "", "note": note,
            "expect": list(expect or []), "attempts": 0}


def _first_pending(tasks: list[Task]) -> Task | None:
    return next((t for t in tasks if t.get("status") == "pending"), None)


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


def _fallback_plan(goal: str) -> list[Task]:
    """离线兜底：按关键词套模板。保证没有大模型时也能演示完整的重写流程。"""
    if "NBA" in goal.upper() or "总冠军" in goal:
        return [
            _new_task("T1", "查2025年NBA总冠军是哪支球队", expect=["总冠军"]),
            _new_task("T2", "查这支球队的主力球员名单", expect=["主力球员"]),
            _new_task("T3", "查总决赛的比分", expect=["总决赛"]),
        ]
    if "诺贝尔" in goal or "诺奖" in goal:
        return [
            _new_task("T1", "查2024年诺贝尔物理学奖的获奖成果", tool="search_web", expect=["诺贝尔"]),
        ]
    if "天气" in goal:
        return [
            _new_task("T1", "查成都明天的天气", expect=["降水概率"]),
            _new_task("T2", "根据天气给出出行建议", expect=["建议"]),
        ]
    return [_new_task("T1", f"查询：{goal}")]


def _parse_plan(text: str) -> list[Task]:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    tasks = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict) or not item.get("title"):
            continue
        tasks.append(_new_task(
            str(item.get("id") or f"T{index}"),
            str(item["title"]),
            str(item.get("detail", "")),
            str(item.get("tool") or "search_web"),
            expect=[str(k) for k in (item.get("expect") or [])],
        ))
    return tasks


def node_plan(state: PlanState):
    """第一版计划：大模型拆，拆不动就用模板。"""
    goal = state["goal"]
    tasks: list[Task] = []
    llm = get_llm()
    if llm is not None:
        try:
            tasks = _parse_plan(llm.invoke(PLAN_PROMPT.format(goal=goal)).content)
        except Exception:
            tasks = []
    if not tasks:
        tasks = _fallback_plan(goal)
    print(f"\n[规划] 第 1 版计划，共 {len(tasks)} 个任务")
    for task in tasks:
        print(f"   {task['id']}  {task['title']}")
    return {"tasks": tasks, "plan_round": 1,
            "log": [f"规划 v1：{len(tasks)} 个任务"]}


# ============================================================================
# 5. 派活节点：保证同一时刻只有一个 running
# ============================================================================

def node_dispatch(state: PlanState):
    tasks = [dict(t) for t in state["tasks"]]
    steps = state.get("steps", 0)

    # 状态机约束：running 只能有一个。发现残留（上一轮异常）就退回 pending 重新派
    stray = [t for t in tasks if t.get("status") == "running"]
    for task in stray:
        task["status"] = "pending"

    target = _first_pending(tasks)
    if target is None:
        return {"tasks": tasks, "log": ["没有待执行任务，进入汇总"]}

    if steps >= MAX_ROUND:  # 硬上限，防止 replan 反复插入任务导致图跑不完
        for task in tasks:
            if task["status"] == "pending":
                task["status"] = "skipped"
                task["note"] = f"超过最大执行轮次 {MAX_ROUND}"
        return {"tasks": tasks, "steps": steps, "log": [f"触发上限 {MAX_ROUND}，剩余任务全部跳过"]}

    target["status"] = "running"
    print(f"\n[派活] {target['id']} {target['title']}  → 子 agent（工具：{target.get('tool')}）")
    return {"tasks": tasks, "steps": steps + 1, "log": [f"派活 {target['id']}"]}


def route_after_dispatch(state: PlanState) -> str:
    has_running = any(t.get("status") == "running" for t in state["tasks"])
    return "worker" if has_running else "summarizer"


# ============================================================================
# 6. 执行节点：调子图，把结果写回任务
# ============================================================================

def node_worker(state: PlanState):
    tasks = [dict(t) for t in state["tasks"]]
    running = next(t for t in tasks if t.get("status") == "running")

    output = worker_graph.invoke(
        {"messages": [], "task": running},
        {"configurable": {"thread_id": f"{running['id']}-{state.get('plan_round', 1)}"}},
    )

    # 小模型常常"只调工具不写总结"：优先取最后的文字结论，没有就拿工具回执当结论
    text = ""
    for message in reversed(output["messages"]):
        content = (getattr(message, "content", "") or "").strip()
        if getattr(message, "type", "") == "ai" and content:
            text = content
            break
        if getattr(message, "type", "") == "tool" and content:
            text = content
            break

    running["status"] = "done"
    running["result"] = text
    running["attempts"] = running.get("attempts", 0) + 1
    if not text:
        running["note"] = "空结果"
    print(f"[执行] {running['id']}（第 {running['attempts']} 次）结果：{(text or '空')[:60]}")
    return {"tasks": tasks, "last_done_id": running["id"], "log": [f"完成 {running['id']}"]}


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


def _covered(expect: list, material: str) -> bool:
    """结果是否已经覆盖该任务：任务规划时声明的验收关键词全都出现了，就不用再干一次。"""
    keys = [k for k in (expect or []) if k]
    return bool(keys) and all(key in material for key in keys)


def _fallback_replan(state: PlanState, material: str) -> list[Task]:
    """离线兜底的重写逻辑：规则版，行为和有模型时一致。"""
    tasks = [dict(t) for t in state["tasks"]]
    just_done = next((t for t in tasks if t["id"] == state.get("last_done_id")), None)
    if just_done is None:
        return tasks
    result = just_done.get("result", "")

    # 规则一：结果为空 → 换源重试一次（沿用同一个 id，便于用 Overwrite 顶掉旧事实）
    if not result.strip():
        if just_done.get("attempts", 1) >= 2:  # 换源也查不到，就别再重试了
            just_done["status"] = "skipped"
            just_done["note"] = "两个资料源都没查到"
            return tasks
        retry = _new_task(just_done["id"], just_done["title"],
                          "上一次没有查到内容，换备用资料源再查一次",
                          "search_wiki", note="上一步结果为空，插入重试")
        retry["attempts"] = just_done.get("attempts", 1)
        tasks[tasks.index(just_done)] = retry
        return tasks

    # 规则二：后续任务要的信息已经在已有结果里 → 直接跳过
    for task in tasks:
        if task.get("status") == "pending" and _covered(task.get("expect"), material):
            task["status"] = "skipped"
            task["note"] = f"已被 {just_done['id']} 的结果覆盖"

    # 规则三：结果触发了新步骤 → 新增任务
    if ("降水概率" in result or "小雨" in result) and not any("伞" in t["title"] for t in tasks):
        tasks.append(_new_task("T9", "提示用户是否需要带伞",
                               "降水概率不为 0，提醒带伞", "search_web", note="结果触发新增"))
    return tasks


def _apply_replan(tasks: list[Task]) -> list[Task]:
    """把模型/规则给的剩余任务合并回全表，并守住状态机约束。"""
    for task in tasks:
        task.setdefault("status", "skipped" if task.pop("skip", False) else "pending")
        task.pop("skip", None)
        task.setdefault("result", "")
    # 全表最多一个 running
    running = [t for t in tasks if t.get("status") == "running"]
    for extra in running[1:]:
        extra["status"] = "pending"
    return tasks


def _rewrite_tasks_with_llm(state: PlanState, material: str) -> list[Task] | None:
    llm = get_llm()
    if llm is None:
        return None
    done = [f"- {t['id']} {t['title']}：{t['result'][:300]}" for t in state["tasks"] if t["status"] == "done"]
    remaining = [{"id": t["id"], "title": t["title"], "tool": t.get("tool", ""), "expect": t.get("expect")}
                 for t in state["tasks"] if t["status"] == "pending"]
    try:
        text = llm.invoke(REPLAN_PROMPT.format(
            goal=state["goal"], done="\n".join(done) or "（无）",
            remaining=json.dumps(remaining, ensure_ascii=False),
        )).content
    except Exception:
        return None
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return None
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    by_id = {t["id"]: dict(t) for t in state["tasks"]}
    merged: list[Task] = [t for t in state["tasks"] if t["status"] in ("done", "running")]
    for index, item in enumerate(raw, start=1):
        task_id = str(item.get("id") or f"X{index}")
        if item.get("skip"):
            base = by_id.get(task_id) or _new_task(task_id, item.get("title", ""))
            base["status"] = "skipped"
            base["note"] = item.get("note") or "模型判断已被覆盖"
            merged.append(base)
        elif task_id in by_id and by_id[task_id]["status"] == "pending":
            merged.append(by_id[task_id])  # 保留原任务，别丢 result / note
        else:
            merged.append(_new_task(task_id, item.get("title", ""), item.get("detail", ""),
                                    item.get("tool") or "search_web", item.get("note", ""),
                                    expect=item.get("expect")))
    return _apply_replan(merged)


def node_replan(state: PlanState):
    tasks_in = [dict(t) for t in state["tasks"]]
    before = [(t["id"], t["status"]) for t in tasks_in]

    # 先把刚执行完的任务写成事实；facts 带 add 归约器，同一 id 二次写入必须用 Overwrite
    update: dict[str, Any] = {}
    facts = list(state.get("facts", []))
    last_done = next((t for t in tasks_in if t["id"] == state.get("last_done_id")), None)
    if last_done is not None:
        prefix = f"[{last_done['id']}]"
        fact = f"{prefix} {last_done['title']} → {last_done['result'][:300]}"
        if any(item.startswith(prefix) for item in facts):
            kept = [item for item in facts if not item.startswith(prefix)]
            update["facts"] = Overwrite(kept + [fact])  # 覆写：整段替换，旧结论不再留在 state 里
            print(f"[覆写] {last_done['id']} 的旧结论被整条替换")
        else:
            update["facts"] = [fact]
        facts = [item for item in facts if not item.startswith(prefix)] + [fact]

    material = "\n".join(facts)
    new_tasks = _rewrite_tasks_with_llm(state, material) or _fallback_replan(state, material)
    new_tasks = _apply_replan(new_tasks)

    for task in new_tasks:
        if task["status"] == "done":
            task["replan_seen"] = True

    after = [(t["id"], t["status"]) for t in new_tasks]
    changed = before != after
    summary = "；".join(f"{i}:{s}" for i, s in after)
    print(f"[重写] 计划 v{state.get('plan_round', 1) + 1}{'（有变化）' if changed else '（无变化）'} → {summary}")

    update.update({"tasks": new_tasks,
                   "plan_round": state.get("plan_round", 1) + 1,
                   "log": [f"重写 v{state.get('plan_round', 1) + 1}：{'有变化' if changed else '无变化'}"]})
    return update


# ============================================================================
# 8. 人工断点：计划变了就停下来等确认（--approve 时启用）
# ============================================================================

def node_approval(state: PlanState):
    if not state.get("need_approval"):
        return {}
    pending = [{"id": t["id"], "title": t["title"], "status": t["status"]} for t in state["tasks"]]
    decision = interrupt({"asks": "计划已重写，是否继续执行？", "tasks": pending})
    if str(decision).strip().lower() in ("no", "n", "reject", "取消", "回滚"):
        print("[人工] 已回滚到重写前的计划，直接汇总")
        return {"tasks": [dict(t, status="skipped", note="人工回滚")
                          if t["status"] == "pending" else t for t in state["tasks"]]}
    return {}


# ============================================================================
# 9. 汇总节点
# ============================================================================

def node_summarize(state: PlanState):
    blocks = []
    for task in state["tasks"]:
        if task["status"] == "done" and task.get("result"):
            blocks.append(f"{task['title']}：{task['result']}")
        elif task["status"] == "skipped":
            blocks.append(f"{task['title']}：{task.get('note') or '跳过'}")
    material = "\n".join(blocks) or "（没有拿到任何有效结果）"

    llm = get_llm()
    final = ""
    if llm is not None:
        try:
            final = llm.invoke(
                f"根据下面的执行结果回答用户目标，用中文，不要编造结果里没有的内容。\n"
                f"目标：{state['goal']}\n结果：\n{material}"
            ).content.strip()
        except Exception:
            final = ""
    if not final:
        final = f"目标：{state['goal']}\n" + "\n".join(f"- {line}" for line in blocks)
    print("\n[汇总]\n" + final)
    return {"final": final}


# ============================================================================
# 10. 组装图
# ============================================================================

def build_graph(checkpointer=None):
    builder = StateGraph(PlanState)
    builder.add_node("planner", node_plan)
    builder.add_node("dispatch", node_dispatch)
    builder.add_node("worker", node_worker)
    builder.add_node("replan", node_replan)
    builder.add_node("approval", node_approval)
    builder.add_node("summarizer", node_summarize)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "dispatch")
    builder.add_conditional_edges("dispatch", route_after_dispatch,
                                 {"worker": "worker", "summarizer": "summarizer"})
    builder.add_edge("worker", "replan")
    builder.add_edge("replan", "approval")
    builder.add_edge("approval", "dispatch")   # 回到派活：计划重写后重新选任务
    builder.add_edge("summarizer", END)

    return builder.compile(checkpointer=checkpointer)


# ============================================================================
# 11. 命令行
# ============================================================================

DEMOS = [
    "帮我查一下2025年NBA总冠军是哪支球队、主力球员都有谁、总决赛比分是多少",
    "2024年诺贝尔物理学奖颁给了谁，主要贡献是什么",
]

TITLES = {
    "planner": "规划", "dispatch": "派活", "worker": "执行",
    "replan": "重写计划", "approval": "人工确认", "summarizer": "汇总",
}


def run(goal: str, stream: bool, approve: bool):
    saver = InMemorySaver()
    app = build_graph(saver)
    config = {"configurable": {"thread_id": f"goal-{abs(hash(goal)) % 10000}"}, "recursion_limit": 60}
    payload = {"goal": goal, "facts": [], "log": [], "plan_round": 1, "need_approval": approve}

    print("=" * 70)
    print("目标：" + goal)

    if stream:
        # 流式：每次节点执行完立刻打印它的增量，边跑边看计划怎么变
        stream_input: Any = payload
        while True:
            interrupted = None
            for chunk in app.stream(stream_input, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        interrupted = update
                        continue
                    keys = list(update) if isinstance(update, dict) else []
                    print(f"[{TITLES.get(node, node)}] 更新字段：{keys}")
            if not interrupted:
                break
            print(f"\n[人工断点] {interrupted[0].value}")
            answer = input("继续执行？(y/n) ").strip() or "y"
            stream_input = Command(resume=answer)  # 从断点处续跑，state 是 checkpointer 里存的
        state = app.get_state(config).values
        return state.get("final", "")

    result = app.invoke(payload, config)

    while "__interrupt__" in result:  # 人工断点：等用户点头再放行
        print(f"\n[人工断点] {result['__interrupt__'][0].value}")
        answer = input("继续执行？(y/n) ").strip() or "y"
        result = app.invoke(Command(resume=answer), config)

    return result.get("final", "")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--graph" in argv:
        app = build_graph()
        mermaid = app.get_graph().draw_mermaid()
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph.mmd")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(mermaid)
        print("图结构已导出：" + path)
        sys.exit(0)

    if "--ask" in argv:
        run(input("请输入目标：").strip(), "--stream" in argv, "--approve" in argv)
    elif "--demo" in argv or not argv:
        for demo in DEMOS:
            run(demo, "--stream" in argv, "--approve" in argv)
    else:
        run(" ".join(a for a in argv if not a.startswith("--")),
            "--stream" in argv, "--approve" in argv)