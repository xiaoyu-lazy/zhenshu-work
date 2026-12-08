# -*- coding: utf-8 -*-

import json
import operator
import os
import re
import sys
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Overwrite, interrupt

try:  # 有 .env 就加载，没装 python-dotenv 也能跑
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MAX_ROUND = 8  # 最多派活次数，防止重写来回抖成死循环

_LLM, _LLM_OK = None, None  # 模型缓存；探活结果 None 未测 / True 可用 / False 不可用


def get_llm():
    """按需连本地 Ollama；连不上就返回 None，全流程退回规则兜底。"""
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
    if _LLM_OK is None:  # 第一次真正探活，避免每步都白等超时
        try:
            _LLM.invoke("ping")
            _LLM_OK = True
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")
        except Exception as error:
            _LLM_OK = False
            print(f"[模型] 不可用（{type(error).__name__}），走离线兜底")
            return None
    return _LLM


# ---------------------------------------------------------------- 从属 agent 的工具
# 两个假数据源：DOCS 是主源，WIKI 是备用源，专门用来演示"查不到 → 换源重试"
DOCS = {
    "nba": "2025年NBA总冠军是俄克拉荷马城雷霆队，总决赛4-3击败印第安纳步行者，抢七103-91拿下队史首冠。"
           "主力球员：谢伊·吉尔杰斯-亚历山大（场均30.3分，总决赛MVP）、杰伦·威廉姆斯、切特·霍姆格伦、卢·多尔特。",
    "天气": "成都明天多云转小雨，16~22℃，降水概率70%，东北风2级。",
    "通勤": "成都明天早高峰天府大道、二环高架易积水，地铁1号线运力充足，建议地铁出行。",
}
WIKI = {"诺贝尔": "2024年诺贝尔物理学奖授予John Hopfield与Geoffrey Hinton，表彰其在人工神经网络与机器学习方面的奠基性发现。"}


@tool
def search_web(query: str) -> str:
    """联网检索资料，查不到返回空字符串。"""
    return "\n".join(text for key, text in DOCS.items() if key.lower() in query.lower())


@tool
def search_wiki(query: str) -> str:
    """备用检索源（维基口径），search_web 查不到时换这个源再试。"""
    return "\n".join(text for key, text in WIKI.items() if key in query)


@tool
def calculator(expression: str) -> str:
    """做四则运算，例如 3*4+1。"""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):  # 只放行四则运算，不用裸 eval
        return "只支持四则运算"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as error:
        return f"算不了：{error}"


TOOLS = [search_web, search_wiki, calculator]
TOOL_MAP = {item.name: item for item in TOOLS}


# ---------------------------------------------------------------- 从属 agent（子图）
class WorkerState(MessagesState, total=False):
    task: dict  # 主 agent 派下来的那一个任务


def build_worker(name: str = "worker"):
    """子图：agent 想、ToolNode 干，循环到不再调工具为止，一次只处理一个任务。"""

    def agent_node(state: WorkerState):
        task = state.get("task") or {}
        llm = get_llm()
        if llm is not None:
            system = SystemMessage(content="你是执行专员，只完成派给你的这一件事。必须调用工具拿数据，不许编造，"
                                           "查不到就如实说查不到，用一两句话给结论。")
            human = HumanMessage(content=f"任务：{task.get('title', '')}\n要求：{task.get('detail', '')}")
            return {"messages": [llm.bind_tools(TOOLS).invoke([system, human])]}
        # 离线兜底：直接按任务指定的工具跑一次，工具输出当结论
        fn = TOOL_MAP.get(task.get("tool") or "search_web", search_web)
        arg = next(iter(fn.args), "query")
        try:
            output = fn.invoke({arg: task.get("title", "")})
        except Exception as error:
            output = f"工具执行失败：{error}"
        return {"messages": [AIMessage(content=str(output).strip())]}

    def route(state: WorkerState):
        messages = state["messages"]
        rounds = sum(1 for m in messages if getattr(m, "type", "") == "tool")
        last = messages[-1] if messages else None
        if getattr(last, "tool_calls", None) and rounds < 2:  # 最多两轮工具，防止小模型空转
            return "tools"
        return "agent" if getattr(last, "type", "") == "tool" else END

    graph = StateGraph(WorkerState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(name=name)


worker_graph = build_worker()


# ---------------------------------------------------------------- 主图状态
class Task(TypedDict, total=False):
    id: str
    title: str
    detail: str
    tool: str
    status: str  # pending / running / done / skipped
    result: str
    note: str
    expect: list  # 验收关键词：全出现在已有结果里，这活就不用再干
    attempts: int


class PlanState(TypedDict, total=False):
    goal: str
    # tasks 不挂归约器：节点返回 {"tasks": [...]} 就是整表替换，这就是"重写"
    tasks: list[Task]
    # facts 挂 operator.add 只能追加；要顶掉旧结论必须用 Overwrite
    facts: Annotated[list[str], operator.add]
    log: Annotated[list[str], operator.add]
    plan_round: int
    steps: int
    last_done_id: str
    need_approval: bool
    final: str


def new_task(task_id: str, title: str, detail: str = "", tool: str = "search_web",
             note: str = "", expect: list | None = None) -> Task:
    return {"id": task_id, "title": title, "detail": detail, "tool": tool, "status": "pending",
            "result": "", "note": note, "expect": list(expect or []), "attempts": 0}


def parse_array(text: str) -> list:  # 从模型输出里抠第一个 JSON 数组，抠不出返回空
    match = re.search(r"\[.*\]", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


# ---------------------------------------------------------------- ① 规划：只拆任务，不干活
PLAN_PROMPT = """你是任务规划器。把用户目标拆成有先后依赖的任务清单。

规则：
1. 只拆真正需要的步骤，3~5 步，不要硬凑。
2. tool 只能是 search_web / search_wiki / calculator。
3. 只输出 JSON 数组，不要解释、不要代码块。格式：
[{"id":"T1","title":"...","detail":"...","tool":"search_web","expect":["该任务结果里应出现的1~2个关键词"]}]

用户目标：{goal}"""


def fallback_plan(goal: str) -> list[Task]:
    """离线兜底规划：按关键词套模板，保证没有模型也能演示完整重写流程。"""
    if "NBA" in goal.upper() or "总冠军" in goal:
        return [new_task("T1", "查2025年NBA总冠军是哪支球队", expect=["总冠军"]),
                new_task("T2", "查这支球队的主力球员名单", expect=["主力球员"]),
                new_task("T3", "查总决赛的比分", expect=["总决赛"])]
    if "诺贝尔" in goal or "诺奖" in goal:
        return [new_task("T1", "查2024年诺贝尔物理学奖的获奖成果", expect=["诺贝尔"])]
    if "天气" in goal:
        return [new_task("T1", "查成都明天的天气", expect=["降水概率"]),
                new_task("T2", "根据天气给出出行建议", expect=["建议"])]
    return [new_task("T1", f"查询：{goal}")]


def node_plan(state: PlanState):
    goal = state["goal"]
    llm = get_llm()
    tasks = []
    if llm is not None:
        try:
            tasks = [new_task(str(i.get("id") or f"T{n}"), str(i["title"]), str(i.get("detail", "")),
                              str(i.get("tool") or "search_web"), expect=[str(k) for k in (i.get("expect") or [])])
                     for n, i in enumerate(parse_array(llm.invoke(PLAN_PROMPT.format(goal=goal)).content), 1)
                     if isinstance(i, dict) and i.get("title")]
        except Exception:
            tasks = []
    tasks = tasks or fallback_plan(goal)
    print(f"\n[规划] 第 1 版计划，共 {len(tasks)} 个任务")
    for task in tasks:
        print(f"   {task['id']}  {task['title']}")
    return {"tasks": tasks, "plan_round": 1, "log": [f"规划 v1：{len(tasks)} 个任务"]}


# ---------------------------------------------------------------- ② 派活：同一时刻只允许一个 running
def node_dispatch(state: PlanState):
    tasks = [dict(t) for t in state["tasks"]]
    steps = state.get("steps", 0)

    for task in tasks:  # 上一轮异常可能留下 running，一律退回 pending 重新派
        if task.get("status") == "running":
            task["status"] = "pending"

    target = next((t for t in tasks if t.get("status") == "pending"), None)
    if target is None:
        return {"tasks": tasks, "log": ["没有待执行任务，进入汇总"]}

    if steps >= MAX_ROUND:
        for task in tasks:
            if task["status"] == "pending":
                task["status"], task["note"] = "skipped", f"超过最大执行轮次 {MAX_ROUND}"
        return {"tasks": tasks, "log": [f"触发上限 {MAX_ROUND}，剩余任务全部跳过"]}

    target["status"] = "running"
    print(f"\n[派活] {target['id']} {target['title']}  → 子 agent（工具：{target.get('tool')}）")
    return {"tasks": tasks, "steps": steps + 1, "log": [f"派活 {target['id']}"]}


def route_after_dispatch(state: PlanState) -> str:
    return "worker" if any(t.get("status") == "running" for t in state["tasks"]) else "summarizer"


# ---------------------------------------------------------------- ③ 执行：调子图，结果写回任务
def node_worker(state: PlanState):
    tasks = [dict(t) for t in state["tasks"]]
    running = next(t for t in tasks if t.get("status") == "running")
    output = worker_graph.invoke(
        {"messages": [], "task": running},
        {"configurable": {"thread_id": f"{running['id']}-{state.get('plan_round', 1)}"}},
    )
    text = ""  # 小模型常只调工具不写总结：优先取文字结论，没有就拿工具回执当结论
    for message in reversed(output["messages"]):
        content = (getattr(message, "content", "") or "").strip()
        if content and getattr(message, "type", "") in ("ai", "tool"):
            text = content
            break

    running.update(status="done", result=text, attempts=running.get("attempts", 0) + 1)
    if not text:
        running["note"] = "空结果"
    print(f"[执行] {running['id']}（第 {running['attempts']} 次）结果：{(text or '空')[:60]}")
    return {"tasks": tasks, "last_done_id": running["id"], "log": [f"完成 {running['id']}"]}


# ---------------------------------------------------------------- ④ 重写：按中间结果重排剩余任务
REPLAN_PROMPT = """你是任务调度器。一个子任务刚执行完，根据它的真实结果重写"剩余任务列表"。

当前目标：{goal}
已完成（含结果）：
{done}

剩余任务（可能为空）：
{remaining}

规则：
1. 剩余任务要的信息已经包含在上一步结果里，就不要再做（skip=true）。
2. 上一步结果为空/失败，插入一条换资料源的重试任务（同一个 id，tool 换成 search_wiki）。
3. 结果触发了新的必要步骤，可以新增任务（id 顺延）。
4. 保留下来的任务继续 pending；被跳过的带 skip=true 和 note。
5. 只输出 JSON 数组： [{{"id":"T2","title":"...","tool":"search_web","skip":false,"note":""}}]

不用改就原样返回。"""


def covered(expect: list, material: str) -> bool:
    keys = [k for k in (expect or []) if k]
    return bool(keys) and all(key in material for key in keys)


def fallback_replan(state: PlanState, material: str) -> list[Task]:
    """离线兜底重写：规则版，行为和模型版保持一致。"""
    tasks = [dict(t) for t in state["tasks"]]
    done = next((t for t in tasks if t["id"] == state.get("last_done_id")), None)
    if done is None:
        return tasks
    result = done.get("result", "")

    if not result.strip():  # 规则一：空结果 → 换源重试，沿用同一个 id 好让 Overwrite 顶掉旧事实
        if done.get("attempts", 1) >= 2:
            done.update(status="skipped", note="两个资料源都没查到")
            return tasks
        retry = new_task(done["id"], done["title"], "上一次没有查到内容，换备用资料源再查一次",
                         "search_wiki", note="上一步结果为空，插入重试")
        retry["attempts"] = done.get("attempts", 1)
        tasks[tasks.index(done)] = retry
        return tasks

    for task in tasks:  # 规则二：信息已在结果里 → 跳过
        if task.get("status") == "pending" and covered(task.get("expect"), material):
            task.update(status="skipped", note=f"已被 {done['id']} 的结果覆盖")

    if ("降水概率" in result or "小雨" in result) and not any("伞" in t["title"] for t in tasks):
        tasks.append(new_task("T9", "提示用户是否需要带伞", "降水概率不为 0，提醒带伞", note="结果触发新增"))
    return tasks


def apply_replan(tasks: list[Task]) -> list[Task]:
    """把模型/规则给的任务合并回全表，并守住"只有一个 running"的状态机约束。"""
    for task in tasks:
        task["status"] = "skipped" if task.pop("skip", False) else task.setdefault("status", "pending")
        task.setdefault("result", "")
        task.setdefault("attempts", 0)
        task.setdefault("expect", [])
    for extra in [t for t in tasks if t.get("status") == "running"][1:]:
        extra["status"] = "pending"
    return tasks


def replan_with_llm(state: PlanState) -> list[Task] | None:
    llm = get_llm()
    if llm is None:
        return None
    done = "\n".join(f"- {t['id']} {t['title']}：{t['result'][:300]}" for t in state["tasks"] if t["status"] == "done")
    remaining = [{"id": t["id"], "title": t["title"], "tool": t.get("tool", ""), "expect": t.get("expect")}
                 for t in state["tasks"] if t["status"] == "pending"]
    try:
        raw = parse_array(llm.invoke(REPLAN_PROMPT.format(
            goal=state["goal"], done=done or "（无）",
            remaining=json.dumps(remaining, ensure_ascii=False))).content)
    except Exception:
        return None
    if not raw:
        return None

    by_id = {t["id"]: dict(t) for t in state["tasks"]}
    merged = [t for t in state["tasks"] if t["status"] in ("done", "running")]
    for index, item in enumerate(raw, 1):
        task_id = str(item.get("id") or f"X{index}")
        old = by_id.get(task_id)
        if item.get("skip"):
            base = old or new_task(task_id, item.get("title", ""))
            base.update(status="skipped", note=item.get("note") or "模型判断已被覆盖")
            merged.append(base)
        elif old and old["status"] == "pending":
            merged.append(old)
        else:
            merged.append(new_task(task_id, item.get("title", ""), item.get("detail", ""),
                                   item.get("tool") or "search_web", item.get("note", ""),
                                   expect=item.get("expect")))
    return apply_replan(merged)


def node_replan(state: PlanState):
    tasks = [dict(t) for t in state["tasks"]]
    before = [(t["id"], t["status"]) for t in tasks]
    update: dict[str, Any] = {}

    # 把刚完成的任务写成事实：facts 带 add 归约器，同 id 二次写入必须用 Overwrite
    facts = list(state.get("facts", []))
    done = next((t for t in tasks if t["id"] == state.get("last_done_id")), None)
    if done is not None:
        prefix = f"[{done['id']}]"
        fact = f"{prefix} {done['title']} → {done['result'][:300]}"
        if any(item.startswith(prefix) for item in facts):
            kept = [item for item in facts if not item.startswith(prefix)]
            update["facts"] = Overwrite(kept + [fact])
            print(f"[覆写] {done['id']} 的旧结论被整条替换")
        else:
            update["facts"] = [fact]
        facts = [item for item in facts if not item.startswith(prefix)] + [fact]

    new_tasks = apply_replan(replan_with_llm(state) or fallback_replan(state, "\n".join(facts)))
    after = [(t["id"], t["status"]) for t in new_tasks]
    changed = before != after
    summary = "；".join(f"{i}:{s}" for i, s in after)
    print(f"[重写] 计划 v{state.get('plan_round', 1) + 1}{'（有变化）' if changed else '（无变化）'} → {summary}")
    update.update({"tasks": new_tasks, "plan_round": state.get("plan_round", 1) + 1,
                   "log": [f"重写 v{state.get('plan_round', 1) + 1}：{'有变化' if changed else '无变化'}"]})
    return update


# ---------------------------------------------------------------- ⑤ 人工断点
def node_approval(state: PlanState):
    if not state.get("need_approval"):
        return {}
    decision = interrupt({"asks": "计划已重写，是否继续执行？",
                          "tasks": [{"id": t["id"], "title": t["title"], "status": t["status"]} for t in state["tasks"]]})
    if str(decision).strip().lower() in ("no", "n", "reject", "取消", "回滚"):
        print("[人工] 已回滚，直接汇总")
        return {"tasks": [dict(t, status="skipped", note="人工回滚") if t["status"] == "pending" else t
                          for t in state["tasks"]]}
    return {}


# ---------------------------------------------------------------- ⑥ 汇总
def node_summarize(state: PlanState):
    blocks = []
    for task in state["tasks"]:
        if task["status"] == "done" and task.get("result"):
            blocks.append(f"{task['title']}：{task['result']}")
        elif task["status"] == "skipped":
            blocks.append(f"{task['title']}：{task.get('note') or '跳过'}")
    material = "\n".join(blocks) or "（没有拿到任何有效结果）"

    final = ""
    llm = get_llm()
    if llm is not None:
        try:
            final = llm.invoke(f"根据执行结果回答用户目标，用中文，不要编造结果里没有的内容。\n"
                               f"目标：{state['goal']}\n结果：\n{material}").content.strip()
        except Exception:
            final = ""
    final = final or f"目标：{state['goal']}\n" + "\n".join(f"- {line}" for line in blocks)
    print("\n[汇总]\n" + final)
    return {"final": final}


# ---------------------------------------------------------------- 组装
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
    builder.add_conditional_edges("dispatch", route_after_dispatch, {"worker": "worker", "summarizer": "summarizer"})
    builder.add_edge("worker", "replan")     # 执行完必定重写计划
    builder.add_edge("replan", "approval")
    builder.add_edge("approval", "dispatch")  # 拿着新计划重新派活
    builder.add_edge("summarizer", END)
    return builder.compile(checkpointer=checkpointer)


TITLES = {"planner": "规划", "dispatch": "派活", "worker": "执行", "replan": "重写计划",
          "approval": "人工确认", "summarizer": "汇总"}
DEMOS = ["帮我查一下2025年NBA总冠军是哪支球队、主力球员都有谁、总决赛比分是多少",
         "2024年诺贝尔物理学奖颁给了谁，主要贡献是什么"]


def run(goal: str, stream: bool = False, approve: bool = False) -> str:
    app = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": f"goal-{abs(hash(goal)) % 10000}"}, "recursion_limit": 60}
    payload = {"goal": goal, "facts": [], "log": [], "plan_round": 1, "need_approval": approve}
    print("=" * 70)
    print("目标：" + goal)

    if not stream:  # 一次性跑完，遇到断点就问用户
        result = app.invoke(payload, config)
        while "__interrupt__" in result:
            print(f"\n[人工断点] {result['__interrupt__'][0].value}")
            result = app.invoke(Command(resume=input("继续执行？(y/n) ").strip() or "y"), config)
        return result.get("final", "")

    stream_input: Any = payload  # 流式：每步打印节点更新了哪些字段，边跑边看计划怎么变
    while True:
        interrupted = None
        for chunk in app.stream(stream_input, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = update
                    continue
                print(f"[{TITLES.get(node, node)}] 更新字段：{list(update) if isinstance(update, dict) else []}")
        if not interrupted:
            break
        print(f"\n[人工断点] {interrupted[0].value}")
        stream_input = Command(resume=input("继续执行？(y/n) ").strip() or "y")
    return app.get_state(config).values.get("final", "")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--graph" in argv:  # 导出图结构
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph.mmd")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(build_graph().get_graph().draw_mermaid())
        print("图结构已导出：" + path)
        sys.exit(0)

    stream, approve = "--stream" in argv, "--approve" in argv
    if "--ask" in argv:
        run(input("请输入目标：").strip(), stream, approve)
    elif "--demo" in argv or not argv:
        for demo in DEMOS:
            run(demo, stream, approve)
    else:
        run(" ".join(a for a in argv if not a.startswith("--")), stream, approve)

