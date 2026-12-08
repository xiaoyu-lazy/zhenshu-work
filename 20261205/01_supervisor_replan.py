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
    """按需连本地 Ollama；连不上返回 None，全流程退回规则兜底。"""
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
    if _LLM_OK is None:  # 只探活一次，避免每步都白等超时
        try:
            _LLM.invoke("ping")
            _LLM_OK = True
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")
        except Exception as error:
            _LLM_OK = False
            print(f"[模型] 不可用（{type(error).__name__}），走离线兜底")
            return None
    return _LLM

# ---------------------------------------------------------------- 子 agent 的工具：DOCS 主源、WIKI 备用源
DOCS = {
    "nba": "2025年NBA总冠军是俄克拉荷马城雷霆队，总决赛4-3击败印第安纳步行者，抢七103-91拿下队史首冠。"
           "主力球员：谢伊·吉尔杰斯-亚历山大（总决赛MVP）、杰伦·威廉姆斯、切特·霍姆格伦、卢·多尔特。",
    "天气": "成都明天多云转小雨，16~22℃，降水概率70%，东北风2级。",
}
WIKI = {"诺贝尔": "2024年诺贝尔物理学奖授予John Hopfield与Geoffrey Hinton，表彰其在人工神经网络方面的奠基性发现。"}

@tool
def search_web(query: str) -> str:
    """联网检索资料，查不到返回空字符串。"""
    return "\n".join(v for k, v in DOCS.items() if k.lower() in query.lower())

@tool
def search_wiki(query: str) -> str:
    """备用检索源，search_web 查不到时换这个源再试。"""
    return "\n".join(v for k, v in WIKI.items() if k in query)

@tool
def calculator(expression: str) -> str:
    """四则运算，例如 3*4+1。"""
    if not re.fullmatch(r"[\d\s+\-*/().]+", expression):
        return "只支持四则运算"
    return str(eval(expression, {"__builtins__": {}}, {}))

TOOLS = [search_web, search_wiki, calculator]
TOOL_MAP = {t.name: t for t in TOOLS}

# ---------------------------------------------------------------- 子图：一次只干一个任务
class WorkerState(MessagesState, total=False):
    task: dict  # 主 agent 派下来的那一条任务

def worker_node(state: WorkerState):
    """只给模型派单里指定的那个工具，保证"换源重试"真的换源；没模型就直接跑该工具。"""
    task = state.get("task") or {}
    fn = TOOL_MAP.get(task.get("tool") or "search_web", search_web)
    model = get_llm()
    if model is not None:
        system = SystemMessage(content=f"你是执行专员，只做派给你的这件事，必须调用 {fn.name} 工具，"
                                       "参数用任务里的关键词，不许编造，最后用一两句给结论。")
        human = HumanMessage(content=f"任务：{task.get('title', '')}\n要求：{task.get('detail', '')}")
        return {"messages": [model.bind_tools([fn]).invoke([system, human])]}
    return {"messages": [AIMessage(content=str(fn.invoke({next(iter(fn.args), "query"): task.get("title", "")})).strip())]}

def worker_route(state: WorkerState):
    """有 tool_calls 就进工具节点（最多两轮），拿到工具回执后交回 agent 出结论。"""
    messages = state["messages"]
    last = messages[-1] if messages else None
    if getattr(last, "tool_calls", None) and sum(1 for m in messages if getattr(m, "type", "") == "tool") < 2:
        return "tools"
    return "agent" if getattr(last, "type", "") == "tool" else END

def build_worker():
    """子图：START → agent ⇄ tools → END，子图独立，主图只把它当一个节点用。"""
    g = StateGraph(WorkerState)
    g.add_node("agent", worker_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", worker_route, {"tools": "tools", "agent": "agent", END: END})
    g.add_edge("tools", "agent")
    return g.compile()

WORKER = build_worker()

# ---------------------------------------------------------------- 主图状态
class Task(TypedDict, total=False):
    id: str
    title: str
    tool: str
    status: str  # pending / running / done / skipped
    result: str
    expect: list  # 验收关键词，全部出现就算这活已被别的步骤覆盖
    tries: int

class PlanState(TypedDict, total=False):
    goal: str
    tasks: list[Task]  # 不挂归约器 → 返回新列表就是"整体重写"
    facts: Annotated[list[str], operator.add]  # 挂了 add，要顶掉旧结论只能用 Overwrite
    plan_round: int
    steps: int
    last_done: str
    approve: bool
    final: str

def task(tid: str, title: str, tool_name: str = "search_web", expect: list | None = None) -> Task:
    return {"id": tid, "title": title, "tool": tool_name, "status": "pending",
            "result": "", "expect": list(expect or []), "tries": 0}

def json_array(text: str) -> list:
    """从模型输出里抠出 JSON 数组，抠失败就返回空列表走兜底。"""
    match = re.search(r"\[.*\]", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []

# ---------------------------------------------------------------- ① 规划
PLAN_PROMPT = """把目标拆成有先后依赖的任务清单，3~5 步，tool 只能是 search_web / search_wiki / calculator。
只输出 JSON 数组，不要解释：[{"id":"T1","title":"...","tool":"search_web","expect":["结果里应出现的关键词"]}]

目标：{goal}"""

def rule_plan(goal: str) -> list[Task]:
    """没有模型时的固定拆解，保证离线也能演示两条路径。"""
    if "nba" in goal.lower() or "总冠军" in goal:
        return [task("T1", "查2025年NBA总冠军是哪支球队", expect=["总冠军"]),
                task("T2", "查这支球队的主力球员名单", expect=["主力球员"]),
                task("T3", "查总决赛的比分", expect=["总决赛"])]
    if "诺贝尔" in goal:
        return [task("T1", "查2024年诺贝尔物理学奖的获奖成果", expect=["诺贝尔"])]
    if "天气" in goal:
        return [task("T1", "查成都明天的天气", expect=["降水概率"])]
    return [task("T1", f"查询：{goal}")]

def node_plan(state: PlanState):
    """第一版计划：优先模型拆分，失败就用规则拆分。"""
    tasks, model = [], get_llm()
    if model is not None:
        try:
            items = json_array(model.invoke(PLAN_PROMPT.format(goal=state["goal"])).content)
            tasks = [task(str(i.get("id") or f"T{n}"), str(i["title"]), str(i.get("tool") or "search_web"),
                          i.get("expect")) for n, i in enumerate(items, 1) if isinstance(i, dict) and i.get("title")]
        except Exception:
            tasks = []
    tasks = tasks or rule_plan(state["goal"])
    print("\n[规划] 第 1 版：" + " / ".join(f"{t['id']}{t['title']}" for t in tasks))
    return {"tasks": tasks, "plan_round": 1}

# ---------------------------------------------------------------- ② 派活：同时只允许一个 running
def node_dispatch(state: PlanState):
    """挑第一条 pending 置为 running，其余保持 pending。"""
    tasks, steps = [dict(t) for t in state["tasks"]], state.get("steps", 0)
    for t in tasks:  # 上一轮异常留下的 running 退回 pending
        t["status"] = "pending" if t.get("status") == "running" else t["status"]
    target = next((t for t in tasks if t["status"] == "pending"), None)
    if target is None:
        return {"tasks": tasks}
    if steps >= MAX_ROUND:  # 熔断：剩下的全部跳过
        for t in tasks:
            t["status"] = "skipped" if t["status"] == "pending" else t["status"]
        print(f"[派活] 已达上限 {MAX_ROUND} 轮，剩余任务标记跳过")
        return {"tasks": tasks}
    target["status"] = "running"
    print(f"\n[派活] {target['id']} {target['title']} → {target['tool']}")
    return {"tasks": tasks, "steps": steps + 1}

# ---------------------------------------------------------------- ③ 执行
def node_worker(state: PlanState):
    """调子图干活，把子图的最终结论写回这一条任务。"""
    tasks = [dict(t) for t in state["tasks"]]
    running = next(t for t in tasks if t["status"] == "running")
    out = WORKER.invoke({"messages": [], "task": running},
                        {"configurable": {"thread_id": f"{running['id']}-{state.get('plan_round', 1)}"}})
    text = ""
    for message in reversed(out["messages"]):  # 优先取文字结论，没有就拿工具回执当结论
        content = (getattr(message, "content", "") or "").strip()
        if content and getattr(message, "type", "") in ("ai", "tool"):
            text = content
            break
    running.update(status="done", result=text, tries=running.get("tries", 0) + 1)
    print(f"[执行] {running['id']} 第{running['tries']}次 → {(text or '空')[:50]}")
    return {"tasks": tasks, "last_done": running["id"]}

# ---------------------------------------------------------------- ④ 重写：按中间结果改剩余任务
REPLAN_PROMPT = """一个子任务刚跑完，请重写"剩余任务列表"。
目标：{goal}
已完成：{done}
剩余：{remaining}
规则：信息已被上一步结果覆盖的标 skip=true；上一步结果为空则插入同 id 的重试任务（tool 换 search_wiki）；
结果触发新步骤可新增（id 顺延）。只输出 JSON 数组：[{{"id":"T2","title":"...","tool":"search_web","skip":false}}]"""

def covered(expect: list, material: str) -> bool:
    """任务期望的关键词是否已经全在已有结论里。"""
    keys = [k for k in (expect or []) if k]
    return bool(keys) and all(k in material for k in keys)

def rule_replan(state: PlanState, material: str) -> list[Task]:
    """规则重写：空结果换源重试；被覆盖的跳过；命中关键词则追加新任务。"""
    tasks = [dict(t) for t in state["tasks"]]
    done = next((t for t in tasks if t["id"] == state.get("last_done")), None)
    if done is None:
        return tasks
    if not done["result"].strip():
        if done.get("tries", 1) >= 2:
            done["status"] = "skipped"
            return tasks
        retry = task(done["id"], done["title"], "search_wiki")  # 同 id，方便 Overwrite 顶掉旧事实
        retry["tries"] = done.get("tries", 1)
        tasks[tasks.index(done)] = retry
        return tasks
    for t in tasks:
        if t["status"] == "pending" and covered(t.get("expect"), material):
            t.update(status="skipped", expect=[f"已被 {done['id']} 覆盖"])
    if ("降水概率" in done["result"] or "小雨" in done["result"]) and not any("伞" in t["title"] for t in tasks):
        tasks.append(task("T9", "提示用户是否需要带伞"))
    return tasks

def llm_replan(state: PlanState) -> list[Task] | None:
    """模型重写：看着"已完成 + 剩余"出新计划，解析失败返回 None 走规则。"""
    model = get_llm()
    if model is None:
        return None
    done = "\n".join(f"- {t['id']} {t['title']}：{t['result'][:200]}" for t in state["tasks"] if t["status"] == "done")
    pending = [{"id": t["id"], "title": t["title"], "tool": t["tool"], "expect": t.get("expect")}
               for t in state["tasks"] if t["status"] == "pending"]
    try:
        raw = json_array(model.invoke(REPLAN_PROMPT.format(goal=state["goal"], done=done or "（无）",
                                                           remaining=json.dumps(pending, ensure_ascii=False))).content)
    except Exception:
        return None
    if not raw:
        return None
    old = {t["id"]: t for t in state["tasks"]}
    merged = [t for t in state["tasks"] if t["status"] in ("done", "running")]  # 已完成的必须原样保留
    for item in raw:
        tid = str(item.get("id") or f"X{len(merged)}")
        if item.get("skip"):
            merged.append({**old.get(tid, task(tid, item.get("title", ""))), "status": "skipped"})
        elif tid in old and old[tid]["status"] == "pending":
            merged.append(old[tid])
        else:
            merged.append(task(tid, item.get("title", ""), item.get("tool") or "search_web", item.get("expect")))
    return merged

def node_replan(state: PlanState):
    """每执行一步都重写：先写事实（同 id 二次写入用 Overwrite），再重排剩余任务。"""
    before = [(t["id"], t["status"]) for t in state["tasks"]]
    update: dict[str, Any] = {}
    done = next((t for t in state["tasks"] if t["id"] == state.get("last_done")), None)
    facts = list(state.get("facts", []))
    if done is not None:
        prefix = f"[{done['id']}]"
        fact = f"{prefix} {done['title']} → {done['result'][:200]}"
        if any(f.startswith(prefix) for f in facts):  # 同一任务第二次落库：必须 Overwrite，否则旧结论一起留下
            update["facts"] = Overwrite([f for f in facts if not f.startswith(prefix)] + [fact])
            print(f"[覆写] {done['id']} 旧结论整条替换")
        else:
            update["facts"] = [fact]
        facts = [f for f in facts if not f.startswith(prefix)] + [fact]

    tasks = llm_replan(state) or rule_replan(state, "\n".join(facts))
    for t in tasks:  # 补齐字段，并守住"同时只有一个 running"
        t.setdefault("status", "pending")
        t.setdefault("result", "")
        t.setdefault("tries", 0)
    for extra in [t for t in tasks if t["status"] == "running"][1:]:
        extra["status"] = "pending"
    after = [(t["id"], t["status"]) for t in tasks]
    print(f"[重写] v{state.get('plan_round', 1) + 1}{'（有变化）' if after != before else '（无变化）'} → "
          + "；".join(f"{i}:{s}" for i, s in after))
    update.update({"tasks": tasks, "plan_round": state.get("plan_round", 1) + 1})
    return update

# ---------------------------------------------------------------- ⑤ 人工断点
def node_approve(state: PlanState):
    """加 --approve 才生效：计划重写后停下等人工点头，拒绝则剩余任务全部跳过。"""
    if not state.get("approve"):
        return {}
    answer = interrupt({"asks": "计划已重写，继续吗？",
                        "tasks": [{k: t[k] for k in ("id", "title", "status")} for t in state["tasks"]]})
    if str(answer).strip().lower() in ("no", "n", "reject", "取消", "回滚"):
        return {"tasks": [dict(t, status="skipped") if t["status"] == "pending" else t for t in state["tasks"]]}
    return {}

# ---------------------------------------------------------------- ⑥ 汇总
def node_summary(state: PlanState):
    """把已完成/跳过的结论汇总成最终回答。"""
    lines = [f"{t['title']}：{t['result'] if t['status'] == 'done' else (t.get('expect') or ['跳过'])[-1]}"
             for t in state["tasks"] if t["status"] in ("done", "skipped")]
    material = "\n".join(lines) or "（没拿到有效结果）"
    final, model = "", get_llm()
    if model is not None:
        try:
            final = model.invoke(f"据结果回答目标，中文，不要编造。\n目标：{state['goal']}\n结果：\n{material}").content.strip()
        except Exception:
            final = ""
    final = final or f"目标：{state['goal']}\n" + "\n".join(f"- {x}" for x in lines)
    print("\n[汇总]\n" + final)
    return {"final": final}

# ---------------------------------------------------------------- 组装与命令行
def build_graph(checkpointer=None):
    """planner → dispatch → worker → replan → approve → dispatch… → summary。"""
    g = StateGraph(PlanState)
    for name, node in [("planner", node_plan), ("dispatch", node_dispatch), ("worker", node_worker),
                       ("replan", node_replan), ("approve", node_approve), ("summary", node_summary)]:
        g.add_node(name, node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "dispatch")
    g.add_conditional_edges("dispatch",
                            lambda s: "worker" if any(t["status"] == "running" for t in s["tasks"]) else "summary",
                            {"worker": "worker", "summary": "summary"})
    g.add_edge("worker", "replan")  # 每执行一步必定重写
    g.add_edge("replan", "approve")
    g.add_edge("approve", "dispatch")  # 拿新计划重新派活
    g.add_edge("summary", END)
    return g.compile(checkpointer=checkpointer)

DEMOS = ["帮我查一下2025年NBA总冠军是哪支球队、主力球员都有谁、总决赛比分是多少",
         "2024年诺贝尔物理学奖颁给了谁，主要贡献是什么"]

def run(goal: str, approve: bool = False) -> str:
    """跑一个目标：建图 → 执行 → 遇到断点就问人。"""
    app = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": f"goal-{abs(hash(goal)) % 10000}"}, "recursion_limit": 60}
    print("=" * 60 + f"\n目标：{goal}")
    result = app.invoke({"goal": goal, "facts": [], "plan_round": 1, "approve": approve}, config)
    while "__interrupt__" in result:
        print(f"\n[断点] {result['__interrupt__'][0].value}")
        result = app.invoke(Command(resume=input("继续？(y/n) ").strip() or "y"), config)
    return result.get("final", "")

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--graph" in args:  # 只导出 mermaid 图结构
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph.mmd")
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(build_graph().get_graph().draw_mermaid())
        print("图结构已导出：" + path)
    else:
        goals = [input("请输入目标：").strip()] if "--ask" in args else DEMOS
        for goal in [g for g in goals if g]:
            run(goal, "--approve" in args)
