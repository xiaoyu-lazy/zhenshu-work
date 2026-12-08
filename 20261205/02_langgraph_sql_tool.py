# -*- coding: utf-8 -*-

import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

try:  # 有 .env 就加载，没装 python-dotenv 也能跑
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sales_demo.db")
ROW_LIMIT = 100       # 单次最多返回行数
MAX_SQL_RETRY = 2     # 校验不通过 → 重新生成 SQL 的次数
MAX_RESULT_RETRY = 1  # 结果为空 / 报错 → 重新生成 SQL 的次数

_LLM, _LLM_OK = None, None


def get_llm():
    """按需连本地 Ollama；连不上返回 None，改用离线模板生成 SQL。"""
    global _LLM, _LLM_OK
    if _LLM_OK is False:
        return None
    if _LLM is None:
        try:
            from langchain_ollama import ChatOllama

            _LLM = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0)
        except Exception:
            _LLM_OK = False
            return None
    if _LLM_OK is None:
        try:
            _LLM.invoke("ping")
            _LLM_OK = True
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")
        except Exception as error:
            _LLM_OK = False
            print(f"[模型] 不可用（{type(error).__name__}），改用离线模板生成 SQL")
            return None
    return _LLM


# ---------------------------------------------------------------- 数据源
DEMO_SQL = """
DROP TABLE IF EXISTS orders;  DROP TABLE IF EXISTS products;  DROP TABLE IF EXISTS customers;
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL,
                        level TEXT NOT NULL, phone TEXT);
CREATE TABLE products  (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, price REAL NOT NULL);
CREATE TABLE orders    (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, product_id INTEGER NOT NULL,
                        quantity INTEGER NOT NULL, amount REAL NOT NULL, order_date TEXT NOT NULL);
INSERT INTO customers VALUES (1,'张伟','成都','VIP','13800000001'),(2,'李芳','重庆','普通','13800000002'),
                             (3,'王娜','成都','普通','13800000003'),(4,'刘强','西安','VIP','13800000004'),
                             (5,'陈静','成都','普通','13800000005');
INSERT INTO products VALUES (1,'机械键盘','数码',399.0),(2,'显示器','数码',1299.0),
                            (3,'人体工学椅','家具',1599.0),(4,'保温杯','日用',89.0);
INSERT INTO orders VALUES (1,1,1,2,798.0,'2026-03-02'),(2,1,3,1,1599.0,'2026-03-05'),
                          (3,2,4,3,267.0,'2026-04-11'),(4,3,2,1,1299.0,'2026-04-18'),
                          (5,3,1,1,399.0,'2026-05-06'),(6,4,3,2,3198.0,'2026-05-20'),
                          (7,1,4,5,445.0,'2026-06-01'),(8,5,2,1,1299.0,'2026-06-15'),
                          (9,2,1,1,399.0,'2026-07-02'),(10,5,4,2,178.0,'2026-08-09');
"""


def build_demo_db(path: str = DB_PATH) -> None:
    """建演示库：客户 / 商品 / 订单三张表，够演示 JOIN、GROUP BY、条件筛选。"""
    with sqlite3.connect(path) as connection:
        connection.executescript(DEMO_SQL)


def connect():
    """只读连接：模型就算写出 UPDATE 也改不动库。"""
    if not os.path.exists(DB_PATH):
        raise SystemExit(f"库不存在：{DB_PATH}")
    connection = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


ROLE_RULES = {"analyst": [], "guest": ["name", "phone"]}  # 访客不能看姓名、手机号等明细字段


# ---------------------------------------------------------------- 状态与外部身份
@dataclass
class AppContext:
    """调用者身份：每次调用现传，不进 state，也不会被 checkpoint 落盘。"""
    user_id: str = "anonymous"
    role: str = "analyst"  # analyst / guest


def ctx(runtime) -> AppContext:
    return (getattr(runtime, "context", None) if runtime is not None else None) or AppContext()


class SQLState(TypedDict, total=False):
    question: str
    history: list          # 多轮：上一轮的问法与 SQL
    intent_ok: bool
    reject_reason: str
    schema_text: str       # 给模型看的表结构（已按角色裁剪）
    tables: list           # 表白名单
    columns_map: dict      # 真实全字段，第 5 层字段校验用
    sql: str
    sql_ok: bool
    sql_error: str
    sql_retry: int
    plan: str
    columns: list
    rows: list
    exec_error: str
    result_ok: bool
    result_feedback: str
    result_retry: int
    answer: str
    trace: list


def log(state: SQLState, message: str) -> list:
    return [*(state.get("trace") or []), message]


# ---------------------------------------------------------------- ① 意图 / 权限
DANGER_WORDS = ["删除", "删掉", "清空", "更新", "修改", "插入", "新增", "建表", "删表",
                "drop", "delete", "update", "insert", "truncate", "alter", "grant", "into outfile"]
SENSITIVE_WORDS = ["身份证", "密码", "手机号", "银行卡"]


def node_intent(state: SQLState, runtime: Runtime[AppContext]):
    """① 只放行只读查询；写操作、访客查敏感字段当场拦下。"""
    question = (state.get("question") or "").strip()
    role = ctx(runtime).role
    if not question:
        return {"intent_ok": False, "reject_reason": "问题为空", "trace": log(state, "意图校验：空问题")}

    hit = next((w for w in DANGER_WORDS if w in question.lower()), None)
    if hit:
        return {"intent_ok": False, "reject_reason": f"包含写操作「{hit}」，本工具只读",
                "trace": log(state, f"意图校验：拒绝写操作 {hit}")}
    if role == "guest" and any(w in question for w in SENSITIVE_WORDS):
        return {"intent_ok": False, "reject_reason": "访客账号无权查询敏感字段",
                "trace": log(state, "意图校验：访客越权")}
    return {"intent_ok": True, "reject_reason": "", "trace": log(state, "意图校验：通过")}


# ---------------------------------------------------------------- ② Schema 检索
def node_schema(state: SQLState, runtime: Runtime[AppContext]):
    """② 读出真实表结构，按角色裁掉不该看的列。"""
    deny = ROLE_RULES.get(ctx(runtime).role, [])
    connection = connect()
    try:
        names = [r["name"] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        lines, tables, columns_map = [], [], {}
        for name in names:
            info = connection.execute(f"PRAGMA table_info('{name}')").fetchall()
            columns = [c["name"] for c in info if c["name"] not in deny]
            if not columns:
                continue
            sample = [tuple(r)[:len(columns)] for r in connection.execute(f"SELECT * FROM {name} LIMIT 2")]
            tables.append(name)
            columns_map[name] = [c["name"] for c in info]  # 全字段：给字段校验用
            lines.append(f"- {name}({', '.join(columns)})  样例：{sample}")  # 裁剪版：给模型看
    finally:
        connection.close()
    return {"tables": tables, "columns_map": columns_map, "schema_text": "\n".join(lines),
            "trace": log(state, f"Schema 检索：{len(tables)} 张表")}


# ---------------------------------------------------------------- ③ SQL 生成
SQL_PROMPT = """你是 SQLite 数据分析师。根据表结构把用户问题写成一条只读查询。

表结构：
{schema}

约束：
1. 只能 SELECT（可用 WITH），只能查上面列出的表和字段。
2. 不要 SELECT *，把字段写出来。
3. 除非用户要求全部，否则加 LIMIT {limit}。
4. 只输出 SQL 本身，不要解释，不要 Markdown 代码块。

{facts}
问题：{question}"""


def rule_sql(state: SQLState) -> str:
    """离线兜底：按问法套常见模板，保证没有模型也能跑通全流程。"""
    q = state.get("question", "")
    city = next((c for c in ("成都", "重庆", "西安") if c in q), None)
    where = f" WHERE c.city = '{city}'" if city else ""
    if any(w in q for w in ("订单", "销售额", "买的", "买了")):
        if "城市" in q:
            return ("SELECT c.city, COUNT(o.id) AS orders, ROUND(SUM(o.amount), 2) AS total "
                    "FROM orders o JOIN customers c ON c.id = o.customer_id "
                    "GROUP BY c.city ORDER BY total DESC LIMIT 100")
        if "多少" in q or "几" in q:
            return "SELECT COUNT(*) AS total FROM orders"
        return ("SELECT o.id, c.name AS customer, o.amount, o.order_date FROM orders o "
                f"JOIN customers c ON c.id = o.customer_id{where} ORDER BY o.amount DESC LIMIT 5")
    if "姓名" in q or "手机号" in q:  # 访客问这个会被第 6 层拦下，正好演示字段权限
        return "SELECT id, name, phone FROM customers LIMIT 100"
    if "客户" in q:
        return "SELECT id, city, level FROM customers" + (f" WHERE city = '{city}'" if city else "") + " LIMIT 100"
    if "商品" in q or "产品" in q:
        return "SELECT id, name, category, price FROM products LIMIT 100"
    table = (state.get("tables") or ["orders"])[0]
    return f"SELECT COUNT(*) AS total FROM {table}" if "多少" in q else f"SELECT * FROM {table} LIMIT 5"


def clean_sql(text: str) -> str:
    text = (text or "").strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)  # 去掉 Markdown 代码块
    if fence:
        text = fence.group(1)
    match = re.search(r"(?i)\b(select|with)\b.*", text, re.S)
    return (match.group(0) if match else text).split(";")[0].strip()


def node_generate(state: SQLState):
    """③ 生成 SQL：问题 + 表结构 + 上一轮失败原因。"""
    retry = state.get("sql_retry", 0) + 1
    facts = ""
    if state.get("history"):
        facts += "上一轮问答：" + json.dumps(state["history"][-1], ensure_ascii=False) + "\n"
    feedback = state.get("sql_error") or state.get("result_feedback") or ""
    if feedback:
        facts += f"上一轮没通过，必须修正：{feedback}\n"

    sql, llm = "", get_llm()
    if llm is not None:
        try:
            sql = clean_sql(llm.invoke(SQL_PROMPT.format(schema=state["schema_text"], limit=ROW_LIMIT,
                                                         facts=facts, question=state["question"])).content)
        except Exception:
            sql = ""
    sql = sql or rule_sql(state)
    print(f"[③ SQL 生成] 第 {retry} 次：{sql}")
    # 新一轮开始，把上一轮的执行结果和错误清干净，避免脏数据串场
    return {"sql": sql, "sql_retry": retry, "sql_error": "", "sql_ok": False, "result_feedback": "",
            "exec_error": "", "rows": [], "columns": [], "result_ok": False,
            "trace": log(state, f"生成 SQL（第 {retry} 次）")}


# ---------------------------------------------------------------- ④ 七层校验
SQL_KEYWORDS = {
    "select", "with", "from", "join", "left", "right", "inner", "outer", "full", "cross", "on", "where",
    "group", "by", "order", "having", "limit", "offset", "as", "distinct", "and", "or", "not", "in",
    "like", "between", "is", "null", "case", "when", "then", "else", "end", "cast", "desc", "asc",
    "union", "all", "exists", "true", "false", "over", "partition", "count", "sum", "avg", "min", "max",
    "round", "abs", "length", "lower", "upper", "substr", "coalesce", "ifnull", "strftime", "date",
    "datetime", "total", "group_concat", "row_number",
}


def tables_in(sql: str) -> list:
    return list(dict.fromkeys(re.findall(r"\b(?:from|join)\s+([A-Za-z_]\w*)", sql, re.I)))


def unknown_columns(sql: str, columns_map: dict, tables: list) -> list:
    """把 SQL 里的标识符和真实字段对一遍，抓"模型编字段名"；别名、表名、关键字都跳过。"""
    skip = {c.lower() for cols in columns_map.values() for c in cols}
    skip |= {m.group(1).lower() for m in re.finditer(r"(?i)\bas\s+([A-Za-z_]\w*)", sql)}
    skip |= {m.group(2).lower() for m in re.finditer(
        r"(?i)\b(?:from|join)\s+([A-Za-z_]\w*)(?:\s+(?:as\s+)?([A-Za-z_]\w*))?", sql)
        if m.group(2) and m.group(2).lower() not in SQL_KEYWORDS}
    skip |= {t.lower() for t in tables} | SQL_KEYWORDS
    return list(dict.fromkeys(w for w in re.findall(r"[A-Za-z_]\w*", sql) if w.lower() not in skip))


def ensure_limit(sql: str) -> str:
    if re.search(r"\blimit\s+\d+", sql, re.I):
        return re.sub(r"\blimit\s+(\d+)", lambda m: f"LIMIT {min(int(m.group(1)), ROW_LIMIT)}", sql, flags=re.I)
    return f"{sql}\nLIMIT {ROW_LIMIT}"


def node_validate(state: SQLState, runtime: Runtime[AppContext]):
    """④ 七层校验，从便宜到贵：结构 / 类型 / 危险词 / 表白名单 / 字段存在 / 字段权限 / LIMIT。"""
    body = (state.get("sql") or "").strip().rstrip(";").strip()
    tables = state.get("tables") or []
    allowed = {t.lower() for t in tables}
    role = ctx(runtime).role

    def fail(reason: str):
        print(f"[④ 校验] 不通过：{reason}")
        return {"sql_ok": False, "sql_error": reason, "trace": log(state, f"校验失败：{reason}")}

    if not body:
        return fail("没有生成 SQL")
    # 1 结构：单语句、无注释、括号配平
    if ";" in body or "--" in body or "/*" in body:
        return fail("只能是一条语句，且不允许注释")
    if body.count("(") != body.count(")"):
        return fail("括号不配对")
    # 2 语句类型
    if not re.match(r"(?i)^\s*(select|with)\b", body):
        return fail("只能是 SELECT / WITH 查询")
    # 3 危险关键字
    hit = next((w for w in DANGER_WORDS if re.search(rf"\b{re.escape(w)}\b", body, re.I)), None)
    if hit:
        return fail(f"包含禁止的关键字 {hit}")
    # 4 表白名单
    used = tables_in(body)
    if not used:
        return fail("没识别出查询的表")
    illegal = [t for t in used if t.lower() not in allowed]
    if illegal:
        return fail(f"用了未授权的表 {illegal}，可用：{sorted(allowed)}")
    # 5 字段存在性
    unknown = unknown_columns(body, state.get("columns_map") or {}, tables)
    if unknown:
        return fail(f"用了不存在的字段 {unknown}，可用字段：{ {t: (state.get('columns_map') or {}).get(t) for t in tables} }")
    # 6 字段权限：真实存在但当前角色不给看
    if role == "guest":
        leaked = [c for c in ROLE_RULES["guest"] if re.search(rf"\b{c}\b", body, re.I)]
        if re.search(r"(?i)select\s+(distinct\s+)?\*", body) or leaked:
            return fail(f"访客只能看聚合结果，不能查字段 {leaked or '*'}；可改成 COUNT/SUM 之类的聚合")
    # 7 强制行数上限
    sql = ensure_limit(body)
    print(f"[④ 校验] 通过 7 层检查 → {sql.replace(chr(10), ' ')}")
    return {"sql": sql, "sql_ok": True, "sql_error": "", "trace": log(state, "7 层校验通过")}


# ---------------------------------------------------------------- ⑤ 执行
def node_execute(state: SQLState):
    """⑤ EXPLAIN 预演 + 真正执行；预演顺带兜住真语法错误。"""
    sql = state.get("sql", "")
    try:
        connection = connect()
        try:
            plan = " | ".join(str(tuple(r)) for r in connection.execute("EXPLAIN QUERY PLAN " + sql))[:300]
            cursor = connection.execute(sql)
            columns = [d[0] for d in (cursor.description or [])]
            rows = [list(r) for r in cursor.fetchmany(ROW_LIMIT)]
        finally:
            connection.close()
        print(f"[⑤ 执行] 返回 {len(rows)} 行，列：{columns}")
        return {"plan": plan, "columns": columns, "rows": rows, "exec_error": "",
                "trace": log(state, f"EXPLAIN + 执行，{len(rows)} 行")}
    except Exception as error:
        print(f"[⑤ 执行] 报错：{error}")
        return {"plan": "", "columns": [], "rows": [], "exec_error": str(error),
                "trace": log(state, f"执行报错：{error}")}


# ---------------------------------------------------------------- ⑥ 结果校验
def node_check_result(state: SQLState):
    """⑥ 报错 / 空结果 / 假空（全表扫）都打回重写 SQL。"""
    retry = state.get("result_retry", 0) + 1

    def bad(reason: str):
        return {"result_ok": False, "result_retry": retry, "result_feedback": reason,
                "trace": log(state, f"结果校验：{reason}")}

    if state.get("exec_error"):
        return bad(f"上一条 SQL 执行报错：{state['exec_error']}")
    rows, columns = state.get("rows") or [], state.get("columns") or []
    if not columns:
        return bad("SQL 没有返回任何列，结构可能有问题")
    if not rows:
        return bad("查询结果为空，可能条件过严或字段选错，请放宽条件或换聚合口径")
    if len(rows) >= ROW_LIMIT:
        return bad(f"结果触达 {ROW_LIMIT} 行上限，疑似全表扫描，请加过滤或聚合")
    print("[⑥ 结果校验] 正常")
    return {"result_ok": True, "result_feedback": "", "trace": log(state, "结果校验：正常")}


# ---------------------------------------------------------------- ⑦ 回答 / 拒绝
def render_table(columns: list, rows: list, limit: int = 5) -> str:
    head = "| " + " | ".join(columns) + " |"
    split = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in rows[:limit]]
    return "\n".join([head, split, *body])


def node_answer(state: SQLState):
    """⑦ 结果转人话 + 明细表 + 可复盘的 SQL。"""
    columns, rows = state.get("columns") or [], state.get("rows") or []
    sql, question = state.get("sql", ""), state.get("question", "")
    if len(rows) == 1 and len(columns) == 1:
        core = f"查询结果是 **{rows[0][0]}**。"
    elif len(rows) == 1:
        core = "查询结果：" + "，".join(f"{c} = {v}" for c, v in zip(columns, rows[0])) + "。"
    else:
        core = f"共查到 **{len(rows)}** 行，列：{'、'.join(columns)}。"

    body = render_table(columns, rows)
    if len(rows) > 5:
        body += f"\n\n（仅展示前 5 行，共 {len(rows)} 行）"
    answer = core + "\n\n" + body

    llm = get_llm()
    if llm is not None:
        try:
            summary = llm.invoke(f"用户问：{question}\nSQL 结果：列={columns}，前5行={rows[:5]}，共{len(rows)}行。\n"
                                 "请用一两句中文总结结论，不要编造数字。").content.strip()
            if summary and not re.match(r"(?i)^\s*(select|with)\b", summary):
                answer = summary + "\n\n" + body
        except Exception:
            pass

    answer += f"\n\n<details><summary>查看执行 SQL</summary>\n\n```sql\n{sql}\n```\n</details>"
    print("\n[⑦ 回答]\n" + answer.split("<details>")[0].strip())
    history = [*(state.get("history") or []), {"question": question, "sql": sql, "answer": core}][-5:]
    return {"answer": answer, "history": history, "trace": log(state, "生成回答")}


def node_reject(state: SQLState):
    """拒绝节点：说清为什么没查成，不装作查到了。"""
    reason = (state.get("reject_reason") or state.get("sql_error")
              or state.get("result_feedback") or "查询未完成")
    detail = f"\n\n最后一次 SQL：\n```sql\n{state.get('sql', '')}\n```" if state.get("sql") else ""
    print("\n[拒绝] " + reason)
    return {"answer": f"暂时无法完成这个查询：{reason}{detail}", "trace": log(state, f"拒绝：{reason}")}


# ---------------------------------------------------------------- 组装
def build_graph(checkpointer=None):
    builder = StateGraph(SQLState, context_schema=AppContext)  # 身份走 context，不进 state
    for name, node in [("intent", node_intent), ("schema", node_schema), ("generate", node_generate),
                       ("validate", node_validate), ("execute", node_execute),
                       ("check_result", node_check_result), ("answer", node_answer), ("reject", node_reject)]:
        builder.add_node(name, node)

    builder.add_edge(START, "intent")
    builder.add_conditional_edges("intent", lambda s: "schema" if s.get("intent_ok") else "reject",
                                  {"schema": "schema", "reject": "reject"})
    builder.add_edge("schema", "generate")
    builder.add_edge("generate", "validate")
    # 校验不过：次数没用完就回去重新生成，用完就拒绝
    builder.add_conditional_edges("validate",
                                  lambda s: "execute" if s.get("sql_ok")
                                  else ("generate" if s.get("sql_retry", 0) <= MAX_SQL_RETRY else "reject"),
                                  {"execute": "execute", "generate": "generate", "reject": "reject"})
    builder.add_edge("execute", "check_result")
    builder.add_conditional_edges("check_result",
                                  lambda s: "answer" if s.get("result_ok")
                                  else ("generate" if s.get("result_retry", 0) <= MAX_RESULT_RETRY else "reject"),
                                  {"answer": "answer", "generate": "generate", "reject": "reject"})
    builder.add_edge("answer", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer)


def ask(question: str, role: str = "analyst", thread_id: str = "default", app=None) -> str:
    """对外入口：同一 thread_id 就是同一场多轮对话。"""
    app = app or build_graph(InMemorySaver())
    state = app.invoke(
        {"question": question, "sql_retry": 0, "result_retry": 0},
        {"configurable": {"thread_id": thread_id}, "recursion_limit": 50},
        context=AppContext(role=role),
    )
    return state.get("answer", "")


DEMOS = [
    ("orders 表里一共有多少条订单？", "analyst"),
    ("按城市统计每个城市的订单总额，从高到低排", "analyst"),
    ("查一下成都的客户都有哪些", "guest"),
    ("列出所有客户的姓名和所在城市", "guest"),   # 字段级权限拦截 → 重试用完 → 拒绝
    ("把 orders 表的数据全部删掉", "analyst"),   # 意图校验直接拒绝
]


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--db" in argv:
        DB_PATH = argv[argv.index("--db") + 1]
    elif not os.path.exists(DB_PATH):
        build_demo_db()

    if "--graph" in argv:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_sql.mmd")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(build_graph().get_graph().draw_mermaid())
        print("图结构已导出：" + path)
        sys.exit(0)

    app = build_graph(InMemorySaver())
    if "--ask" in argv:
        print("SQL 查询工具（输入 q 退出）")
        while True:
            text = input("\n你的问题：").strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            print("\n" + ask(text, app=app, thread_id="cli"))
    else:
        for question, role in DEMOS:
            print("\n" + "=" * 70)
            print(f"问题：{question}（角色：{role}）")
            ask(question, role=role, app=app, thread_id=f"demo-{question[:6]}")

