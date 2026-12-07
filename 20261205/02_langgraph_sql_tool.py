# -*- coding: utf-8 -*-

import json  # 导入 json：把上一轮问答序列化进提示词
import os  # 导入 os：读环境变量、拼库文件路径
import re  # 导入 re：解析模型输出、做各层正则校验
import sqlite3  # 导入 sqlite3：操作演示库
import sys  # 导入 sys：读命令行参数
from dataclasses import dataclass  # 导入 dataclass：定义外部注入的上下文
from typing import TypedDict  # 导入 TypedDict：声明 state 结构

from langgraph.checkpoint.memory import InMemorySaver  # 导入内存 checkpointer：同一 thread 多轮追问
from langgraph.graph import END, START, StateGraph  # 导入图组件：END/START 端点、StateGraph
from langgraph.runtime import Runtime  # 导入 Runtime：节点里读取外部注入的 context

try:  # 尝试加载 .env，没装 dotenv 也能跑
    from dotenv import load_dotenv  # 导入 load_dotenv

    load_dotenv()  # 读入环境变量
except ImportError:  # 没装 dotenv
    pass  # 静默跳过

MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")  # 模型名，可用 .env 覆盖
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")  # Ollama 地址，默认本机

ROW_LIMIT = 100          # 单次最多返回行数
MAX_SQL_RETRY = 2        # 校验不过 → 重新生成 SQL 的次数上限
MAX_RESULT_RETRY = 1     # 结果为空/报错 → 重新生成 SQL 的次数上限
QUERY_TIMEOUT = 10       # 秒

_LLM = None  # 模型缓存位
_LLM_OK = None  # 探活结果：None 未测 / True 可用 / False 不可用


def get_llm():  # 按需连本地 Ollama
    """按需连本地 Ollama；连不上就整体走离线兜底，保证流程一定能跑完。"""
    global _LLM, _LLM_OK  # 声明要改模块级变量
    if _LLM_OK is False:  # 上次已确认连不上
        return None  # 直接返回 None
    if _LLM is None:  # 还没创建实例
        try:  # 尝试导入并创建
            from langchain_ollama import ChatOllama  # 延迟导入

            _LLM = ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0)  # 建实例：temperature=0 让 SQL 更稳
        except Exception:  # 导入或创建失败
            _LLM_OK = False  # 标记不可用
            return None  # 返回 None
    if _LLM_OK is None:  # 第一次探活
        try:  # 尝试
            _LLM.invoke("ping")  # 发最小请求 ping
            _LLM_OK = True  # 标记可用
            print(f"[模型] 已连接 {MODEL} @ {BASE_URL}")  # 打印连上的模型
        except Exception as error:  # 连不上
            _LLM_OK = False  # 标记不可用
            print(f"[模型] 不可用（{type(error).__name__}），改用离线模板生成 SQL")  # 提示改走离线模板
            return None  # 返回 None
    return _LLM  # 返回实例


# ============================================================================
# 1. 数据源：默认建一个演示库；改成自己的库只传 --db
# ============================================================================

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sales_demo.db")  # 演示库路径：与脚本同目录


def build_demo_db(path: str = DB_PATH) -> None:  # 建演示库
    """建演示库：客户、商品、订单三张表，够演示 JOIN / GROUP BY / 条件筛选。"""
    connection = sqlite3.connect(path)  # 打开连接
    connection.executescript(  # 执行建表与灌数据脚本
        """
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS products;
        DROP TABLE IF EXISTS customers;

        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            level TEXT NOT NULL,
            phone TEXT
        );
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            order_date TEXT NOT NULL
        );

        INSERT INTO customers (id, name, city, level, phone) VALUES
            (1, '张伟', '成都', 'VIP', '13800000001'),
            (2, '李芳', '重庆', '普通', '13800000002'),
            (3, '王娜', '成都', '普通', '13800000003'),
            (4, '刘强', '西安', 'VIP', '13800000004'),
            (5, '陈静', '成都', '普通', '13800000005');

        INSERT INTO products (id, name, category, price) VALUES
            (1, '机械键盘', '数码', 399.0),
            (2, '显示器', '数码', 1299.0),
            (3, '人体工学椅', '家具', 1599.0),
            (4, '保温杯', '日用', 89.0);

        INSERT INTO orders (id, customer_id, product_id, quantity, amount, order_date) VALUES
            (1, 1, 1, 2, 798.0,  '2026-03-02'),
            (2, 1, 3, 1, 1599.0, '2026-03-05'),
            (3, 2, 4, 3, 267.0,  '2026-04-11'),
            (4, 3, 2, 1, 1299.0, '2026-04-18'),
            (5, 3, 1, 1, 399.0,  '2026-05-06'),
            (6, 4, 3, 2, 3198.0, '2026-05-20'),
            (7, 1, 4, 5, 445.0,  '2026-06-01'),
            (8, 5, 2, 1, 1299.0, '2026-06-15'),
            (9, 2, 1, 1, 399.0,  '2026-07-02'),
            (10, 5, 4, 2, 178.0, '2026-08-09');
        """
    )
    connection.commit()  # 提交事务
    connection.close()  # 关闭连接


def connect():  # 只读连接
    """只读连接：模型就算写出 UPDATE 也改不动库。"""
    if not os.path.exists(DB_PATH):  # 库不存在就退出
        raise SystemExit(f"库不存在：{DB_PATH}")  # 抛出提示
    connection = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=QUERY_TIMEOUT)  # mode=ro 只读打开，模型写 UPDATE 也改不动
    connection.row_factory = sqlite3.Row  # 按列名取值的行工厂
    return connection  # 返回连接


# 权限：guest 不能查明细（姓名/手机号），只能看聚合
ROLE_RULES = {  # 权限规则表
    "analyst": {"deny_columns": []},  # 分析师不限制字段
    "guest": {"deny_columns": ["name", "phone"]},  # 访客不能看姓名和手机号
}


# ============================================================================
# 2. 图状态与外部上下文
# ============================================================================

@dataclass  # 声明成数据类
class AppContext:  # 调用者身份
    """每次调用现传的调用者身份（不进 state，也不会被 checkpoint 落盘）。"""

    user_id: str = "anonymous"  # 用户 id，默认匿名
    role: str = "analyst"        # analyst / guest


def _ctx(runtime) -> AppContext:  # 取本次调用的 context
    """取出本次调用的 context；忘了传就给一个安全默认值，方便直接 invoke 调试。"""
    context = getattr(runtime, "context", None) if runtime is not None else None  # runtime 可能是 None，取 context 要防一手
    return context or AppContext()  # 没传就用默认身份


class SQLState(TypedDict, total=False):  # 图状态定义
    question: str  # 用户问题
    history: list             # 多轮：上一轮的问法与 SQL

    intent_ok: bool  # 意图校验是否通过
    reject_reason: str  # 拒绝原因

    schema_text: str  # 给模型看的表结构文本
    tables: list              # 表白名单（库里真实存在的表）
    columns_map: dict         # {表名: [字段名]}，第 5 层字段校验用

    sql: str  # 当前 SQL
    sql_ok: bool  # 校验是否通过
    sql_error: str  # 校验失败原因
    sql_retry: int  # SQL 重试次数

    plan: str                 # EXPLAIN 结果
    columns: list  # 结果列名
    rows: list  # 结果行
    row_count: int  # 行数
    exec_error: str  # 执行报错信息

    result_ok: bool  # 结果是否合格
    result_feedback: str  # 结果反馈，会回喂给生成节点
    result_retry: int  # 结果重试次数

    answer: str  # 最终回答
    trace: list               # 每一步做了什么，方便复盘的审计信息


def _log(state: SQLState, message: str) -> list:  # 把一条日志追加到 trace
    return [*(state.get("trace") or []), message]  # 返回新列表，不原地改 state


# ============================================================================
# 3. 节点
# ============================================================================

DANGER_WORDS = ["删除", "删掉", "清空", "更新", "修改", "插入", "新增", "建表", "删表",  # 危险词表：中文写操作
                "drop", "delete", "update", "insert", "truncate", "alter", "grant", "into outfile"]  # 续行：英文写操作关键字
SENSITIVE_WORDS = ["身份证", "密码", "手机号", "银行卡"]  # 敏感字段词表


def node_intent(state: SQLState, runtime: Runtime[AppContext]) -> SQLState:  # ① 意图/权限校验节点
    """① 意图/权限校验：只放行只读查询，敏感字段按角色卡住。"""
    question = (state.get("question") or "").strip()  # 取问题并去空白
    role = _ctx(runtime).role  # 从 context 取角色

    if not question:  # 空问题
        return {"intent_ok": False, "reject_reason": "问题为空", "trace": _log(state, "意图校验：空问题")}  # 直接拒绝

    lowered = question.lower()  # 转小写便于匹配
    hit = next((w for w in DANGER_WORDS if w in lowered), None)  # 找第一个命中的危险词
    if hit:  # 命中了
        return {"intent_ok": False, "reject_reason": f"包含写操作「{hit}」，本工具只读",  # 拒绝并说明原因
                "trace": _log(state, f"意图校验：拒绝写操作 {hit}")}  # 续行：写审计日志

    if role == "guest" and any(w in question for w in SENSITIVE_WORDS):  # 访客问了敏感字段
        return {"intent_ok": False, "reject_reason": "访客账号无权查询敏感字段",  # 拒绝：越权
                "trace": _log(state, "意图校验：访客越权")}  # 续行：写日志

    return {"intent_ok": True, "reject_reason": "", "trace": _log(state, "意图校验：通过")}  # 通过


def node_schema(state: SQLState, runtime: Runtime[AppContext]) -> SQLState:  # ② Schema 检索节点
    """② Schema 检索：读出真实表结构，按角色裁掉不该看的列。"""
    role = _ctx(runtime).role  # 从 context 取角色
    connection = connect()  # 开只读连接
    try:  # 保证连接最终关闭
        names = [row["name"] for row in connection.execute(  # 查所有业务表名
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]  # 排除 sqlite_ 内部表并按名排序
        deny = ROLE_RULES.get(role, {}).get("deny_columns", [])  # 取该角色要屏蔽的字段
        lines, tables, columns_map = [], [], {}  # 三个容器：展示文本、表名、字段全集
        for name in names:  # 逐表处理
            info = connection.execute(f"PRAGMA table_info('{name}')").fetchall()  # 读表结构
            columns = [c["name"] for c in info if c["name"] not in deny]  # 按角色裁掉禁止字段
            if not columns:  # 表被裁空了
                continue  # 跳过这张表
            sample = connection.execute(f"SELECT * FROM {name} LIMIT 2").fetchall()  # 取两行样例
            tables.append(name)  # 记下表名
            # columns_map 存真实全字段（第 5 层查"字段是否存在"要用），
            # schema_text 才是给模型看的、按角色裁剪过的版本
            columns_map[name] = [c["name"] for c in info]  # 字段全集入库
            lines.append(f"- {name}({', '.join(columns)})  样例：{[tuple(r)[:len(columns)] for r in sample]}")  # 拼一段"表名(字段) 样例"给模型看
    finally:  # 无论成功失败都执行
        connection.close()  # 关闭连接

    return {"tables": tables, "columns_map": columns_map, "schema_text": "\n".join(lines),  # 写回表名、字段全集与结构文本
            "trace": _log(state, f"Schema 检索：{len(tables)} 张表")}  # 续行：加一条日志


# --- SQL 生成 ---------------------------------------------------------------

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


def _rule_sql(state: SQLState) -> str:  # 离线兜底 SQL 模板
    """离线兜底：按问法套几个常见模板，保证没有大模型时流程也能跑通。"""
    q = state.get("question", "")  # 取问题
    city = next((c for c in ("成都", "重庆", "西安") if c in q), None)  # 识别问题里提到的城市
    if "订单" in q or "销售额" in q or "买的" in q or "买了" in q:  # 问订单或销售额
        if "城市" in q:  # 还问城市
            return ("SELECT c.city, COUNT(o.id) AS orders, ROUND(SUM(o.amount), 2) AS total "  # 按城市聚合
                    "FROM orders o JOIN customers c ON c.id = o.customer_id "  # 续行：JOIN 客户表
                    "GROUP BY c.city ORDER BY total DESC LIMIT 100")  # 续行：分组排序限行
        if "多少" in q or "几" in q:  # 问数量
            return "SELECT COUNT(*) AS total FROM orders"  # 直接 COUNT
        where = f" WHERE c.city = '{city}'" if city else ""  # 指定城市就加条件
        return ("SELECT o.id, c.name AS customer, o.amount, o.order_date "  # 查订单明细
                "FROM orders o JOIN customers c ON c.id = o.customer_id" + where +  # 续行：JOIN 取客户名
                " ORDER BY o.amount DESC LIMIT 5")  # 续行：拼接条件与排序
    if "姓名" in q or "手机号" in q:  # 访客问这个会被第 5 层字段权限拦下，正好演示权限校验
        return "SELECT id, name, phone FROM customers LIMIT 100"  # 故意查敏感字段
    if "客户" in q:  # 问客户
        where = f" WHERE city = '{city}'" if city else ""  # 城市条件
        return "SELECT id, city, level FROM customers" + where + " LIMIT 100"  # 只查非敏感字段
    if "商品" in q or "产品" in q:  # 问商品
        return "SELECT id, name, category, price FROM products LIMIT 100"  # 商品列表
    if "多少" in q:  # 问数量
        table = (state.get("tables") or ["orders"])[0]  # 取第一张表
        return f"SELECT COUNT(*) AS total FROM {table}"  # 对它 COUNT
    table = (state.get("tables") or ["orders"])[0]  # 取第一张表
    return f"SELECT * FROM {table} LIMIT 5"  # 会被第 4 层校验拦下，正好演示回环


def _clean_sql(text: str) -> str:  # 清洗模型输出：去代码块、只留 SELECT
    text = (text or "").strip()  # 去空白
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)  # 抓 Markdown 代码块
    if fence:  # 抓到了
        text = fence.group(1)  # 只取块内内容
    match = re.search(r"(?i)\b(select|with)\b.*", text, re.S)  # 从第一个 select/with 开始截
    if match:  # 找到了
        text = match.group(0)  # 截到结尾
    return text.split(";")[0].strip()  # 去掉分号后的内容


def node_generate(state: SQLState) -> SQLState:  # ③ SQL 生成节点
    """③ SQL 生成：问题 + 表结构 + 上一轮失败原因。"""
    retry = state.get("sql_retry", 0) + 1  # 重试次数加一
    feedback = state.get("sql_error") or state.get("result_feedback") or ""  # 把上一轮的失败原因找出来
    history = state.get("history") or []  # 取多轮历史
    facts = ""  # 附加信息先置空
    if history:  # 有历史
        facts += "上一轮问答：" + json.dumps(history[-1], ensure_ascii=False) + "\n"  # 把上一轮问答塞进提示词
    if feedback:  # 有失败原因
        facts += f"上一轮没通过，必须修正：{feedback}\n"  # 明确告诉模型必须改什么

    sql = ""  # SQL 先置空
    llm = get_llm()  # 拿模型
    if llm is not None:  # 模型可用
        try:  # 尝试生成
            sql = _clean_sql(llm.invoke(SQL_PROMPT.format(  # 调模型，模板填入结构、上限、附加信息
                schema=state["schema_text"], limit=ROW_LIMIT, facts=facts,  # 续行：结构、行数上限、附加信息
                question=state["question"])).content)  # 续行：问题
        except Exception:  # 调用失败
            sql = ""  # 当作没生成出来
    if not sql:  # 没生成出来
        sql = _rule_sql(state)  # 用规则模板兜底

    print(f"[③ SQL 生成] 第 {retry} 次：{sql}")  # 打印这一次的 SQL
    # 新一轮开始，把上一轮的执行结果和错误全部清掉，避免脏数据串场
    return {"sql": sql, "sql_retry": retry, "sql_error": "", "sql_ok": False,  # 写回 SQL 与计数，错误清空
            "result_feedback": "", "exec_error": "", "rows": [], "columns": [], "row_count": 0,  # 续行：结果字段全部清零
            "result_ok": False, "trace": _log(state, f"生成 SQL（第 {retry} 次）")}  # 续行：标记未校验并记日志


# --- 多层校验 ---------------------------------------------------------------

def _tables_in(sql: str) -> list:  # 抽取 SQL 里用到的表
    return list(dict.fromkeys(re.findall(r"\b(?:from|join)\s+([A-Za-z_]\w*)", sql, re.I)))  # 去重并保序


SQL_KEYWORDS = {  # SQL 关键字与内置函数白名单
    "select", "with", "from", "join", "left", "right", "inner", "outer", "full", "cross", "on",  # 关键字第一行
    "where", "group", "by", "order", "having", "limit", "offset", "as", "distinct", "and", "or",  # 第二行
    "not", "in", "like", "between", "is", "null", "case", "when", "then", "else", "end", "cast",  # 第三行
    "count", "sum", "avg", "min", "max", "round", "abs", "length", "lower", "upper", "substr",  # 聚合函数
    "desc", "asc", "union", "all", "exists", "true", "false", "coalesce", "ifnull", "strftime",  # 字符串与集合相关
    "date", "datetime", "total", "group_concat", "having", "over", "partition", "row_number",  # 窗口与分组相关
}


def _unknown_columns(sql: str, columns_map: dict, tables: list) -> list:  # 第 5 层：字段存在性校验
    """第 5 层：把 SQL 里出现的标识符跟真实字段对一遍，抓"模型编字段名"。

    别名（`AS x`、`表名 别名`）、表名、SQL 关键字都不算，避免误伤。
    """
    known = {c.lower() for cols in columns_map.values() for c in cols}  # 所有真实字段的小写集合
    aliases = {m.group(1).lower() for m in re.finditer(r"(?i)\bas\s+([A-Za-z_]\w*)", sql)}  # 所有 AS 别名
    table_aliases = set()  # 表别名集合先建空
    for match in re.finditer(r"(?i)\b(?:from|join)\s+([A-Za-z_]\w*)(?:\s+(?:as\s+)?([A-Za-z_]\w*))?", sql):  # 扫描 FROM/JOIN 后面的表与别名
        name = match.group(2)  # 取第二个分组，即别名
        if name and name.lower() not in SQL_KEYWORDS:  # 别名不是关键字才算
            table_aliases.add(name.lower())  # 收进表别名集合
    skip = known | aliases | table_aliases | {t.lower() for t in tables} | SQL_KEYWORDS  # 合并所有应该跳过的词
    unknown = [word for word in re.findall(r"[A-Za-z_]\w*", sql) if word.lower() not in skip]  # 剩下的标识符就是可疑字段
    return list(dict.fromkeys(unknown))  # 去重返回


def _ensure_limit(sql: str) -> str:  # 第 7 层：强制行数上限
    if re.search(r"\blimit\s+\d+", sql, re.I):  # 已经有 LIMIT
        return re.sub(r"\blimit\s+(\d+)",  # 改写 LIMIT 数值
                      lambda m: f"LIMIT {min(int(m.group(1)), ROW_LIMIT)}", sql, flags=re.I)  # 续行：收敛到上限
    return f"{sql}\nLIMIT {ROW_LIMIT}"  # 没有就补一个


def node_validate(state: SQLState, runtime: Runtime[AppContext]) -> SQLState:  # ④ 多层 SQL 校验节点
    """④ 多层 SQL 校验：7 层，从便宜到贵，不通过就把原因写回 state。"""
    sql = (state.get("sql") or "").strip()  # 取出 SQL
    body = sql.rstrip(";").strip()  # 去掉末尾分号
    tables = state.get("tables") or []  # 取表白名单
    allowed = {t.lower() for t in tables}  # 转小写集合
    role = _ctx(runtime).role  # 从 context 取角色

    def fail(reason: str) -> SQLState:  # 校验失败的统一出口
        print(f"[④ 校验] 不通过：{reason}")  # 打印原因
        return {"sql_ok": False, "sql_error": reason, "trace": _log(state, f"校验失败：{reason}")}  # 写回失败状态与原因

    if not body:  # 空 SQL
        return fail("没有生成 SQL")  # 直接失败

    # 第 1 层：结构（单语句、无注释、括号配平）
    if ";" in body:  # 第 1 层：多条语句
        return fail("只能是一条语句")  # 失败
    if "--" in body or "/*" in body:  # 第 1 层：不允许注释
        return fail("SQL 里不允许出现注释")  # 失败
    if body.count("(") != body.count(")"):  # 第 1 层：括号配平
        return fail("括号不配对")  # 失败

    # 第 2 层：语句类型
    if not re.match(r"(?i)^\s*(select|with)\b", body):  # 第 2 层：语句类型
        return fail("只能是 SELECT / WITH 查询")  # 失败

    # 第 3 层：危险关键字
    hit = next((w for w in DANGER_WORDS if re.search(rf"\b{re.escape(w)}\b", body, re.I)), None)  # 第 3 层：危险关键字
    if hit:  # 命中
        return fail(f"包含禁止的关键字 {hit}")  # 失败

    # 第 4 层：表白名单
    used = _tables_in(body)  # 第 4 层：表白名单
    if not used:  # 没识别出表
        return fail("没识别出查询的表")  # 失败
    illegal = [t for t in used if t.lower() not in allowed]  # 找出越权的表
    if illegal:  # 有
        return fail(f"用了未授权的表 {illegal}，可用：{sorted(allowed)}")  # 失败并列出可用表

    # 第 5 层：字段必须真实存在（模型最爱编字段名，早点拦下来）
    unknown = _unknown_columns(body, state.get("columns_map") or {}, tables)  # 第 5 层：字段是否存在
    if unknown:  # 有可疑字段
        available = {t: (state.get("columns_map") or {}).get(t, []) for t in tables}  # 准备可用字段提示
        return fail(f"用了不存在的字段 {unknown}，可用字段：{available}")  # 失败并给出可用字段

    # 第 6 层：字段权限（字段真实存在但当前角色不给看）
    if role == "guest":  # 第 6 层：字段权限
        deny = ROLE_RULES["guest"]["deny_columns"]  # 取访客禁止字段
        leaked = [c for c in deny if re.search(rf"\b{c}\b", body, re.I)]  # SQL 里泄露的字段
        if re.search(r"(?i)select\s+(distinct\s+)?\*", body) or leaked:  # 出现 SELECT * 或泄露字段
            return fail(f"访客只能看聚合结果，不能查字段 {leaked or '*'}；"  # 失败并提示改聚合
                        f"可改为 COUNT/SUM 之类的聚合，或去掉 {deny}")  # 续行：说明可以去掉哪些字段

    # 第 7 层：强制行数上限
    sql = _ensure_limit(body)  # 第 7 层：补 LIMIT
    print(f"[④ 校验] 通过 7 层检查 → {sql.replace(chr(10), ' ')}")  # 打印通过信息
    return {"sql": sql, "sql_ok": True, "sql_error": "", "trace": _log(state, "7 层校验通过")}  # 写回通过状态


# --- 执行与结果校验 ---------------------------------------------------------

def node_execute(state: SQLState) -> SQLState:  # ⑤ EXPLAIN 预演 + 真正执行
    """⑤ EXPLAIN 预演 + 真正执行；预演顺带兜住真语法错误。"""
    sql = state.get("sql", "")  # 取 SQL
    try:  # 尝试执行
        connection = connect()  # 开只读连接
        try:  # 保证关闭
            plan_rows = connection.execute("EXPLAIN QUERY PLAN " + sql).fetchall()  # 先跑 EXPLAIN QUERY PLAN
            plan = " | ".join(str(tuple(r)) for r in plan_rows)[:300]  # 把执行计划压成一行文本
            cursor = connection.execute(sql)  # 再真跑一次
            columns = [d[0] for d in (cursor.description or [])]  # 取列名
            rows = [list(r) for r in cursor.fetchmany(ROW_LIMIT)]  # 最多取 100 行
        finally:  # 无论如何
            connection.close()  # 关闭连接
        print(f"[⑤ 执行] 返回 {len(rows)} 行，列：{columns}")  # 打印行数与列名
        return {"plan": plan, "columns": columns, "rows": rows, "row_count": len(rows),  # 写回计划、列、行、行数
                "exec_error": "", "trace": _log(state, f"EXPLAIN + 执行，{len(rows)} 行")}  # 续行：清空错误并记日志
    except Exception as error:  # 执行抛异常
        print(f"[⑤ 执行] 报错：{error}")  # 打印错误
        return {"plan": "", "columns": [], "rows": [], "row_count": 0,  # 写回空结果
                "exec_error": str(error), "trace": _log(state, f"执行报错：{error}")}  # 续行：错误信息与日志


def node_check_result(state: SQLState) -> SQLState:  # ⑥ 结果校验节点
    """⑥ 结果校验：报错 / 空结果 / 假空（全表扫）都打回重写 SQL。"""
    if state.get("exec_error"):  # 执行报错
        return {"result_ok": False, "result_retry": state.get("result_retry", 0) + 1,  # 标记不合格，结果重试加一
                "result_feedback": f"上一条 SQL 执行报错：{state['exec_error']}",  # 把错误作为反馈
                "trace": _log(state, "结果校验：执行失败")}  # 续行：日志

    rows, columns = state.get("rows") or [], state.get("columns") or []  # 取结果行列
    if not columns:  # 没有列
        return {"result_ok": False, "result_retry": state.get("result_retry", 0) + 1,  # 标记不合格
                "result_feedback": "SQL 没有返回任何列，结构可能有问题",  # 续行：反馈
                "trace": _log(state, "结果校验：无列")}  # 续行：日志
    if not rows:  # 结果为空
        return {"result_ok": False, "result_retry": state.get("result_retry", 0) + 1,  # 标记不合格
                "result_feedback": "查询结果为空，可能条件过严或字段选错，请放宽条件或换聚合口径",  # 续行：反馈原因
                "trace": _log(state, "结果校验：空结果")}  # 续行：日志
    if len(rows) >= ROW_LIMIT:  # 触达行数上限
        return {"result_ok": False, "result_retry": state.get("result_retry", 0) + 1,  # 标记不合格
                "result_feedback": f"结果触达 {ROW_LIMIT} 行上限，疑似全表扫描，请加过滤或聚合",  # 续行：提示疑似全表扫
                "trace": _log(state, "结果校验：疑似全表扫描")}  # 续行：日志

    print("[⑥ 结果校验] 正常")  # 打印正常
    return {"result_ok": True, "result_feedback": "", "trace": _log(state, "结果校验：正常")}  # 写回合格状态


# --- 回答与拒绝 -------------------------------------------------------------

def _table(columns: list, rows: list, limit: int = 5) -> str:  # 把结果渲染成 Markdown 表格
    head = "| " + " | ".join(columns) + " |"  # 表头
    split = "| " + " | ".join("---" for _ in columns) + " |"  # 分隔行
    body = ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in rows[:limit]]  # 数据行，最多 5 行
    return "\n".join([head, split, *body])  # 拼起来返回


def node_answer(state: SQLState) -> SQLState:  # ⑦ 自然语言回答节点
    """⑦ 自然语言回答：结果转人话 + 明细表 + 可复盘的 SQL。"""
    columns, rows = state.get("columns") or [], state.get("rows") or []  # 取结果行列
    sql = state.get("sql", "")  # 取 SQL
    question = state.get("question", "")  # 取问题

    if len(rows) == 1 and len(columns) == 1:  # 单行单列
        core = f"查询结果是 **{rows[0][0]}**。"  # 直接给数值
    elif len(rows) == 1:  # 单行多列
        core = "查询结果：" + "，".join(f"{c} = {v}" for c, v in zip(columns, rows[0])) + "。"  # 逐列拼成一句话
    else:  # 多行
        core = f"共查到 **{len(rows)}** 行，列：{'、'.join(columns)}。"  # 给行数与列名

    body = _table(columns, rows)  # 渲染表格
    if len(rows) > 5:  # 超过 5 行
        body += f"\n\n（仅展示前 5 行，共 {len(rows)} 行）"  # 加一句仅展示前 5 行
    answer = core + "\n\n" + body  # 结论加表格

    llm = get_llm()  # 拿模型
    if llm is not None:  # 模型可用
        try:  # 尝试润色
            summary = llm.invoke(  # 调模型总结
                f"用户问：{question}\nSQL 结果：列={columns}，前5行={rows[:5]}，共{len(rows)}行。\n"  # 提示词第一段：问题与结果摘要
                "请用一两句中文总结结论，不要编造数字。"  # 第二段：不要编造数字
            ).content.strip()  # 取回答
            if summary and not re.match(r"(?i)^\s*(select|with)\b", summary):  # 回答不是 SQL 才采用
                answer = summary + "\n\n" + body  # 用润色结果替换结论
        except Exception:  # 调用失败
            pass  # 忽略，保留模板结论

    answer += f"\n\n<details><summary>查看执行 SQL</summary>\n\n```sql\n{sql}\n```\n</details>"  # 末尾附一段可折叠的 SQL
    print("\n[⑦ 回答]\n" + answer.split("<details>")[0].strip())  # 打印回答正文

    history = [*(state.get("history") or []),  # 更新多轮历史，只留最近 5 条
               {"question": question, "sql": sql, "answer": core}][-5:]  # 续行：拼上新的一条
    return {"answer": answer, "history": history, "trace": _log(state, "生成回答")}  # 写回回答与历史


def node_reject(state: SQLState) -> SQLState:  # 拒绝节点
    """拒绝节点：说清楚为什么没查成，别装作查到了。"""
    reason = state.get("reject_reason") or state.get("sql_error") or state.get("result_feedback") or "查询未完成"  # 依次取拒绝原因
    detail = f"\n\n最后一次 SQL：\n```sql\n{state.get('sql', '')}\n```" if state.get("sql") else ""  # 有 SQL 就附上最后一次 SQL
    answer = f"暂时无法完成这个查询：{reason}{detail}"  # 拼出拒绝文案
    print("\n[拒绝] " + reason)  # 打印原因
    return {"answer": answer, "trace": _log(state, f"拒绝：{reason}")}  # 写回回答


# ============================================================================
# 4. 路由
# ============================================================================

def route_after_intent(state: SQLState) -> str:  # 路由：意图校验之后
    return "schema" if state.get("intent_ok") else "reject"  # 通过去 schema，否则去 reject


def route_after_validate(state: SQLState) -> str:  # 路由：校验之后
    if state.get("sql_ok"):  # 校验通过
        return "execute"  # 去执行
    return "generate" if state.get("sql_retry", 0) <= MAX_SQL_RETRY else "reject"  # 否则看次数，没超就回生成


def route_after_check(state: SQLState) -> str:  # 路由：结果校验之后
    if state.get("result_ok"):  # 结果合格
        return "answer"  # 去回答
    return "generate" if state.get("result_retry", 0) <= MAX_RESULT_RETRY else "reject"  # 否则看次数，没超就回生成


# ============================================================================
# 5. 组装
# ============================================================================

def build_graph(checkpointer=None):  # 建图函数
    builder = StateGraph(SQLState, context_schema=AppContext)  # 创建图，并声明 context 结构
    builder.add_node("intent", node_intent)  # 注册意图节点
    builder.add_node("schema", node_schema)  # 注册 Schema 节点
    builder.add_node("generate", node_generate)  # 注册生成节点
    builder.add_node("validate", node_validate)  # 注册校验节点
    builder.add_node("execute", node_execute)  # 注册执行节点
    builder.add_node("check_result", node_check_result)  # 注册结果校验节点
    builder.add_node("answer", node_answer)  # 注册回答节点
    builder.add_node("reject", node_reject)  # 注册拒绝节点

    builder.add_edge(START, "intent")  # 起点接意图
    builder.add_conditional_edges("intent", route_after_intent, {"schema": "schema", "reject": "reject"})  # 意图后条件路由
    builder.add_edge("schema", "generate")  # Schema 接生成
    builder.add_edge("generate", "validate")  # 生成接校验
    builder.add_conditional_edges("validate", route_after_validate,  # 校验后条件路由
                                  {"execute": "execute", "generate": "generate", "reject": "reject"})  # 去处：执行 / 重新生成 / 拒绝
    builder.add_edge("execute", "check_result")  # 执行接结果校验
    builder.add_conditional_edges("check_result", route_after_check,  # 结果校验后条件路由
                                  {"answer": "answer", "generate": "generate", "reject": "reject"})  # 同样几个去处
    builder.add_edge("answer", END)  # 回答接终点
    builder.add_edge("reject", END)  # 拒绝接终点
    return builder.compile(checkpointer=checkpointer)  # 编译并返回


def ask(question: str, role: str = "analyst", thread_id: str = "default", app=None,  # 对外入口 ask()
        user_id: str = "u001") -> str:  # 续行：user_id 参数
    app = app or build_graph(InMemorySaver())  # 没传图就新建一个带 checkpointer 的
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}  # 线程配置与递归上限
    state = app.invoke(  # 调用图
        {"question": question, "sql_retry": 0, "result_retry": 0},  # 输入只放问题与两个计数
        config,  # 续行：配置
        context=AppContext(user_id=user_id, role=role),   # 身份不进 state
    )  # 结束调用
    return state.get("answer", "")  # 返回回答


DEMOS = [  # 内置演示问题与角色
    ("orders 表里一共有多少条订单？", "analyst"),  # 问题一：总数
    ("按城市统计每个城市的订单总额，从高到低排", "analyst"),  # 问题二：按城市聚合
    ("查一下成都的客户都有哪些", "guest"),  # 问题三：访客查客户
    ("列出所有客户的姓名和所在城市", "guest"),   # 演示：字段级权限拦截 → 重试用完 → 拒绝
    ("把 orders 表的数据全部删掉", "analyst"),   # 演示：意图校验直接拒绝
]

if __name__ == "__main__":  # 脚本入口
    argv = sys.argv[1:]  # 取命令行参数
    if "--db" in argv:  # 指定了库
        DB_PATH = argv[argv.index("--db") + 1]  # 用指定的库
    elif not os.path.exists(DB_PATH):  # 没指定且库不存在
        build_demo_db()  # 建演示库

    if "--graph" in argv:  # 导出图结构
        app = build_graph()  # 建图
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_sql.mmd")  # 输出路径
        with open(path, "w", encoding="utf-8") as handle:  # 打开文件
            handle.write(app.get_graph().draw_mermaid())  # 写入 Mermaid
        print("图结构已导出：" + path)  # 打印路径
        sys.exit(0)  # 退出

    app = build_graph(InMemorySaver())  # 建带 checkpointer 的图

    if "--ask" in argv:  # 交互模式
        print("SQL 查询工具（输入 q 退出）")  # 提示语
        while True:  # 循环读问题
            text = input("\n你的问题：").strip()  # 读输入
            if text.lower() in ("q", "quit", "exit"):  # 输入 q 就退出
                break  # 跳出循环
            print("\n" + ask(text, app=app, thread_id="cli"))  # 打印回答
    else:  # 否则跑内置 demo
        for question, role in DEMOS:  # 逐条跑
            print("\n" + "=" * 70)  # 打印分隔线
            print(f"问题：{question}（角色：{role}）")  # 打印问题与角色
            ask(question, role=role, app=app, thread_id=f"demo-{question[:6]}")  # 调用并打印结果
