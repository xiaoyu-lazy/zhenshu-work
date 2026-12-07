# 20261205 作业：主从架构加计划重写 + LangGraph SQL 查询工具

本次两份作业都落在同一目录，各自单文件、可独立运行，没装大模型也能跑（内置离线兜底），装上 Ollama 就自动切到模型版。

| 文件 | 对应作业 | 说明 |
| --- | --- | --- |
| `01_supervisor_replan.py` | 作业一 | 主从架构 + 任务状态机 + 计划重写（Replan）/ 状态覆写（Overwrite） |
| `02_langgraph_sql_tool.py` | 作业二 | 按课件第 10 节流程图复现的 SQL 查询工具（八节点 + 两条回环） |
| `graph.mmd` / `graph_sql.mmd` | — | 两张图的 Mermaid 结构，可用 `--graph` 重新导出 |
| `操作流程.md` | — | 环境准备、每条命令怎么跑、需要输入什么、预期看到什么 |
| `sales_demo.db` | 作业二 | 首次运行自动生成的演示库（客户 / 商品 / 订单） |

```bash
pip install -r requirements.txt

python 01_supervisor_replan.py            # 跑两个内置目标
python 01_supervisor_replan.py --ask      # 自己输入目标
python 01_supervisor_replan.py --stream   # 流式看每个节点的增量
python 01_supervisor_replan.py --approve  # 每次重写计划都停下来等人工确认

python 02_langgraph_sql_tool.py           # 建演示库 + 跑 5 个内置问题
python 02_langgraph_sql_tool.py --ask     # 交互提问（同一 thread 多轮）
python 02_langgraph_sql_tool.py --db D:\data\my.db   # 查自己的 SQLite 库
```

---

## 作业一：主从 + 重写/覆写

### 老师要求的三件事

1. 主 agent 用大模型**拆任务**，子 agent 按任务列表**顺序执行**（不是并行，任务之间有粘连）。
2. 任务要带**状态**：未执行 / 正在执行 / 已完成，且**同一时刻只允许一个正在执行**。
3. 每执行完一步，主 agent 要根据**中间结果重写剩余计划**——能跳过的跳过、该合并的合并、缺的补上。

### 图结构

```
START → planner → dispatch ─(有 running 任务)→ worker（子图）→ replan → approval → dispatch
                      └──────(没有待办)──────→ summarizer → END
```

- `planner`：主 agent 拆第一版计划（JSON），模型不可用时按关键词套模板。
- `dispatch`：挑出第一个 `pending` 置为 `running`，顺手把残留的 `running` 退回（守住"只有一个正在执行"）。
- `worker`：真正编译出来的**子图**（`agent → ToolNode → agent` 循环），按任务指定的工具干活，最多调 2 次工具就收口。
- `replan`：本作业的核心。拿"刚完成的结果 + 已有事实 + 剩余任务"，重写整张任务表。
- `approval`：`interrupt()` 人工断点，`--approve` 时启用，回滚则把剩余任务全部标 `skipped`。
- `summarizer`：把所有结果汇总成一段人话。

### 重写和覆写不是一回事

| 机制 | 落点 | 做法 |
| --- | --- | --- |
| **重写 Replan** | `tasks` 通道 | 不挂归约器，节点返回整表 → 天然整表替换，计划随时改版（v1→v2→v3） |
| **覆写 Overwrite** | `facts` 通道 | 挂了 `operator.add` 只能追加；同一任务重试后旧结论作废，必须 `Overwrite(新列表)` 才能把旧事实顶掉 |

如果只重写不复写，state 里会同时留着"第一次查不到"和"第二次查到了"两条事实，汇总时模型就会精神分裂——这是作业里最容易漏的一处。

### 实际跑出来的效果（`--demo` 第 1 个目标）

```
[规划] v1：T1 查冠军球队 / T2 查主力球员 / T3 查比分
[派活] T1 → search_web → 结果里已包含冠军、主力球员、比分
[重写] v2（有变化） → T1:done；T2:skipped；T3:skipped   ← 一次搜索把三步的信息都带回来了
[汇总] 直接给完整答案，后面两步不再执行
```

第 2 个目标演示反向情况：

```
[执行] T1 → 空结果
[重写] v2 → 插入同 id 的换源重试任务（search_web → search_wiki）
[执行] T1（第 2 次）→ 查到
[覆写] T1 的旧结论被整条替换
```

一件任务要不要重试、要不要跳过，都是 replan 节点读结果现算的，planner 从头到尾没规定"一共几步"。

---

## 作业二：LangGraph SQL 查询工具

按课件流程图复现，八个节点：

```
用户问题 → ①意图/权限校验 ─拒绝→ 拒绝 → END
              └→ ②Schema 检索 → ③SQL 生成 ←──────────┐
                     └→ ④多层 SQL 校验 ──不通过───────┤
                           └→ ⑤EXPLAIN+执行 → ⑥结果校验 ┘(空/报错)
                                  └→ ⑦自然语言回答 → END
```

### 多层校验写了 7 层（从便宜到贵）

1. 结构：单语句、无注释、括号配平；
2. 语句类型：只允许 `SELECT` / `WITH`；
3. 危险关键字：insert / update / delete / drop / truncate / alter …；
4. 表白名单：只能查 `sqlite_master` 里真实存在、且按角色可见的表；
5. 字段存在性：把 SQL 里的标识符和 `PRAGMA table_info` 的真实字段对一遍，抓"模型编字段名"（`AS 别名`、表别名、关键字都不算，不会误伤）；
6. 字段级权限：`guest` 不能查 `name` / `phone`，也不许 `SELECT *`；
7. 强制行数上限：没写 LIMIT 补 100，写大了收敛到 100。

第 5 层和第 6 层要分开看：一个管"这个字段库里到底有没有"，一个管"有但不给你看"。字段权限拦下来时会顺带说清可用字段，模型下一次重试才知道往哪改。

语法对不对不在正则里硬猜，交给 ⑤ 的 `EXPLAIN QUERY PLAN` 预演兜底——真语法错误在那里抛，走"结果校验 → 重新生成"的回环。

### 身份走 context，不进 state

调用者身份放在 `AppContext(user_id, role)` 里，建图时 `StateGraph(SQLState, context_schema=AppContext)`，节点用 `Runtime[AppContext]` 取：

```python
app.invoke({"question": q}, config, context=AppContext(user_id="u001", role="guest"))
```

`state` 只留"这次会话查到了什么"。state 会被 checkpointer 落盘、还要跨轮复用，权限这类每次调用才确定的东西放进去既冗余也容易串。

### 两道重试闸门

- `sql_retry`：校验不过，带着**失败原因**回 SQL 生成，最多 3 次；
- `result_retry`：执行报错 / 结果为空 / 疑似全表扫描，退回重写 SQL，最多 2 次；
- 双双超限就进拒绝节点，说清原因 + 附上最后一次 SQL，不装作查到了。

数据库连接用 `mode=ro` 只读打开，模型就算写出 `UPDATE` 也改不坏库。

### 实跑结果（模型版）

| 问题 | 结果 |
| --- | --- |
| orders 表里一共有多少条订单？ | `COUNT(*)` → 10，一句话回答 |
| 按城市统计订单总额，从高到低 | 模型自己写出 JOIN + GROUP BY，成都 6017 / 西安 3198 / 重庆 666 |
| 查一下成都的客户（guest） | 只返回 id / city / level，姓名手机号在 Schema 层就被裁掉 |
| 列出所有客户的姓名和城市（guest） | 第 6 层拦 3 次 → 超限拒绝："访客只能看聚合结果…" |
| 把 orders 表全部删掉 | ① 意图校验直接拒绝 |

---

## 跟课件的对应关系

| 课上讲的 | 本项目里的落点 |
| --- | --- |
| 子图、ToolNode | 作业一的 worker 子图（`agent → tools → agent`） |
| 条件边 / 分发 | `dispatch`、`route_after_validate`、`route_after_check` |
| checkpointer 按 thread_id 存 state | 两个文件都编译时挂 `InMemorySaver`，同一 thread 可续跑 |
| `stream_mode="message" / "value" / "updates"` | 作业一 `--stream` 用 `updates` 看每个节点的增量 |
| 人工断点（`interrupt` / `Command(resume=…)`） | 作业一 `approval` 节点，`--approve` 启用 |
| store / context 传 user_id | 作业二已落地 `context_schema=AppContext` + `Runtime` 注入，身份不进 state |

---

## 参考过的同学作业（github.xlsx 全量 34 条，重点 12/5–12/6）

我把表里 34 条地址逐个查了一遍（GitHub API 取 pushed_at + 最近提交，codeload 拉包看代码）。12/5–12/6 有提交的 10 个人：

| 同学 | 仓库 / 目录 | 实际交了什么 |
| --- | --- | --- |
| 黄鑫 | `-` / `20261205` | `1205-zuoye1.py` 用 `langgraph.types.Overwrite` 覆写子图累积的 `cart`；`1205-zuoye2.py` 八节点 + 四层校验，`MAX_RETRY=3` |
| 姜赫曈 | `work_2026` / `2026_1206` | `langgraph_sql.py` 六层校验 + `open_checkpointer()`；同目录 `main_sub.py` 是 **0 字节**，主从这块没交 |
| 刘志阳 | `lzy` / `1206` | `02.py` 七节点 + SQLAlchemy/MySQL，`retry_count` 单一计数，权限用 `with_structured_output` |
| 王双 | `daily-codes` / `20261206` | `main1.py` 主从 + **自定义 reducer** 做"后值覆盖前值"；`main2.py` 七节点极简版 |
| 周利 | `third_stage` / `20261204` | `sql_query_tool.py`（24KB）最完整：`Runtime[AppContext]` 传 user_id、`InMemoryStore` 语义记忆、`SqlValidator` 校验表名+字段名、ToolNode 执行 SQL |
| 田周 | `-----` / `test20261206` | `work1.py` supervisor→worker→**rewrite**（重写答案草稿 draft + 给主节点的 hint，带 `ask_human` 转人工）；`work2.py` 七节点 SQL 流水线 |
| 袁浩榕 | `yhrhomework` / `sql.py` | 八节点骨架，但 `explain_and_run` 是写死结果的模拟，节点里直接改 state 再 return |
| 宋宛芸 | `--3` / `20261206_w` | 只有一个 0 字节的 `新建 文本文档.txt` |
| 秦媛媛 | `step3` / `20261205-homework` | 只有一个 0 字节的 `1.txt` |
| 李刘涛 | `zuoye` | 只有 md 笔记，没有代码 |

README 之外还有几条信息：刘春晖主页只有 `test`（12/4 push）；高思昊 `study_agent`、王红飞 `model`、刘承杰 `hmbb` 三个地址 404；罗萍、汪科阳、王超、张浩然、蒲隽、梁善睿、谢子雄、吴佳芮从 12/3 起没再提交。

### 用这些作业反过来校准我自己

对照下来，我原版有四处该补，两处确认自己是对的：

| 校准点 | 谁的做法 | 我的处理 |
| --- | --- | --- |
| 身份/权限不该放 state | 周利用 `Runtime[AppContext]`，与课件 context 一节一致 | **已改**：`02` 换成 `context_schema=AppContext`，节点从 `Runtime` 取 role |
| 校验要管到字段名 | 周利 `SqlValidator` 校验字段是否存在 | **已补**：新增第 5 层"字段存在性"，比周利多处理了别名、表别名、关键字，避免把 `AS total` 误判成非法字段 |
| 重写对象可以是"答案草稿" | 田周 `rewrite` 覆写 `draft` 并给主节点 hint | **不改**：老师要的是"计划 + 任务状态"随结果改版，我走 replan 整表重写 + 任务状态机；`draft` 属于另一条路，硬塞进来会让 state 重复表达同一件事 |
| 覆写可以用自定义 reducer | 王双 `overwrite_reducer`（新值为 None 就保留旧值） | **不改**：课件演示的是 `langgraph.types.Overwrite`，官方语义更明确，也更好讲 |
| 转人工 | 田周 `ask_human` 工具 + `human` 节点 `input()` | **已具备等价物**：`approval` 节点用 `interrupt()`，`--approve` 启用，比 `input()` 更贴课件的人工断点 |
| 模拟代替真执行 | 袁浩榕 `explain_and_run` 返回写死的结果 | **不学**：`02` 的 ⑤ 是真连 SQLite 只读库跑 `EXPLAIN QUERY PLAN` + 真查询 |

顺带确认了一件事：`Overwrite` 只在"通道挂了归约器"时才有意义。黄鑫的 `cart` 挂了 `operator.add`，我的 `facts` 也挂了，所以两处用法一致；`tasks` 不挂归约器，直接整表返回就是重写，不需要 `Overwrite`。

## 已知限制

- 离线兜底的规划/生成是关键词模板，只能覆盖 demo 里那几类问法；接上模型后走真实推理。
- 任务状态机是"单 running"的串行模型，没做并行分发——老师课上也说了真正能并行的任务很少。
- `InMemorySaver` 进程退出即丢，要落库换成 `SqliteSaver` / `PostgresSaver` 即可，图本身不用动。