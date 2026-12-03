# 多 Agent 主从模式（Supervisor + Workers）

用 LangGraph 实现"一个主控 + 三个下属"的协作结构：主控只负责理解需求、拆任务、分派和汇总，具体干活的是三个各自独立编译的子 Agent。

```
                 ┌──────────────┐
   START ───────▶│  supervisor  │◀───────────┐
                 └──────┬───────┘            │
        ┌───────────────┼────────────────┐   │
        ▼               ▼                ▼   │
 weather_worker    math_worker      doc_worker
（天气子图）       （数学子图）      （资料子图）
        │               │                │   │
        └───────────────┴────────────────┴───┘
                        │
                        ▼
                       END（主控自己给出最终回答）
```

## 目录

| 文件 | 说明 |
| --- | --- |
| `main.py` | 全部实现：模型配置、工具、三个子 Agent 子图、主控、路由、主图组装、CLI |
| `graph.mmd` / `graph.png` | 导出的图结构 |
| `requirements.txt` | 依赖 |
| `.vscode/launch.json` | 交互对话 / demo 两个调试配置（指向 `xiaoyu` 环境） |
| `.env.example` | 模型地址等可覆盖项 |

## 运行

```bash
# 本地 Ollama（默认 qwen3.5:4b @ http://localhost:11434）
python main.py --demo     # 跑 5 个内置问题，观察完整分派过程
python main.py            # 交互对话，同一 thread_id 保留多轮记忆
python main.py --graph    # 重新导出 graph.mmd / graph.png
```

换模型或换服务地址，改环境变量即可，不用动代码：

```bash
set OLLAMA_MODEL=qwen3.5:9b
set OLLAMA_BASE_URL=http://192.168.1.105:11434
```

## 关键设计

**1. 主从之间的交接协议 = 工具调用**

主控不需要自创状态字段。派活就是模型产出一条 `tool_call`（工具名代表"交给谁"，`task` 参数代表"干什么"），下属干完活回一条 `tool_call_id` 对应的 `ToolMessage`。整个上下级对话都躺在 `MessagesState` 里，天然可追溯。

**2. 下属是真的子图，不是函数**

`build_worker()` 把 `agent → ToolNode → agent` 的循环打包成一张编译好的图，三个子 Agent 各有一套 system prompt 和工具集，彼此不可见。主图里只看到三个节点，图结构就是组织架构。

```python
weather_worker = build_worker("weather_worker", "...只处理天气...", [get_weather])
```

**3. 一次只派一个活**

主控每次只允许一个 `tool_call`（`supervisor()` 里对多出来的调用做了裁剪）。原因很实际：多条并行 `tool_call` 如果有一条没被回执，下一轮模型调用就会带着"悬空工具调用"报错。串行分派也让调试链路清楚。

**4. 下属看不到用户原话**

派活时主控必须把城市、数字这些必要背景写进 `task`，这是 prompt 里明写的规则，也是"主控负责拆解上下文"的体现。

**5. 与课上内容的对应**

| 课上例子 | 本项目里的用处 |
| --- | --- |
| 工具节点（`ToolNode`） | 每个子 Agent 内部的工具循环 |
| 子图 | 三个下属 Agent 的编译产物 |
| 条件边 / 分发 | 主控按工具名路由到对应下属 |
| `checkpointer` | 主图挂 `InMemorySaver`，按 `thread_id` 记住多轮对话 |
| 消息追加（`add_messages`） | 上下级对话全程共用一份 messages |

## 跑起来是什么样

```
用户：先查一下成都天气，然后再帮我算 16 乘以 3
  [主控] 派活 → delegate_weather：查一下成都今天的天气和气温
  [weather_worker] 交回：成都今天多云转小雨，气温16~22℃。
  [主控] 派活 → delegate_math：计算 16 乘以 3 等于多少
  [math_worker] 交回：算式：16 × 3 = 48
  [主控] 汇总：成都今天多云转小雨，气温16~22℃；16乘以3等于48。
```

## 扩展第四个下属

三步：写 `@tool` 业务工具 → `build_worker()` 建子图 → `make_handoff()` 注册到 `HANDOFF_TOOLS` 和 `NODE_BY_TOOL`。主图只多一个节点，其他代码不用动。

## 已知边界

- 主控串行分派，下属之间不通信；需要并行就换 `Send` 分叉（课上 test6 的写法）。
- 子图调用时新开了一条 messages，所以跨轮次的上下文要靠主控在 `task` 里补齐。
- `InMemorySaver` 只存在进程内，重启即丢；换 Redis / SQLite 只需替换 `compile(checkpointer=...)`。