# 20261209 项目：主从协作智能体（create_agent + 中间件）

用 `create_agent` 搭一条主从链路：主智能体只做计划和汇总，从智能体带工具干活。单文件、可交互、本地模型即可运行。

## 结构

```
用户提问
   │
   ▼
主智能体（create_agent，只有 todo_write / task 两个工具）
   ├─ todo_write → 整表更新任务板（最多 20 条，同一时刻只允许 1 条 in_progress）
   └─ task ─────→ 从智能体（create_agent，全新对话，不能派活）
                     ├─ get_weather(city)
                     ├─ get_time(city)
                     └─ calculate(expression)
                  只把「最终一句话」交回主对话
   │
   ▼
全部 completed → 中文汇总
```

`graph.mmd` 是同一张图的 Mermaid 版本。

## 三个中间件

| 中间件 | 类型 | 作用 |
| --- | --- | --- |
| `inject_todos` | `@dynamic_prompt` | 每轮把最新任务板拼进系统提示，模型不用靠上下文记忆 |
| `track_rounds` | `@wrap_tool_call` | 连续 3 次工具调用没碰 `todo_write`，就往消息流里塞一条 `<reminder>` |
| `retry_model` | `@wrap_model_call` | 主模型连报 3 次错自动切到 `OLLAMA_FALLBACK_MODEL`，一次网络抖动不毁整轮 |

主从边界是代码级约束，不靠提示词自觉：

- `task` 执行前检查任务板，没有 `in_progress` 或超过一条就直接回提示，不启动子代理；
- `todo_write` 校验状态合法性和「只能一条进行中」，一条都没进行中时自动把第一条待办顶上，避免空转；
- 子代理只返回最后一条不带工具调用的文本，它的工具过程不进主对话，主代理要用的数据必须自己写进下一次 `prompt`。

## 运行

```bash
uv sync
uv run python main.py
uv run python main.py "上海现在几点"
uv run python main.py --ask
```

默认走本地 Ollama 的 `qwen3.5:4b`，可用 `.env` 覆盖（见 `.env.example`）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen3.5:4b` | 主 / 从共用模型 |
| `OLLAMA_FALLBACK_MODEL` | 同主模型 | 重试失败后的降级模型，填了才生效 |

模型构造里的 `reasoning=False` 是必须的：qwen3.5 开着思考链时会只输出思考、`content` 为空，主代理第二轮就断在那里。

## 运行效果

`uv run python main.py`：

```
[model]
  -> todo_write({'todos': [{'content': '查询北京今天的天气和当前时间', 'status': 'pending'}, ...]})

[tools]
  [任务板]
    [>] 查询北京今天的天气和当前时间
    [ ] 计算气温乘以 2 的结果
    (0/2 已完成)

[model]
  -> task({'prompt': '查询北京今天的天气和当前时间。返回：1. 今天的天气情况；2. 当前时间。'})

  [从智能体启动] 查询北京今天的天气和当前时间
    [子] get_weather({'city': '北京'})
    [子] get_time({'city': '北京'})
  [从智能体结束] 今天北京天气晴朗，气温18度，北风2级；当前时间是2026年12月9日16点42分星期三。

[model]
  -> task({'prompt': '已知北京今天气温为 18°C，请计算气温乘以 2 的结果。'})

  [子] calculate({'expression': '18*2'})
  [从智能体结束] 气温乘以2的结果是36。

[model]
  北京今天晴，气温18°C，时间是2026年12月9日16时42分星期三。
  气温乘以2的结果是36。
```

第二段 `task` 的 prompt 里带着「已知气温 18°C」——子代理看不到主对话，这个数字必须由主代理显式传下去，是整条链路最容易漏的地方。子代理也确实调用了 `calculate('18*2')` 而不是心算。