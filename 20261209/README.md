# 20261209 项目：主从协作智能体（create_agent + dynamic_prompt，本地免费）

主智能体负责规划与汇总，从智能体负责干活，两边都用 `create_agent` + `@dynamic_prompt` 动态改写系统提示词，模型跑本地 Ollama 的 `qwen3.5:4b`，不接云端、不需要 API Key。

## 结构

```
用户提问
   │
   ▼
主智能体 master_agent = create_agent
   ├ master_dynamic_prompt  注入任务板 + 轮次提醒
   ├ todo_write             维护任务板，一条 in_progress
   └ task ──────────────→ 从智能体 worker_agent = create_agent
                            ├ worker_dynamic_prompt  注入 WorkerContext.task_focus
                            ├ get_weather(city)
                            ├ get_time(city)
                            └ calculate(expression)
                          只把最后一句中文结果交回主对话
   │
   ▼
中文汇总
```

- 架构图：`architecture_diagram.mmd`
- 时序图：`sequence_diagram.mmd`
- 状态：`MasterState`（messages / todos / rounds_since_todo），`WorkerContext`（task_focus）
- 记忆：`InMemorySaver` + `thread_id`，`--chat` 模式可连续追问

## 中间件

| 中间件 | 类型 | 作用 |
| --- | --- | --- |
| `master_dynamic_prompt` | `@dynamic_prompt` | 每轮把任务板和轮次拼进主智能体系统提示，超过 3 轮塞提醒 |
| `worker_dynamic_prompt` | `@dynamic_prompt` | 通过 `WorkerContext.task_focus` 告诉从智能体只干这一件事 |
| `watch_tools` | `@wrap_tool_call` | 统计距上次 `todo_write` 的轮次 |
| `retry_model` | `@wrap_model_call` | 失败重试 3 次（1s、2s 递增），配了 `OLLAMA_FALLBACK_MODEL` 才降级 |

主从边界是代码级约束：`task` 发现任务板空着会自动补一条 in_progress；`todo_write` 会把多条 in_progress 自动降回 pending，非法状态直接过滤，不会中断整轮。

## 运行

```bash
uv sync
uv run python smoke_test.py               # 自检：环境、工具、任务板清洗
uv run python main.py                     # 内置示例
uv run python main.py "成都现在几点"       # 单次提问
uv run python main.py --ask               # 交互单问
uv run python main.py --chat              # 多轮对话，exit 退出
```

配置（不填用默认值，见 `.env.example`）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen3.5:4b` | 主 / 从共用模型 |
| `OLLAMA_FALLBACK_MODEL` | 空 | 留空则不降级 |

也可以用 `pip install -r requirements.txt`。

## 自检输出

```
[OK] Ollama 与模型 -> qwen3.5:4b
[OK] 主智能体工具 -> ['todo_write', 'task']
[OK] 从智能体工具 -> ['get_weather', 'get_time', 'calculate']
[OK] 计算 -> 18*2 = 36
[OK] 除零 -> 无法计算：除数不能为 0
[OK] 非法表达式 -> 无法计算：只允许数字和 + - * / 括号
[OK] 任务板清洗 -> [{'content': '查天气', 'status': 'in_progress'}, {'content': '算数', 'status': 'pending'}]

结果：全部通过
```

## 实际运行

`uv run python main.py`：

```
[model]
  -> todo_write({'todos': [{'content': '查询北京今天的天气和当前时间', 'status': 'in_progress'},
                           {'content': '计算气温乘以2的结果', 'status': 'pending'}]})

[tools]
  [任务板]
    [>] 查询北京今天的天气和当前时间
    [ ] 计算气温乘以2的结果
    (0/2 completed)

[model]
  -> task({'prompt': '查询北京今天的天气和当前时间，返回天气和具体时间。'})

  [Subagent started] 查询北京今天的天气和当前时间
    [sub] get_weather: {'city': '北京'}
    [sub] get_time: {'city': '北京'}
  [Subagent done]

[model]
  -> task({'prompt': '北京今天气温 18 摄氏度，请计算乘以 2 的结果。'})

  [Subagent started] 计算气温乘以2的结果
    [sub] calculate: {'expression': '18*2'}
  [Subagent done]

[model]
  北京今天天气晴朗，气温18摄氏度，当前时间为2026年12月9日星期三23点19分。
  气温乘以2的结果是：18 × 2 = 36摄氏度。
```

第二段 `task` 的 prompt 里带着「气温 18 摄氏度」——从智能体看不到主对话，这个数字必须由主代理写进去，是这条链路最容易漏的地方。

## 和常见写法的差别

- 模型只用本地 4B，启动先自检 Ollama 和模型，缺什么直接提示命令，不抛 traceback；
- 任务板带自愈：空板自动补一条、多条 in_progress 自动降级、非法状态过滤，小模型跑歪也能走完；
- 多一层 `retry_model`，失败重试并可切备用模型；`recursion_limit=40` 兜底；
- 自带 `smoke_test.py`，改完代码先跑一遍，不依赖模型也能验证工具和任务板逻辑；
- `--chat` 用 `InMemorySaver` 记住上文，主从结构也能连续追问。

## 说明

- 天气是内置模拟数据，只覆盖几个城市，例子不依赖网络。
- 4B 小模型偶尔会把两件事合成一条任务，结果仍然正确，只是任务板看着粗一点。
- 换更大模型只改 `.env` 的 `OLLAMA_MODEL`，代码不用动。