# 20261209 项目：主从协作智能体（本地免费，跑得稳）

一个主智能体 + 一个执行智能体，全部跑本地 Ollama 的 `qwen3.5:4b`，不需要任何 API Key，不联网调云端模型。

设计原则只有两个字：**稳**。小模型容易跑飞，所以宁可功能少一点，也不让流程卡死或报错退出。

## 结构

```
用户提问
   │
   ▼
主智能体（create_agent，工具只有 todo_write / task）
   ├─ todo_write → 维护任务板，一条 in_progress，其余 pending
   └─ task ─────→ 执行智能体（create_agent，全新对话，不能再派活）
                     ├─ get_weather(城市)
                     ├─ calculate(表达式)
                     └─ get_time(城市)
                  只把最后一句中文结果交回主对话
   │
   ▼
全部做完 → 中文汇总
```

`graph.mmd` 是同一张图的 Mermaid 版本。

## 为「稳」做的事

| 问题 | 处理 |
| --- | --- |
| Ollama 没启动 / 模型没下载 | 启动先自检，直接告诉你要执行哪条命令，不抛一堆 traceback |
| 模型忘了建任务板就派活 | `task` 发现板子空着就自动补一条 in_progress，流程继续走 |
| 模型一次给两条 in_progress | 只保留第一条，其余自动降回 pending |
| 模型给非法状态、任务超过 20 条 | 逐条过滤，坏数据丢掉而不是报错 |
| 工具参数写错、表达式除零 | 工具内部捕获，返回一句中文说明，不中断整轮 |
| 模型调用失败 | 3 次重试（1s、2s 递增）；配了 `OLLAMA_FALLBACK_MODEL` 才降级 |
| 模型绕圈不停 | `recursion_limit=40`，超了给一句人话提示，不崩 |
| 小模型开思考链后 `content` 为空 | 统一 `reasoning=False` |

三个中间件：`show_board`（每轮把任务板拼进系统提示）、`watch_tools`（记录轮次）、`retry_model`（重试 + 可选降级）。

## 运行

```bash
uv sync
uv run python main.py                    # 内置示例
uv run python main.py "成都现在几点"      # 直接提问
uv run python main.py --ask              # 交互输入
```

配置（不填就用默认值，见 `.env.example`）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen3.5:4b` | 主 / 从共用模型 |
| `OLLAMA_FALLBACK_MODEL` | 空 | 留空则不降级 |

也可以用 `pip install -r requirements.txt` 装到现有环境里跑。

## 实际输出

`uv run python main.py`：

```
[model]
  -> todo_write({'todos': [{'content': '查询北京今天的天气和当前时间', 'status': 'in_progress'},
                           {'content': '计算气温乘以2的结果', 'status': 'pending'}]})

[tools]
  [任务板]
    [>] 查询北京今天的天气和当前时间
    [ ] 计算气温乘以2的结果
    (0/2 已完成)

[model]
  -> task({'prompt': '查询北京今天的天气和当前时间。...'})

  [执行] 查询北京今天的天气和当前时间
    [工具] get_weather({'city': '北京'})
    [工具] get_time({'city': '北京'})
  [结果] 北京今天天气晴朗，气温18°C，北风2级；当前时间是2026年12月9日18时52分，星期三。

[model]
  -> task({'prompt': '根据已知信息：北京今天气温为18°C，请计算气温乘以2的结果。'})

  [执行] 计算气温乘以2的结果
    [工具] calculate({'expression': '18*2'})
  [结果] 北京今天气温乘以2的结果是36°C。

[model]
  北京今天天气晴朗，气温18°C，北风2级；当前时间是2026年12月9日18时52分，星期三。
  气温乘以2的结果是36°C。
```

第二段 `task` 的 prompt 里带着「已知气温 18°C」——执行智能体看不到主对话，这个数字必须由主代理显式写进去，是这条链路最容易漏的地方。

单步问题（`python main.py "成都现在几点"`）只建一条任务，一轮派活就收尾。

## 说明

- 天气是内置模拟数据，只覆盖几个城市，不接真实天气接口，例子不依赖网络。
- 4B 小模型偶尔会把两件事合成一条任务，结果仍然正确，只是任务板看着粗一点，属于可接受范围。
- 想换更大的模型，改 `.env` 里的 `OLLAMA_MODEL` 即可，代码不用动。