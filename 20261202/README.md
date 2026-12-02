# project_4 · 用 LangGraph 实现 tool_loop

把「模型决定调用工具 → 执行工具 → 把结果还给模型 → 模型再决定」这个手写 `while True` 的循环，换成 LangGraph 的图。

## 图的形状

```
__start__ → agent ─┬─(无 tool_calls)→ __end__
                  └─(有 tool_calls)→ tools → agent   ← 这条回边就是循环
```

`--graph` 导出的 mermaid 原文（graph.mmd）里能直接看到 `tools --> agent` 这条回边：

```mermaid
graph TD;
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> tools;
	tools --> agent;
```

## 三个关键点

1. **`MessagesState`**：`messages` 用 `add_messages` 做 reducer，节点返回的消息是追加而不是覆盖，所以历史能一路传下去，模型每轮都拿得到完整的「问题 + tool_calls + ToolMessage」。
2. **`ToolNode(TOOLS)`**：它读最后一条 AIMessage 里的 `tool_calls`，按名字调用对应函数，再把结果包成 `ToolMessage(tool_call_id=...)` 写回 state。这一步等价于手写版里的 `run_tool()` + `history.append(ToolMessage(...))`。
3. **`tools_condition`**：条件边，最后一个参数有 `tool_calls` 就路由到 `"tools"`，否则路由到 `END`。循环靠它停下来，不需要自己维护 `flag`。

`builder.add_edge("tools", "agent")` 是唯一一处「回头」的边。LangGraph 允许成环，这正是它区别于 DAG 式 Chain 的地方。

## 与 test1.py / test3.py 的对照

| 手写循环 | LangGraph |
| --- | --- |
| `while True` + `flag` 控制何时读用户输入 | `START → agent`，一次 `invoke` 就是一轮 |
| `res.tool_calls` 里 for 循环逐个执行 | `ToolNode` 自动批量执行 |
| `history.append(ToolMessage(...))` | 节点返回 `{"messages": [...]}`，reducer 追加 |
| 没有工具调用就 `print` 并退出循环 | `tools_condition` 路由到 `END` |
| 历史靠 list 手工维护 | `checkpointer` + `thread_id` 自动持久化，多轮对话直接有记忆 |

## 运行

```powershell
# 交互对话（会记住同一 thread_id 下的历史）
D:\Users\Administrator\anaconda3\envs\xiaoyu\python.exe main.py

# 内置问题，观察完整循环
... python.exe main.py --demo

# 导出图结构
... python.exe main.py --graph
```

默认用本地 Ollama 的 `qwen3.5:4b`（该模型带 tools 能力）。换成学校服务器上的 9b：

```powershell
$env:OLLAMA_MODEL = "qwen3.5:9b"
$env:OLLAMA_BASE_URL = "http://192.168.1.105:11434"
```

依赖：`langgraph>=1.2`、`langchain-ollama`（xiaoyu 环境已具备，见 requirements.txt）。

## 实测输出（qwen3.5:4b）

单轮单工具：

```
用户：今天成都天气怎么样？
  [agent] 决定调用工具 get_weather({'city': '成都'})
  [tools] 结果：晴，20°C，微风
  [agent] 回答：今天成都的天气是晴天，气温20°C，伴有微风。
```

单轮两次循环（依赖型任务，第一轮结果要喂给第二轮）：

```
  [agent] 决定调用工具 get_weather({'city': '成都'})
  [tools] 结果：晴，20°C，微风
  [agent] 决定调用工具 add({'a': 20, 'b': 5})
  [tools] 结果：25
  [agent] 回答：成都今天的天气是晴，温度20°C，微风。将温度20与5相加的结果是25。
```

第二次 `[agent]` 出现，说明 `tools → agent` 的回边真的跑起来了。

## 想再深一层

- `recursion_limit`（main.py 里设为 12）：图转的圈数上限，防止模型反复调工具卡死。
- 换成手写条件函数：把 `tools_condition` 换成 `lambda s: "tools" if s["messages"][-1].tool_calls else END`，效果一样，但自己写能看清判断逻辑（对应 notebook 里的 `condition_edge`）。
- 加人工确认：工具执行前 `interrupt()` 断点，正好是 bash 工具那节课要解决的问题。
