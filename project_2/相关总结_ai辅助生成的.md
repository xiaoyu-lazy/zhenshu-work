# LangChain 

## 一、模型接入

课堂用的客户端是 `ChatOpenAI`，参数写死在脚本里：

```python
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-...",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=1.2,
    top_p=0.9,
    extra_body={"enable_thinking": False},
)
```

要点：

- `ChatOpenAI` 走的是 OpenAI 兼容协议，所以只要服务端提供兼容接口，模型名、地址都可以改，这一点是后面换成本地 Ollama 的基础。
- LangChain 的 `ChatOpenAI` 只是对 OpenAI 官方客户端的再封装，课程里明确说明了这层关系：直接用 openai 客户端也能调通，差别在于封装之后能接 LangChain 的模板、消息、链等对象。
- Ollama 本地服务不校验 key，但 OpenAI 客户端要求有 key 字段，随便填一个非空值即可。
- `extra_body={"enable_thinking": False}` 是千问系列关闭思考过程的开关，属于服务端扩展参数，不是 OpenAI 标准字段。

## 三、输出参数控制

课堂用“下一个词的候选概率”解释两个参数的区别。

**top_p（核采样）** —— 作用在输出层。模型对词表中每个词给出概率，按概率从大到小累加，累计刚好达到 p 时停手，只在入选的这几个词里选。p=0.9 就是“累计到 0.9 为止”。因此：

- p 越大，候选集越大，随机性越强；
- p 越小，候选集收窄，输出更稳。

**temperature** —— 作用在 softmax 内部。softmax 的输入是 logits，温度就是把这个 logits 除以 T 再归一化：

- T=1 与原始 softmax 等价；
- T>1 时数值被压平，概率分布变宽，低概率词的机会上升，多样性增强；
- T<1 时分布变尖，高概率词更占优势，确定性增强。

课堂给出的取值建议是：文学创作、短剧这类要创意的场景调大 temperature；结构化输出、算数这类要准确度的场景调小。脚本里 temperature=1.2、top_p=0.9 就属于偏多样性的组合。

另外两个实际会碰到的参数（脚本中以 `extra_body` 或后续课程形式出现）：`enable_thinking` 控制是否先输出思考过程；输出长度上限（Ollama 对应 `num_predict`）决定正文是否会被思考过程挤掉。

## 四、提示词规范

课里给的两条硬规则：

1. **收窄范围**。要写诗就要说明是唐诗、宋词还是现代诗，要什么风格。描述越精确，等于替模型排除掉越多无效选项。
2. **规则之间不能冲突**。举例是“垃圾桶用来装垃圾”与“垃圾桶里不能有垃圾”同时出现，两条互斥的约束会让模型无法同时满足，只能编造，表现为幻觉。类似的还有“写一首唐诗，风格像鲁迅”。

提示词的组成要素（不一定全用，按任务取舍）：

| 要素 | 作用 | 是否必需 |
| --- | --- | --- |
| 角色设定 | 一句话限定身份，收窄思考方向 | 必需 |
| 任务描述 | 说清要做什么，避免歧义（“查这笔订单”要说清是水果还是手机） | 必需 |
| 上下文/背景 | 与任务相关的材料，如报错代码、原始数据 | 视任务而定，多数必需 |
| 输入标识 | 用“用户输入：”“样例：”“上下文：”这类小标题把材料与指令切开 | 长上下文时必需 |
| 示例 | 给出输入输出样例，让模型照格式或照流程执行 | 复杂任务、垂直领域必需要 |
| 输出格式 | 指定 JSON、字段名、语气、字数 | 需要结构化结果时必需 |

课堂演示的做法是：把要求写成 JSON 格式模板，并在提示词里给出同样的字段示例，模型输出的字段与示例一致（诗句、解释、出处、赏析）。另一条经验是用一个更强的模型复查自己写的提示词，专门看有没有内在冲突或表述含混。

## 五、消息类型与对话记忆

三类消息：

- `SystemMessage`：定义整段对话的规则、基调、输入输出限制，作用于整次会话。
- `HumanMessage`：用户的话，可以是任务，也可以是闲聊。
- `AIMessage`：模型的回复。

`AIMessage` 有两个常用属性：`content` 是正文；`response_metadata` 记录 token 用量（input/output tokens）、模型名等信息，可用于成本统计。课堂还提到 `kv cache`（上下文缓存），但只提及概念，放到部署部分再讲。

模型本身没有记忆，这一点课堂用两次相同问题的对比做了验证：第二次单独提问时不带历史，模型答不上来。要让它“记住”，就是自己维护一个消息列表，把每轮的 Human 和 AI 消息都追加进去，再把整个列表传给模型：

```python
messages = [SystemMessage(content="你是一个聊天助手……")]
while True:
    messages.append(HumanMessage(content=input("请输入：")))
    res = model.invoke(messages)
    messages.append(res)
    print(res.content)
```

课程里明确说这是最简的带记忆聊天实现，不需要另做存储层。多用户场景就按用户 ID 分列表，`messages_dict[user_id]`，各自独立累积。

## 六、消息模板

`PromptTemplate` 处理纯文本模板：

```python
template = "给我讲一个{adjective}的关于{content}的笑话。"
prompt = PromptTemplate(input_variables=["adjective", "content"], template=template)
prompt.invoke({"adjective": "有趣的", "content": "足球"})
```

注意两点：模板里用占位符，不使用 f-string；`input_variables` 必须与模板中的变量名一致。`invoke` 返回的是 `PromptValue` 对象（课堂称之为“中间态”），它不直接是字符串，但提供 `to_string()` 和 `to_messages()` 两种转换，分别得到 str 和消息列表。这样设计是为了解耦：输入层只产出统一的中间类型，上层要用文本还是消息，自己转换，不必让输入层适配每一个调用方。

`ChatPromptTemplate` 处理带角色的多轮模板，配合 `MessagesPlaceholder` 把历史对话整段插入：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{job}助手，语言风格幽默……"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "用户输入：{user_input}"),
])
```

`MessagesPlaceholder` 的价值在于占位位置固定，历史消息长度可变，模板本身不用改。多人使用时同一套模板、不同的历史列表即可，这也是模板“复用性”的实际含义。若省略占位符，也可以自己把历史列表拼成一段字符串传入，只是每轮都要重新拼。

课上指出的一个易错点：`chat_history` 放在 `user_input` 之前，如果把当前问题既塞进历史列表又通过 `{user_input}` 传一次，同一句话会被重复两遍。

## 七、样例模板（Few-shot）

示例要写成“字典列表”，每个字典是一条问答样本：

```python
examples = [
    {"question": "你好吗?", "answer": "师哥，我很好"},
    {"question": "今天周几?", "answer": "师哥，今天星期二"},
]
```

两种模板：

- `FewShotPromptTemplate`：文本形态。需要 `examples`、`example_prompt`（把一条样例渲染成文本的 PromptTemplate）、`prefix`（前置说明）、`suffix`（最后一条待回答问题）、`input_variables`。
- `FewShotChatMessagePromptTemplate`：消息形态。`example_prompt` 改为 `ChatPromptTemplate.from_messages([("user", ...), ("assistant", ...)])`，通常嵌在 `ChatPromptTemplate.from_messages` 的中间，前后各一条 system 和 user。

变量名对齐是硬要求：`example_prompt` 里写的 `{question}`、`{answer}` 必须与示例字典的键一致，否则渲染报缺失变量。

示例的作用不只是控制格式，还包括控制风格与解题步骤。课上的说法是“有些要求你自己讲不清楚，但把结果长什么样给对方看一眼就明白了”。两个 JSON 输出的示例一起给出去，第三个没见过的同类问题就会沿用 JSON 结构。

## 八、动态样例选择器

固定示例的问题是：示例多起来之后，全部塞进提示词既占上下文又引入无关干扰。`SemanticSimilarityExampleSelector` 的做法是先用向量相似度筛出最相关的 k 条，再拼进提示词。

流程：

1. 加载嵌入模型。课上用 `OllamaEmbeddings(model="qwen3-embedding:0.6b", base_url="http://192.168.1.105:11434")`，输出 1024 维向量。
2. 建立选择器，指定示例集、嵌入模型、k、向量库类型：

```python
selector = SemanticSimilarityExampleSelector.from_examples(
    examples=more_examples,
    embeddings=embedding_model,
    k=3,
    vectorstore_cls=FAISS,
)
```

3. 模板中用 `example_selector` 替代 `examples`，其余参数（`example_prompt`、`prefix`、`suffix`）不变。

运行时，用户问题先转成向量，与向量库中的示例问题求相似度，取前 k 条（课上是 3 条）加入提示词。相似度比的是“问题”而不是“答案”。

关于嵌入模型的两个限制，课上专门强调：

- `Embedding` 类模型只能接收文本、输出向量，不能用 `ollama run` 交互式运行，报错信息会提示该类模型不支持 run；
- 必须先 `ollama pull` 下载下来，再用代码加载；`qwen3-embedding:0.6b` 体积约 600 MB。

`FAISS` 在这里的角色只是向量存储，示例向量需要落地存放，检索时才有对象可比。

## 九、与 project_2 的对应关系

### 当前状态

`project_2` 是一个 uv 管理的项目（Python 3.12），依赖 `fastapi`、`uvicorn`、`httpx`、`ollama`。`main.py` 实现四个路由：

| 路由 | 行为 |
| --- | --- |
| `GET /health` | 返回服务状态与模型名 |
| `GET /` | 内置对话页（流式输出、单轮） |
| `POST /chat` | 一次调用返回完整结果，请求体 `prompt`、`think` |
| `POST /chat/stream` | 以纯文本流式返回 |

模型固定为本地 `qwen3.5:4b`，`think` 默认 false。

### 概念映射

课程脚本与本项目是两条调用路径，同一套概念：

| 课程 | 本项目 | 说明 |
| --- | --- | --- |
| `ChatOpenAI(model="qwen4-max", base_url=..., api_key=...)` | `ollama.chat(model="qwen3.5:4b")` | 前者走 OpenAI 兼容协议，后者直连 Ollama 本地接口，后者不需要 key |
| `temperature`、`top_p`、`extra_body.enable_thinking` | Ollama 的 `options` 中 `temperature`、`top_p`、`num_predict`，以及顶层 `think` | 参数语义一致，字段位置不同 |
| `messages=[SystemMessage, Human, AI]` | `messages=[{"role": "system"/"user"/"assistant", "content": ...}]` | Ollama 用字典形态，LangChain 用对象形态，可由 `to_messages()` 互转 |
| `PromptTemplate` / `ChatPromptTemplate` | 目前只有单条 user 消息，未用模板 | 需要多轮与角色时，在服务端拼 messages |
| `MessagesPlaceholder` + 按 user_id 存历史 | 目前无会话状态 | 服务端需加 `sessions: dict[str, list]` |
| `FewShot*Template` | 未使用 | 可作为固定示例拼进 messages |
| `SemanticSimilarityExampleSelector` | 未使用 | 需要嵌入模型与向量库，见下 |

### 依赖与环境差异

- 本项目当前只装了 `qwen3.5:4b`，没有 `qwen3-embedding:0.6b`。要用动态示例选择器，先执行 `ollama pull qwen3-embedding:0.6b`。
- 课程用的是 `langchain` 全家桶（`langchain_openai`、`langchain_core`、`langchain_community`、`faiss`），本项目没有装。接入 LangChain 需要 `uv add langchain-core langchain-ollama`；FAISS 需要 `uv add faiss-cpu`。
- 课程脚本里的 `api_key` 是明文写死的，换到真实项目要移到环境变量，避免随代码提交。
- 课程嵌入模型指向 `192.168.1.105:11434`（教室服务器），本地要改成 `http://127.0.0.1:11434`。

