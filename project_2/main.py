# ollama + fastapi 封装

import ollama
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="ollama api")

MODEL = "qwen3.5:4b"

PAGE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ollama 对话</title>
<style>
  body { margin: 0; height: 100vh; display: flex; flex-direction: column;
         font-family: "Microsoft YaHei", system-ui, sans-serif; background: #f5f6f8; color: #1f2329; }
  .top { padding: 12px 20px; background: #fff; border-bottom: 1px solid #e5e6eb; font-size: 14px; }
  .top b { color: #1664ff; }
  #list { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 78%; padding: 10px 14px; border-radius: 8px; font-size: 14px;
         line-height: 1.7; white-space: pre-wrap; word-break: break-word; }
  .me { align-self: flex-end; background: #1664ff; color: #fff; }
  .ai { align-self: flex-start; background: #fff; border: 1px solid #e5e6eb; }
  .bar { display: flex; gap: 10px; padding: 12px 20px; background: #fff; border-top: 1px solid #e5e6eb; }
  textarea { flex: 1; height: 44px; padding: 10px 12px; font-size: 14px; font-family: inherit;
             line-height: 1.5; border: 1px solid #e5e6eb; border-radius: 8px; outline: none; resize: none; }
  textarea:focus { border-color: #1664ff; }
  button { width: 90px; border: none; border-radius: 8px; background: #1664ff; color: #fff;
           font-size: 14px; cursor: pointer; }
  button:disabled { background: #a9c2ff; cursor: not-allowed; }
</style>
</head>
<body>
  <div class="top">模型 <b id="model">loading…</b> · 接口文档 <a href="/docs" target="_blank">/docs</a></div>
  <div id="list"></div>
  <div class="bar">
    <textarea id="input" placeholder="输入问题，Enter 发送，Shift+Enter 换行"></textarea>
    <button id="send">发送</button>
  </div>
<script>
const list = document.getElementById('list');
const input = document.getElementById('input');
const btn = document.getElementById('send');

fetch('/health').then(r => r.json()).then(d => document.getElementById('model').textContent = d.model);

function add(text, cls) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  list.appendChild(div);
  list.scrollTop = list.scrollHeight;
  return div;
}

async function send() {
  const prompt = input.value.trim();
  if (!prompt) return;
  input.value = '';
  add(prompt, 'me');
  const box = add('', 'ai');
  btn.disabled = true;

  const resp = await fetch('/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt })
  });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    box.textContent += decoder.decode(value, { stream: true });
    list.scrollTop = list.scrollHeight;
  }
  btn.disabled = false;
}

btn.onclick = send;
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
</script>
</body>
</html>
"""


class ChatRequest(BaseModel):
    prompt: str
    think: bool = False


@app.get("/health")
def health():
    return {"msg": "ollama api ok", "model": MODEL}


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.post("/chat")
def chat(req: ChatRequest):
    res = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": req.prompt}],
        think=req.think,
    )
    return {"content": res["message"]["content"]}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    def gen():
        for chunk in ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": req.prompt}],
            think=req.think,
            stream=True,
        ):
            yield chunk["message"]["content"]

    return StreamingResponse(gen(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
