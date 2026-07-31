"""对比测试：闲聊场景下 DeepSeek vs Claude Agent SDK 的首响延迟。

测四组，每组同样 3 个闲聊问题，输出首 token / 首句可播报 / 总耗时：
  A. DeepSeek 流式（现有管线的基线）
  B. Claude SDK 冷启动单发（每问新起进程，默认系统提示词）
  C. Claude SDK 常驻会话 + 默认系统提示词
  D. Claude SDK 常驻会话 + 精简系统提示词（绕过 Claude Code 大提示词）

用法：.venv\Scripts\python scripts\claude_latency_test.py [A B C D]
不带参数跑全部。
"""
import asyncio
import os
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent

# 手工读 .env（与 engine 一致，不引入 dotenv 依赖）
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

QUESTIONS = [
    "今天星期几？",
    "给我讲个一句话的冷笑话",
    "红烧肉要炖多久？",
]

VOICE_PROMPT = (
    "你是中文语音助手，回复会被直接朗读：口语化、简短（一两句话）、"
    "不用任何markdown符号。"
)

# 与 SentenceSplitter 首句激进切分对齐：≥4 字后遇到第一个标点即算"首句可播报"
_SENT = re.compile(r".{4,}?[，。！？,!?]")


def first_sentence_ready(text: str) -> bool:
    return bool(_SENT.search(text))


class Timing:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.first_token = None
        self.first_sentence = None
        self.total = None
        self.text = ""

    def feed(self, delta: str):
        now = time.perf_counter() - self.t0
        if delta and self.first_token is None:
            self.first_token = now
        self.text += delta
        if self.first_sentence is None and first_sentence_ready(self.text):
            self.first_sentence = now

    def done(self):
        self.total = time.perf_counter() - self.t0

    def row(self, label: str):
        f = lambda v: f"{v:6.2f}s" if v is not None else "   -  "
        preview = self.text.replace("\n", " ")[:30]
        return f"  {label:<14} 首token {f(self.first_token)}  首句 {f(self.first_sentence)}  总 {f(self.total)}  | {preview}"


# ---------- A: DeepSeek ----------

def test_deepseek():
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                    base_url="https://api.deepseek.com")
    print("\n[A] DeepSeek 流式基线")
    for q in QUESTIONS:
        t = Timing()
        stream = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "system", "content": VOICE_PROMPT},
                      {"role": "user", "content": q}],
            stream=True, max_tokens=200,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            t.feed(delta)
        t.done()
        print(t.row(q[:6]))


# ---------- Claude SDK 公共 ----------

def extract_delta(msg) -> str:
    """从 SDK 消息里抠出文本增量（StreamEvent 或整块 AssistantMessage）。"""
    name = type(msg).__name__
    if name == "StreamEvent":
        ev = getattr(msg, "event", {}) or {}
        if ev.get("type") == "content_block_delta":
            d = ev.get("delta", {})
            if d.get("type") == "text_delta":
                return d.get("text", "")
        return ""
    if name == "AssistantMessage":
        out = []
        for block in getattr(msg, "content", []):
            txt = getattr(block, "text", None)
            if txt:
                out.append(txt)
        return "".join(out)
    return ""


PRESET_APPEND = {"type": "preset", "preset": "claude_code", "append": VOICE_PROMPT}


def base_options(**kw):
    from claude_agent_sdk import ClaudeAgentOptions
    return ClaudeAgentOptions(
        cwd=str(ROOT),
        allowed_tools=[],
        disallowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep",
                          "WebSearch", "WebFetch", "Task", "TodoWrite"],
        max_turns=1,
        include_partial_messages=True,
        **kw,
    )


async def run_query_oneshot(q: str, opts) -> Timing:
    from claude_agent_sdk import query
    t = Timing()
    async for msg in query(prompt=q, options=opts):
        if type(msg).__name__ == "AssistantMessage" and t.text:
            continue  # 已有流式增量时忽略整块重复
        t.feed(extract_delta(msg))
    t.done()
    return t


# ---------- B: 冷启动单发 ----------

async def test_cold():
    print("\n[B] Claude SDK 冷启动单发（默认系统提示词）")
    opts = base_options(system_prompt=PRESET_APPEND)
    for q in QUESTIONS:
        t = await run_query_oneshot(q, opts)
        print(t.row(q[:6]))


# ---------- C/D: 常驻会话 ----------

async def test_persistent(label: str, opts):
    from claude_agent_sdk import ClaudeSDKClient
    print(f"\n{label}")
    async with ClaudeSDKClient(opts) as client:
        for i, q in enumerate(QUESTIONS):
            t = Timing()
            await client.query(q)
            async for msg in client.receive_response():
                if type(msg).__name__ == "AssistantMessage" and t.text:
                    continue
                t.feed(extract_delta(msg))
            t.done()
            tag = ("首轮含启动" if i == 0 else q[:6])
            print(t.row(tag))


async def main():
    picks = set(a.upper() for a in sys.argv[1:]) or {"A", "B", "C", "D"}
    if "A" in picks:
        test_deepseek()
    if "B" in picks:
        await test_cold()
    if "C" in picks:
        await test_persistent(
            "[C] Claude SDK 常驻会话（默认系统提示词）",
            base_options(system_prompt=PRESET_APPEND))
    if "D" in picks:
        await test_persistent(
            "[D] Claude SDK 常驻会话（精简系统提示词）",
            base_options(system_prompt=VOICE_PROMPT))


if __name__ == "__main__":
    asyncio.run(main())
