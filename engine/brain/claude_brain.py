"""大脑（Claude 版）：Claude Agent SDK 常驻会话，默认 Claude Code 系统提示词。

对外接口与 engine.brain.agent.Agent 完全一致（ask_stream / ask / reset），
pipeline 无感切换。SDK 是 asyncio 接口，这里在独立线程常驻一个事件循环，
用 queue.Queue 桥接成同步生成器。

计费走 claude CLI 的订阅登录态；环境里不要有 ANTHROPIC_API_KEY，
否则会静默切成 API 按量付费。
"""
import asyncio
import queue
import threading
import time
from pathlib import Path
from typing import Iterator

from engine.brain.agent import _ERROR_REPLY, _FORMAT_RULE, _STYLE_PREFIXES, Reply

_DEFAULT_ALLOWED_TOOLS = ["WebSearch", "WebFetch", "Read", "Glob", "Grep"]


class _StyleGate:
    """按行过滤流式文本：以 style:/语气: 开头的行转为 ("style", 行)，其余 ("text", 增量)。

    Claude 在工具调用后的每段回复开头都可能再带一行 style 指令，逐行拦截
    而不是只看首行；pipeline 的 TTS 按句取当前 style，中途更新语气自然生效。
    只有"当前未完行仍可能是 style 前缀"时才暂扣，普通文本几个字符内即放行。
    """

    def __init__(self):
        self._line = ""  # 当前未完的行

    @staticmethod
    def _could_be_style(line: str) -> bool:
        s = line.lstrip().lower()
        return any(s.startswith(p) or p.startswith(s) for p in _STYLE_PREFIXES)

    @staticmethod
    def _is_style(line: str) -> bool:
        s = line.lstrip().lower()
        return any(s.startswith(p) for p in _STYLE_PREFIXES)

    def feed(self, delta: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        buf = self._line + delta
        self._line = ""
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if self._is_style(line):
                out.append(("style", line))
            else:
                out.append(("text", line + "\n"))
        if self._could_be_style(buf):
            self._line = buf  # 可能是 style 行开头，等到换行再判定
        elif buf:
            out.append(("text", buf))
        return out

    def flush(self) -> list[tuple[str, str]]:
        line, self._line = self._line, ""
        if not line:
            return []
        return [("style", line)] if self._is_style(line) else [("text", line)]


class ClaudeBrain:
    def __init__(self, cfg: dict):
        ccfg = cfg.get("claude", {})
        self.default_style = cfg["tts"].get("default_style", "用自然亲切的语气说")
        self._append_prompt = (
            ccfg.get("system_prompt") or cfg["llm"]["system_prompt"]
        ) + _FORMAT_RULE
        self._workdir = str(Path(ccfg.get("workdir", "~")).expanduser())
        self._max_turns = ccfg.get("max_turns", 25)
        self._permission_mode = ccfg.get("permission_mode", "acceptEdits")
        self._allowed_tools = ccfg.get("allowed_tools", _DEFAULT_ALLOWED_TOOLS)
        self._model = ccfg.get("model")  # None = CLI 默认
        self._mcp_servers = ccfg.get("mcp_servers", {})
        # 会话膨胀控制：闲置/轮数超限后下一问重开会话（0 = 关闭该策略）
        self._idle_reset_s = ccfg.get("session_idle_reset_min", 30) * 60
        self._session_max_asks = ccfg.get("session_max_asks", 40)
        self._ask_count = 0
        self._last_ask_ts = None

        self._client = None
        self._connect_lock = asyncio.Lock()
        self._last_fut = None
        self._interrupted = False
        self._loop = asyncio.new_event_loop()
        threading.Thread(
            target=self._loop.run_forever, daemon=True, name="claude-brain-loop"
        ).start()
        # 预热：模型加载期间把 CLI 会话先连上（约 2s），失败留给首问重试
        asyncio.run_coroutine_threadsafe(self._ensure_client(), self._loop)

    # ---------- 事件循环侧 ----------

    def _options(self):
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            cwd=self._workdir,
            system_prompt={
                "type": "preset", "preset": "claude_code",
                "append": self._append_prompt,
            },
            include_partial_messages=True,
            permission_mode=self._permission_mode,
            allowed_tools=self._allowed_tools,
            max_turns=self._max_turns,
            model=self._model,
            mcp_servers=self._mcp_servers,
        )

    async def _ensure_client(self):
        async with self._connect_lock:
            if self._client is None:
                from claude_agent_sdk import ClaudeSDKClient

                client = ClaudeSDKClient(self._options())
                await client.connect()
                self._client = client
            return self._client

    async def _drop_client(self):
        async with self._connect_lock:
            client, self._client = self._client, None
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                pass

    async def _produce(self, user_text: str, q: "queue.Queue"):
        """跑一轮问答，把文本增量塞进队列；结束/出错都以 None 收尾。"""
        produced = False
        try:
            client = await self._ensure_client()
            await client.query(user_text)
            async for msg in client.receive_response():
                name = type(msg).__name__
                if name == "StreamEvent":
                    ev = getattr(msg, "event", None) or {}
                    if ev.get("type") == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta" and d.get("text"):
                            produced = True
                            q.put(d["text"])
                elif name == "ResultMessage":
                    if getattr(msg, "is_error", False) and not produced:
                        raise RuntimeError(
                            getattr(msg, "result", "") or "Claude 返回错误"
                        )
        except Exception as e:
            q.put(e)
        finally:
            q.put(None)

    async def _interrupt(self):
        if self._client is not None:
            try:
                await self._client.interrupt()
            except Exception:
                pass

    # ---------- 同步接口（与 Agent 一致） ----------

    def _await_previous(self):
        """上一轮（被打断的）还没收尾时等它结束，等不到就重建会话保底。"""
        fut = self._last_fut
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=20)
            except Exception:
                print("  [Claude] 上一轮未能收尾，重建会话")
                asyncio.run_coroutine_threadsafe(
                    self._drop_client(), self._loop
                ).result(timeout=10)

    def _maybe_rotate(self):
        """闲置超时或轮数达上限：重开会话，防上下文膨胀拖慢响应。"""
        now = time.monotonic()
        stale = (
            self._idle_reset_s > 0
            and self._last_ask_ts is not None
            and now - self._last_ask_ts > self._idle_reset_s
        )
        full = 0 < self._session_max_asks <= self._ask_count
        if stale or full:
            print(f"  [Claude] 会话重开（{'闲置超时' if stale else '轮数达上限'}）")
            self._interrupted = False
            self._ask_count = 0
            try:
                asyncio.run_coroutine_threadsafe(
                    self._drop_client(), self._loop
                ).result(timeout=10)
            except Exception:
                pass
            asyncio.run_coroutine_threadsafe(self._ensure_client(), self._loop)
        self._last_ask_ts = now
        self._ask_count += 1

    def ask_stream(self, user_text: str) -> Iterator[tuple[str, str]]:
        """流式回答：先产出 ("style", 语气)，随后多次 ("text", 增量)。

        下游 close() 本生成器即打断（会向 CLI 发 interrupt），
        下一轮提问自动附带"被打断"提示，追问能接上。
        """
        self._await_previous()
        self._maybe_rotate()
        if self._interrupted:
            user_text = "（提示：你上一条回复被我中途打断了）" + user_text
            self._interrupted = False
        q: "queue.Queue" = queue.Queue()
        self._last_fut = asyncio.run_coroutine_threadsafe(
            self._produce(user_text, q), self._loop
        )
        gate = _StyleGate()
        style_sent = False
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                for kind, val in gate.feed(item):
                    if kind == "style":
                        yield ("style", self._parse_style(val))
                        style_sent = True
                    else:
                        if not style_sent:
                            yield ("style", self.default_style)
                            style_sent = True
                        yield ("text", val)
            for kind, val in gate.flush():
                if kind == "style":
                    yield ("style", self._parse_style(val))
                elif val.strip():
                    if not style_sent:
                        yield ("style", self.default_style)
                        style_sent = True
                    yield ("text", val)
        except GeneratorExit:
            self._interrupted = True
            asyncio.run_coroutine_threadsafe(self._interrupt(), self._loop)
            raise
        except Exception as e:
            print(f"  [Claude 错误] {e}")
            if not style_sent:
                yield ("style", "用抱歉的语气说")
            yield ("text", _ERROR_REPLY)

    def _parse_style(self, line: str) -> str:
        s = line.strip()
        for prefix in _STYLE_PREFIXES:
            if s.lower().startswith(prefix):
                return s[len(prefix):].strip() or self.default_style
        return self.default_style

    def ask(self, user_text: str) -> Reply:
        """非流式便捷接口（chat_text 等调试场景）。"""
        style = self.default_style
        parts: list[str] = []
        for kind, val in self.ask_stream(user_text):
            if kind == "style":
                style = val
            else:
                parts.append(val)
        return Reply(speech="".join(parts).strip() or _ERROR_REPLY, style=style)

    def reset(self):
        """重开会话（清空上下文）。常驻久了上下文膨胀变慢时可调。"""
        self._interrupted = False
        self._ask_count = 0
        self._last_ask_ts = None
        asyncio.run_coroutine_threadsafe(self._drop_client(), self._loop)
        asyncio.run_coroutine_threadsafe(self._ensure_client(), self._loop)
