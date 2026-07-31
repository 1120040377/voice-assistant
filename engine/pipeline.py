"""流式响应管线：LLM 流式输出 → 按句切分 → 逐句 TTS → 无缝播放，三级并行。

用法:
    pipe = ResponsePipeline(agent, tts, sample_rate, device)
    pipe.start("北京今天天气怎么样")
    while pipe.is_active(): ...   # 期间可 pipe.cancel() 打断
"""
import queue
import re
import threading
import time

_SENT_END = re.compile(r"[。！？!?…；;\n]")
_SOFT_END = re.compile(r"[，,、：:]")
_SOFT_SPLIT_LEN = 45   # 缓冲超过此长度时允许在逗号处切
_MIN_SENT_LEN = 4      # 过短句子并入下一句，避免碎片化合成
_FIRST_SOFT_MIN = 6    # 首句提前切：逗号位置至少要过这个长度


class SentenceSplitter:
    def __init__(self):
        self.buf = ""
        self.first_done = False  # 首句用激进切分抢首响，之后按完整句切

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            m = _SENT_END.search(self.buf)
            if not self.first_done:
                # 首句：句号或"足够长后的第一个逗号"，谁先到用谁
                soft = _SOFT_END.search(self.buf, _FIRST_SOFT_MIN)
                cand = [x.end() for x in (m, soft) if x]
                if not cand:
                    break
                cut = min(cand)
            elif m:
                cut = m.end()
            elif len(self.buf) > _SOFT_SPLIT_LEN:
                soft = list(_SOFT_END.finditer(self.buf))
                if not soft:
                    break
                cut = soft[-1].end()
            else:
                break
            sent, self.buf = self.buf[:cut], self.buf[cut:]
            sent = sent.strip()
            if not sent:
                continue
            if out and len(out[-1]) < _MIN_SENT_LEN:
                out[-1] += sent
            elif len(sent) < _MIN_SENT_LEN and not out:
                self.buf = sent + self.buf  # 太短且没有前句可并，等更多内容
                break
            else:
                out.append(sent)
                self.first_done = True
        return out

    def flush(self) -> str:
        s, self.buf = self.buf.strip(), ""
        return s


class ResponsePipeline:
    def __init__(self, agent, tts, sample_rate: int, output_device=None, volume: float = 1.0,
                 on_event=None):
        """on_event(kind, value)：外壳订阅用。kind ∈ style / sentence / text_done(值=是否被打断)"""
        from engine.audio.playback import StreamingPlayer

        self.agent = agent
        self.tts = tts
        self.volume = volume
        self.on_event = on_event or (lambda kind, value: None)
        self.player = StreamingPlayer(sample_rate, output_device)
        self._cancel = threading.Event()
        self._llm_thread: threading.Thread | None = None
        self._tts_thread: threading.Thread | None = None
        self._sent_q: "queue.Queue" = queue.Queue()
        self._style = None

    def start(self, user_text: str):
        self._cancel.clear()
        self._sent_q = queue.Queue()
        self.player.start()
        self._t0 = time.time()
        self._llm_thread = threading.Thread(
            target=self._llm_worker, args=(user_text,), daemon=True
        )
        self._tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self._llm_thread.start()
        self._tts_thread.start()

    def _llm_worker(self, user_text: str):
        splitter = SentenceSplitter()
        gen = self.agent.ask_stream(user_text)
        first = True
        try:
            for kind, val in gen:
                if self._cancel.is_set():
                    gen.close()
                    break
                if kind == "style":
                    self._style = val
                    self.on_event("style", val)
                    continue
                for sent in splitter.feed(val):
                    if first:
                        print(f"  [首句 {time.time() - self._t0:.1f}s] ", end="", flush=True)
                        first = False
                    print(sent, end="", flush=True)
                    self._sent_q.put(sent)
                    self.on_event("sentence", sent)
            tail = splitter.flush()
            if tail and not self._cancel.is_set():
                print(tail, end="", flush=True)
                self._sent_q.put(tail)
                self.on_event("sentence", tail)
            print()
        finally:
            self._sent_q.put(None)
            self.on_event("text_done", self._cancel.is_set())

    def _tts_worker(self):
        first = True
        stream_fn = getattr(self.tts, "synthesize_stream", None)
        while True:
            sent = self._sent_q.get()
            if sent is None or self._cancel.is_set():
                break
            try:
                if stream_fn is not None:
                    for _sr, chunk in stream_fn(sent, self._style or ""):
                        if self._cancel.is_set():
                            break
                        if chunk.size:
                            if first:
                                print(f"  [首音 {time.time() - self._t0:.1f}s]")
                                first = False
                            self.player.enqueue(chunk * self.volume)
                else:
                    _sr, wav = self.tts.synthesize(sent, self._style or "")
                    if not self._cancel.is_set() and wav.size:
                        if first:
                            print(f"  [首音 {time.time() - self._t0:.1f}s]")
                            first = False
                        self.player.enqueue(wav * self.volume)
            except Exception as e:
                print(f"  [TTS 错误] {e}")
        self.player.finish()

    def is_active(self) -> bool:
        return (
            (self._llm_thread is not None and self._llm_thread.is_alive())
            or (self._tts_thread is not None and self._tts_thread.is_alive())
            or self.player.is_active()
        )

    def pause(self):
        """暂停出声（叠话候选判定期间用），LLM/TTS 继续在后台推进。"""
        self.player.pause()

    def resume(self):
        self.player.resume()

    def cancel(self):
        """barge-in：停播放、停合成、通知 LLM 线程收尾。"""
        self._cancel.set()
        self.player.stop()

    def wait(self):
        if self._llm_thread:
            self._llm_thread.join()
        if self._tts_thread:
            self._tts_thread.join()
        self.player.wait()
