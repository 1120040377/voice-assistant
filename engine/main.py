"""主循环：语音输入法 + 助手面板

引擎只做两件事：
  听写 —— 任意窗口按住/双击 CapsLock 全局语音输入（engine/dictation.py）
  问答 —— Tauri 面板发来的文字消息 → Claude 大脑流式回复（纯文本，不再语音播报）

运行: .venv/Scripts/python -m engine.main
"""
import queue
import sys
import threading
import time

# Windows 默认 GBK：控制台会乱码；重定向到日志文件时 stderr（三方库日志/进度条）
# 不重配的话会和 stdout 的 UTF-8 混编码，记事本打开必乱
for _s in (sys.stdout, sys.stderr):
    if _s and _s.encoding and _s.encoding.lower() != "utf-8":
        _s.reconfigure(encoding="utf-8")

from engine.config import load_config, require_api_key


class Engine:
    def __init__(self):
        self.cfg = load_config()
        require_api_key(self.cfg)
        # 状态服务先起：外壳一启动就能连上、显示"加载中"
        from engine.server import EventBus, start_server

        self.bus = EventBus()
        self.dictation = None
        self._chat_q: "queue.Queue[str]" = queue.Queue()
        self.quick_ask = None
        start_server(
            self.bus,
            self.cfg["server"]["host"],
            self.cfg["server"]["port"],
            on_command=self._on_command,
        )
        self.bus.emit_state("loading")
        print("加载模型中（首次运行会自动下载）...")
        t0 = time.time()
        from engine.asr.recognizer import Recognizer
        from engine.audio.capture import Recorder
        from engine.audio.playback import Player
        from engine.brain import create_brain

        self.asr = Recognizer(self.cfg["asr"]["model"])
        self.brain = create_brain(self.cfg)
        self.recorder = Recorder(
            self.cfg["audio"]["sample_rate"],
            device=self.cfg["audio"]["input_device"],
            capture_sample_rate=self.cfg["audio"].get("capture_sample_rate", 48000),
        )
        self.player = Player(device=self.cfg["audio"]["output_device"])  # 听写提示音
        print(f"模型就绪（{time.time() - t0:.1f}s）")

    def _standby_state(self) -> str:
        enabled = self.dictation is None or self.dictation.enabled
        return "idle" if enabled else "paused"

    def _on_command(self, cmd: dict):
        """外壳下发的命令（uvicorn 线程回调，只做置标志/入队）。"""
        if cmd.get("cmd") == "ask":
            text = str(cmd.get("text") or "").strip()
            if text:
                self._chat_q.put(text)
        elif cmd.get("cmd") == "set" and cmd.get("key") == "dictation_enabled":
            if self.dictation is not None:
                self.dictation.enabled = bool(cmd.get("value"))
                print(f"  [外壳] 听写 {'开' if self.dictation.enabled else '关'}")
                if self.bus.state in ("idle", "paused"):
                    self.bus.emit_state(self._standby_state())

    def _chat_worker(self):
        """面板消息 → 大脑流式回复。串行处理，模型加载期间的消息先排队。"""
        while True:
            text = self._chat_q.get()
            print(f"  [面板] {text}")
            self.bus.emit({"type": "user_text", "text": text})
            try:
                for kind, val in self.brain.ask_stream(text):
                    if kind == "text":
                        self.bus.emit({"type": "reply_delta", "text": val})
            except Exception as e:
                print(f"  [大脑出错] {e}")
                self.bus.emit({"type": "reply_delta", "text": "（出错了，稍后再试）"})
            finally:
                self.bus.emit({"type": "reply_done", "interrupted": False})

    def _start_dictation(self):
        """听写（语音输入法）：热键全局生效，主循环负责把音频路由过去。"""
        dcfg = self.cfg.get("dictation") or {}
        if not dcfg.get("enabled") or sys.platform != "win32":
            return None
        from engine.dictation import DictationController

        d = DictationController(
            self.cfg, self.asr, self.player,
            on_state=lambda active: self.bus.emit_state(
                "dictation" if active else self._standby_state()
            ),
            on_text=lambda t: self.bus.emit({"type": "dictation_text", "text": t}),
        )
        d.start()
        self.dictation = d
        print(f"听写已启用：任意窗口按住 {d.hotkey} 说话，停顿或松开上屏。")
        return d

    def _start_quick_ask(self):
        """快捷提问：按住热键说话，松开整句直接发给助手，面板自动弹出。"""
        acfg = self.cfg.get("quick_ask") or {}
        if not acfg.get("enabled") or sys.platform != "win32":
            return None
        from engine.quickask import QuickAskController

        overlay = (self.dictation.overlay if self.dictation is not None
                   else None)
        if overlay is None:
            from engine.dictation import SubtitleOverlay

            overlay = SubtitleOverlay()
        q = QuickAskController(
            self.cfg, self.asr, self.player, overlay,
            on_state=lambda active: self.bus.emit_state(
                "asking" if active else self._standby_state()
            ),
            on_ask=self._voice_ask,
        )
        q.start()
        self.quick_ask = q
        print(f"快捷提问已启用：按住 {q.hotkey} 说话，松手发送给助手。")
        return q

    def _voice_ask(self, text: str):
        """语音提问定稿：通知外壳弹出面板，问题进问答队列。"""
        self.bus.emit({"type": "voice_ask"})
        self._chat_q.put(text)

    def run(self):
        threading.Thread(target=self._chat_worker, daemon=True).start()
        dictation = self._start_dictation()
        quick_ask = self._start_quick_ask()
        self.bus.emit_state(self._standby_state())
        if dictation is None and quick_ask is None:
            # 无热键功能（配置关闭或非 Windows）：不占麦克风，只服务面板问答
            print("听写/快捷提问未启用，仅面板问答。Ctrl+C 退出。\n")
            while True:
                time.sleep(3600)
        stream = self.recorder.open_stream()
        print("就绪。Ctrl+C 退出。\n")
        try:
            while True:
                chunk = stream.get()
                if chunk is None:
                    continue
                if dictation is not None and dictation.wants_audio:
                    dictation.feed(chunk)
                elif quick_ask is not None and quick_ask.wants_audio:
                    quick_ask.feed(chunk)
        finally:
            stream.close()


if __name__ == "__main__":
    try:
        Engine().run()
    except KeyboardInterrupt:
        print("\n再见。")
