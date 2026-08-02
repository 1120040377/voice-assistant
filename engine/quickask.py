"""快捷提问：按住 Alt+Q 说话，松手把整句直接发给助手（面板自动弹出显示回复）。

实现：钩住组合键的主键（Q），按下瞬间修饰键（Alt）在按着 → 进入收音并吞掉该键；
松开主键 → 整句定稿发送。不带修饰键的普通按键原样放行，打字不受影响。
复用 DictationSession 的分段识别状态机，各段文本拼接成完整问题。

lone-Alt 问题：收音时 Q 被吞掉，应用只看到 Alt 按下又松开=Alt 单击，会激活
菜单栏；进入收音时注入一个无害的哑键（VK 0xE8）"弄脏"这次 Alt，规避之。
"""
import queue
import threading
import time

import numpy as np

from engine.dictation import DictationSession, _make_tones


class QuickAskController:
    """热键钩子 + 会话工作线程。主循环在 wants_audio 为 True 时把麦克风块 feed() 过来。"""

    def __init__(self, cfg: dict, asr, player, overlay, on_state=None, on_ask=None):
        """overlay：与听写共用一个字幕条实例；on_ask(text)：整句定稿回调。"""
        acfg = cfg.get("quick_ask") or {}
        self.enabled = True
        self.hotkey = str(acfg.get("hotkey", "alt+q")).lower()
        parts = [p.strip() for p in self.hotkey.split("+")]
        self.mods, self.key = parts[:-1] or ["alt"], parts[-1]
        self.max_ask = acfg.get("max_ask_s", 30)
        self.sr = cfg["audio"]["sample_rate"]
        self.asr = asr
        self.player = player
        self.overlay = overlay
        self.on_state = on_state or (lambda active: None)
        self.on_ask = on_ask or (lambda text: None)
        from silero_vad import load_silero_vad

        # 与听写各自一份 silero，流式内部状态互不污染
        self.vad_model = load_silero_vad()
        self._session_kw = dict(
            vad_threshold=cfg["vad"]["threshold"],
            # 提问是一句话，段间停顿放宽些；分段只为限制滚动重识别开销
            min_silence_ms=acfg.get("min_silence_ms", 700),
            partial_interval_ms=acfg.get("partial_interval_ms", 400),
            max_segment_s=acfg.get("max_segment_s", 15),
        )
        self.tones = _make_tones()
        self._q: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.wants_audio = False
        self._capturing = False

    def start(self):
        import keyboard

        threading.Thread(target=self._worker, daemon=True).start()
        keyboard.hook_key(self.key, self._on_key, suppress=True)

    def feed(self, chunk: np.ndarray):
        self._q.put(("chunk", chunk))

    # -- 热键（keyboard 监听线程回调；返回 True 放行按键、False 吞掉） --

    def _on_key(self, event) -> bool:
        if not self.enabled and not self._capturing:
            return True
        import keyboard

        if event.event_type == "down":
            if self._capturing:
                return False  # 按住会自动重复 down，吞掉
            if not all(keyboard.is_pressed(m) for m in self.mods):
                return True   # 没按修饰键：普通按键放行
            self._capturing = True
            self.wants_audio = True
            self._q.put(("start", None))
            self._dirty_modifier()
            return False
        if self._capturing:
            self.wants_audio = False
            self._capturing = False
            self._q.put(("finish", None))
            return False
        return True

    @staticmethod
    def _dirty_modifier():
        """注入哑键（未分配的 VK 0xE8），让应用看到 Alt+某键 而非 Alt 单击。"""
        try:
            import ctypes

            ctypes.windll.user32.keybd_event(0xE8, 0, 0, 0)
            ctypes.windll.user32.keybd_event(0xE8, 0, 2, 0)
        except Exception:
            pass

    # -- 会话工作线程 --

    def _worker(self):
        session = None
        parts: list[str] = []
        t0 = 0.0
        while True:
            msg, arg = self._q.get()
            try:
                if msg == "start":
                    parts = []
                    t0 = time.monotonic()
                    session = DictationSession(
                        self.asr, self.vad_model, self.sr,
                        on_partial=lambda t: self.overlay.show(
                            "❓ " + "".join(parts) + t),
                        on_segment=lambda t, final: parts.append(t),
                        **self._session_kw,
                    )
                    self._play_tone("start")
                    self.overlay.show("❓ 问大包（松手发送）…")
                    self.on_state(True)
                elif msg == "chunk" and session is not None:
                    session.feed(arg)
                    if time.monotonic() - t0 >= self.max_ask:
                        self.wants_audio = False
                        self._capturing = False
                        msg = "finish"  # 收音超上限：强制定稿
                if msg == "finish" and session is not None:
                    session.finish()
                    session = None
                    text = "".join(parts).strip()
                    if text:
                        self._play_tone("done")
                        self.overlay.flash("❓ " + text, 1200)
                        self.on_ask(text)
                    else:
                        self._play_tone("fail")
                        self.overlay.flash("没听清", 1000)
                    self.on_state(False)
            except Exception as e:
                print(f"  「提问」出错: {e}")
                session = None
                self.wants_audio = False
                self._capturing = False
                self.overlay.hide()
                self.on_state(False)

    def _play_tone(self, name: str):
        try:
            self.player.play(self.tones[name], 24000, blocking=False)
        except Exception:
            pass
