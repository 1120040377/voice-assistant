"""语音输入法（听写模式）：全局热键按住说话，伪流式识别，字幕条实时反馈，分段注入光标处。

交互（阶段①，Windows）：
  按住热键（默认 CapsLock）→ 录音，SenseVoice 每 partial_interval_ms 对当前段滚动重识别，
  结果刷到屏幕底部字幕条（可随时修正）；停顿 min_silence_ms 该段定稿，剪贴板+Ctrl+V 注入
  光标处；松开热键把最后一段定稿注入。短按（<min_hold_ms）透传热键原功能（如大小写切换）。

  注入的文字收不回，所以实时反馈全走字幕条，注入只发生在段定稿——不做回删重打。

阶段②：双击热键进入锁定长听写（「嘀嘀」提示，免按持续听写，停顿逐段上屏），
再按一次退出并收尾最后一段。双击的第一击已透传切过一次大小写，进锁定时再重放
一次抵消回原状态；进入/退出锁定的按键本身不透传。

已知限制：以管理员运行的窗口收不到普通进程的模拟按键；UAC 安全桌面不可注入。
"""
import queue
import threading
import time

import numpy as np

_VAD_WINDOW = 512  # silero 固定 512 采样(16k)每帧


def _make_tones(sample_rate: int = 24000) -> dict[str, np.ndarray]:
    """提示音：开始「嘀」/ 成功「嗒」/ 失败低音。本地波形合成，不用 TTS（打字场景嫌吵）。"""
    def tone(freq: float, dur: float, vol: float = 0.2) -> np.ndarray:
        t = np.linspace(0, dur, int(sample_rate * dur), dtype=np.float32)
        return (vol * np.sin(2 * np.pi * freq * t) * np.exp(-6 * t)).astype(np.float32)

    gap = np.zeros(int(sample_rate * 0.05), dtype=np.float32)
    return {
        "start": tone(1047, 0.08),
        "lock": np.concatenate([tone(1047, 0.07), gap, tone(1319, 0.07)]),  # 「嘀嘀」
        "done": tone(1568, 0.07),
        "fail": tone(330, 0.18),
    }


class SubtitleOverlay:
    """屏幕底部无边框置顶字幕条（tkinter 独立线程），实时显示识别中间结果。

    -disabled 让窗口不可交互，避免点击抢走目标应用焦点（焦点被抢 Ctrl+V 就注入错窗口）。
    """

    def __init__(self):
        self._q: "queue.Queue[tuple[str, object]]" = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def show(self, text: str):
        self._q.put(("show", text))

    def flash(self, text: str, ms: int = 1000):
        """显示后自动隐藏（失败提示用）。"""
        self._q.put(("flash", (text, ms)))

    def hide(self):
        self._q.put(("hide", None))

    def _run(self):
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            for attr, val in (("-alpha", 0.92), ("-disabled", True)):
                try:
                    root.attributes(attr, val)
                except Exception:
                    pass
            root.withdraw()
            label = tk.Label(
                root, text="", font=("Microsoft YaHei UI", 13),
                fg="#ffffff", bg="#202124", padx=18, pady=10,
                wraplength=int(root.winfo_screenwidth() * 0.6), justify="left",
            )
            label.pack()

            def place():
                root.update_idletasks()
                w, h = root.winfo_reqwidth(), root.winfo_reqheight()
                sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
                root.geometry(f"+{(sw - w) // 2}+{sh - h - 80}")

            hide_job: list = [None]

            def poll():
                try:
                    while True:
                        cmd, arg = self._q.get_nowait()
                        if hide_job[0] is not None:
                            root.after_cancel(hide_job[0])
                            hide_job[0] = None
                        if cmd == "hide":
                            root.withdraw()
                        else:
                            text = arg if cmd == "show" else arg[0]
                            label.config(text=text)
                            place()
                            root.deiconify()
                            if cmd == "flash":
                                hide_job[0] = root.after(arg[1], root.withdraw)
                except queue.Empty:
                    pass
                root.after(40, poll)

            poll()
            root.mainloop()
        except Exception as e:
            print(f"  「听写」字幕条不可用: {e}")


class TextInjector:
    """剪贴板 + 模拟 Ctrl+V 注入到当前焦点窗口；备份/还原只覆盖文本内容。"""

    def __init__(self, restore: bool = True):
        self.restore = restore

    def inject(self, text: str):
        import keyboard
        import pyperclip

        old = None
        if self.restore:
            try:
                old = pyperclip.paste()
            except Exception:
                old = None
        pyperclip.copy(text)
        time.sleep(0.05)  # 剪贴板写入落定
        keyboard.send("ctrl+v")
        if self.restore and old:
            time.sleep(0.25)  # 等目标应用读走剪贴板再还原
            try:
                pyperclip.copy(old)
            except Exception:
                pass


class DictationSession:
    """一次按键期间的分段识别状态机。无线程、时钟可注入，便于单测。

    段 = 上次定稿以来的全部音频（含前导静音，识别上下文更稳）。VAD 只用来判定
    「段内出现过语音」和「静音够长该定稿了」。
    """

    def __init__(self, asr, vad_model, sample_rate: int, *,
                 vad_threshold: float = 0.5, min_silence_ms: int = 500,
                 partial_interval_ms: int = 400, max_segment_s: int = 15,
                 on_partial=None, on_segment=None, clock=time.monotonic):
        self.asr = asr
        self.vad = vad_model
        self.sr = sample_rate
        self.threshold = vad_threshold
        self.min_silence = int(sample_rate * min_silence_ms / 1000)
        self.partial_interval = partial_interval_ms / 1000
        self.max_segment = int(sample_rate * max_segment_s)
        self.on_partial = on_partial or (lambda text: None)
        self.on_segment = on_segment or (lambda text, final: None)
        self.clock = clock
        self._vadbuf = np.zeros(0, dtype=np.float32)
        self._frames: list[np.ndarray] = []
        self._n_samples = 0
        self._has_speech = False
        self._silence = 0
        self._last_partial = 0.0
        self.committed_any = False
        if hasattr(self.vad, "reset_states"):
            self.vad.reset_states()

    def feed(self, chunk: np.ndarray):
        import torch

        self._vadbuf = np.concatenate([self._vadbuf, chunk])
        while self._vadbuf.size >= _VAD_WINDOW:
            frame, self._vadbuf = self._vadbuf[:_VAD_WINDOW], self._vadbuf[_VAD_WINDOW:]
            prob = self.vad(torch.from_numpy(frame), self.sr).item()
            self._frames.append(frame)
            self._n_samples += frame.size
            if prob >= self.threshold:
                self._has_speech = True
                self._silence = 0
            else:
                self._silence += _VAD_WINDOW
            if self._has_speech:
                if self._silence >= self.min_silence or self._n_samples >= self.max_segment:
                    self._commit(final=False)
            else:
                # 还没人说话：只留最近 0.5s 前导，防止按着不说时缓冲无限涨
                keep = int(self.sr * 0.5) // _VAD_WINDOW
                if len(self._frames) > keep:
                    del self._frames[:-keep]
                    self._n_samples = sum(f.size for f in self._frames)
        if self._has_speech and self.clock() - self._last_partial >= self.partial_interval:
            self._last_partial = self.clock()
            text = self.asr.transcribe(np.concatenate(self._frames), self.sr)
            if text:
                self.on_partial(text)

    def finish(self) -> bool:
        """松开热键：最后一段定稿。返回本次会话是否上过屏。"""
        if self._has_speech:
            self._commit(final=True)
        return self.committed_any

    def _commit(self, final: bool):
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, dtype=np.float32)
        self._frames = []
        self._n_samples = 0
        self._has_speech = False
        self._silence = 0
        text = self.asr.transcribe(audio, self.sr)
        if text:
            self.on_segment(text, final)
            self.committed_any = True


class DictationController:
    """热键钩子 + 会话工作线程。主循环在 wants_audio 为 True 时把麦克风块 feed() 过来。"""

    def __init__(self, cfg: dict, asr, player, on_state=None, on_text=None):
        """on_state(active)：听写会话开始/结束回调；on_text(text)：每段上屏后回调（外壳历史用）。"""
        d = cfg.get("dictation") or {}
        self.enabled = True  # 外壳菜单可关：关闭时热键完全透传
        self.on_state = on_state or (lambda active: None)
        self.on_text = on_text or (lambda text: None)
        self.hotkey = str(d.get("hotkey", "caps_lock")).replace("_", " ")
        self.min_hold = d.get("min_hold_ms", 300) / 1000
        self.double_tap = d.get("double_tap_lock", True)
        self.double_tap_win = d.get("double_tap_ms", 400) / 1000
        self.strip_period = d.get("strip_trailing_period", True)
        self.sr = cfg["audio"]["sample_rate"]
        self._session_kw = dict(
            vad_threshold=cfg["vad"]["threshold"],
            min_silence_ms=d.get("min_silence_ms", 500),
            partial_interval_ms=d.get("partial_interval_ms", 400),
            max_segment_s=d.get("max_segment_s", 15),
        )
        self.asr = asr
        self.player = player
        self.injector = TextInjector(restore=d.get("restore_clipboard", True))
        self.overlay = SubtitleOverlay()
        from silero_vad import load_silero_vad

        # 与助手的 SpeechSegmenter 各自一份 silero，流式内部状态互不污染
        self.vad_model = load_silero_vad()
        self.tones = _make_tones()
        self._q: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.wants_audio = False
        self._pressed = False
        self._press_t = 0.0
        self._replaying = False
        self.locked = False           # 双击锁定长听写中
        self._last_tap = 0.0          # 上次短按松开时刻（双击判定）
        self._swallow_release = False # 进入/退出锁定的那次按键，其松开不再处理

    def start(self):
        import keyboard

        threading.Thread(target=self._worker, daemon=True).start()
        keyboard.hook_key(self.hotkey, self._on_key, suppress=True)

    def feed(self, chunk: np.ndarray):
        self._q.put(("chunk", chunk))

    # -- 热键（keyboard 监听线程回调；返回 True 放行按键、False 吞掉） --

    def _on_key(self, event) -> bool:
        if self._replaying:
            return True  # 放行自己重放的按键
        if not self.enabled and not self.locked and not self._pressed:
            return True  # 听写被外壳关闭：热键当普通按键
        now = time.monotonic()
        if event.event_type == "down":
            if self._pressed:  # 按住会自动重复 down，只认第一次
                return False
            self._pressed = True
            if self.locked:
                # 锁定中任意一按 = 退出：收尾最后一段；这一按被吞掉不透传
                self.locked = False
                self.wants_audio = False
                self._swallow_release = True
                self._q.put(("finish", None))
            elif self.double_tap and now - self._last_tap < self.double_tap_win:
                # 双击第二按：进入锁定。第一击已透传把大小写切了一次，
                # 再重放一次抵消回原状态（LED 闪一下）
                self.locked = True
                self.wants_audio = True
                self._swallow_release = True
                self._q.put(("start", "lock"))
                threading.Thread(target=self._replay, daemon=True).start()
            else:
                self._press_t = now
                self._q.put(("start", None))
                self.wants_audio = True
        else:
            if not self._pressed:
                return False
            self._pressed = False
            if self._swallow_release:
                self._swallow_release = False
            elif now - self._press_t < self.min_hold:
                self._last_tap = now
                self.wants_audio = False
                self._q.put(("cancel", None))
                # 短按当普通按键：重放必须在钩子线程外，注入的事件才能穿过钩子
                threading.Thread(target=self._replay, daemon=True).start()
            else:
                self.wants_audio = False
                self._q.put(("finish", None))
        return False

    def _replay(self):
        import keyboard

        self._replaying = True
        try:
            keyboard.send(self.hotkey)
            time.sleep(0.05)  # 等注入事件走完钩子再关放行
        finally:
            self._replaying = False

    # -- 会话工作线程 --

    def _worker(self):
        session = None
        while True:
            msg, arg = self._q.get()
            try:
                if msg == "start":
                    session = DictationSession(
                        self.asr, self.vad_model, self.sr,
                        on_partial=lambda t: self.overlay.show("● " + t),
                        on_segment=self._commit,
                        **self._session_kw,
                    )
                    self._play_tone("lock" if arg == "lock" else "start")
                    self.overlay.show(self._idle_text())
                    self.on_state(True)
                elif msg == "chunk" and session is not None:
                    session.feed(arg)
                elif msg == "cancel":
                    session = None
                    self.overlay.hide()
                    self.on_state(False)
                elif msg == "finish" and session is not None:
                    ok = session.finish()
                    session = None
                    if ok:
                        self._play_tone("done")
                        self.overlay.hide()
                    else:
                        self._play_tone("fail")
                        self.overlay.flash("没听清", 1000)
                    self.on_state(False)
            except Exception as e:
                print(f"  「听写」出错: {e}")
                session = None
                self.overlay.hide()
                self.on_state(False)

    def _idle_text(self) -> str:
        return f"● 锁定听写（按 {self.hotkey} 退出）" if self.locked else "● 听写中…"

    def _commit(self, text: str, final: bool):
        # 松开定稿的最后一段去尾句号（短语输入不想要"。"）；
        # 段间停顿定稿的保留标点，多段连打句子间才有分隔
        if final and self.strip_period:
            text = text.rstrip("。.")
        if not text:
            return
        print(f"  「听写」上屏: {text}")
        self.injector.inject(text)
        self.on_text(text)
        if not final:
            self.overlay.show(self._idle_text())

    def _play_tone(self, name: str):
        try:
            self.player.play(self.tones[name], 24000, blocking=False)
        except Exception:
            pass
