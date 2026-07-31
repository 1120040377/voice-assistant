"""主循环：常驻语音助手

模式由 config.yaml 的 wakeword.enabled 决定：
  true  — 免手动：唤醒词"大包大包" → VAD 断句 → ASR → LLM → TTS 播放 → 回到监听
  false — 按键说话（调试用）

运行: .venv/Scripts/python -m engine.main
"""
import sys
import time

# Windows 默认 GBK：控制台会乱码；重定向到日志文件时 stderr（三方库日志/进度条）
# 不重配的话会和 stdout 的 UTF-8 混编码，记事本打开必乱
for _s in (sys.stdout, sys.stderr):
    if _s and _s.encoding and _s.encoding.lower() != "utf-8":
        _s.reconfigure(encoding="utf-8")

import numpy as np

from engine.audio.capture import Recorder
from engine.audio.playback import Player
from engine.brain import create_brain
from engine.config import load_config, require_api_key
from engine.tts import create_tts


def make_beep(sample_rate: int = 24000) -> np.ndarray:
    """唤醒提示音：短促上扬双音"""
    def tone(freq, dur):
        t = np.linspace(0, dur, int(sample_rate * dur), dtype=np.float32)
        return 0.25 * np.sin(2 * np.pi * freq * t) * np.exp(-4 * t)
    return np.concatenate([tone(880, 0.09), tone(1320, 0.12)])


class Assistant:
    def __init__(self):
        self.cfg = load_config()
        require_api_key(self.cfg)
        # 状态服务先起：外壳一启动就能连上、显示"加载中"
        from engine.server import EventBus, start_server

        self.bus = EventBus()
        self.wake_enabled = True
        self.dictation = None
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

        self.asr = Recognizer(self.cfg["asr"]["model"])
        self.tts = create_tts(self.cfg)
        self.agent = create_brain(self.cfg)
        self.recorder = Recorder(
            self.cfg["audio"]["sample_rate"],
            device=self.cfg["audio"]["input_device"],
            capture_sample_rate=self.cfg["audio"].get("capture_sample_rate", 48000),
        )
        self.player = Player(device=self.cfg["audio"]["output_device"])
        self.beep = make_beep()
        self.acks = self._load_acks()
        print(f"模型就绪（{time.time() - t0:.1f}s）")

    def _new_pipeline(self):
        from engine.pipeline import ResponsePipeline

        return ResponsePipeline(
            self.agent,
            self.tts,
            self.tts.sample_rate,
            self.cfg["audio"]["output_device"],
            volume=self.cfg["tts"].get("volume", 1.0),
            on_event=self._pipe_event,
        )

    def _pipe_event(self, kind: str, value):
        """回答管线 → 外壳事件（对话流渲染用）"""
        if kind == "style":
            self.bus.emit({"type": "reply_style", "style": value})
        elif kind == "sentence":
            self.bus.emit({"type": "reply_delta", "text": value})
        elif kind == "text_done":
            self.bus.emit({"type": "reply_done", "interrupted": bool(value)})

    def _load_acks(self) -> list[np.ndarray]:
        """唤醒应答语音：预合成并落盘缓存，启动时载入内存实现零延迟播放。"""
        import hashlib
        from pathlib import Path

        import soundfile as sf

        texts = self.cfg["wakeword"].get("ack_texts") or []
        if not texts:
            return []
        cache_dir = Path(self.cfg["project_root"]) / "assets" / "ack_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        volume = self.cfg["tts"].get("volume", 1.0)
        acks = []
        for t in texts:
            f = cache_dir / (hashlib.md5(t.encode()).hexdigest()[:12] + ".wav")
            if not f.exists():
                sr, wav = self.tts.synthesize(t, "用轻快自然的语气说")
                sf.write(f, wav, sr)
            data, _sr = sf.read(f, dtype="float32")
            acks.append(data * volume)
        return acks

    def _play_ack(self):
        import random

        if self.acks:
            self.player.play(random.choice(self.acks), self.tts.sample_rate, blocking=True)
        else:
            self.player.play(self.beep, 24000, blocking=True)

    def transcribe(self, audio: np.ndarray) -> str:
        sr = self.cfg["audio"]["sample_rate"]
        t = time.time()
        text = self.asr.transcribe(audio, sr)
        print(f"  你说: {text}  ({time.time() - t:.2f}s)")
        if text:
            self.bus.emit({"type": "user_text", "text": text})
        return text

    def _standby_state(self) -> str:
        return "idle" if self.wake_enabled else "paused"

    def _on_command(self, cmd: dict):
        """外壳下发的控制命令（uvicorn 线程回调，只做置标志）。"""
        if cmd.get("cmd") != "set":
            return
        key, val = cmd.get("key"), bool(cmd.get("value"))
        if key == "wake_enabled":
            self.wake_enabled = val
            print(f"  [外壳] 唤醒词监听 {'开' if val else '关'}")
            if self.bus.state in ("idle", "paused"):
                self.bus.emit_state(self._standby_state())
        elif key == "dictation_enabled" and self.dictation is not None:
            self.dictation.enabled = val
            print(f"  [外壳] 听写 {'开' if val else '关'}")

    def _start_dictation(self):
        """听写模式（语音输入法）：热键全局生效，主循环负责把音频路由过去。"""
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

    def run_wakeword(self):
        """免手动模式：唤醒 → VAD → 流式回答（播报中可再喊唤醒词打断）"""
        from engine.vad import SpeechSegmenter
        from engine.wakeword import WakeWordDetector

        cfg = self.cfg
        dictation = self._start_dictation()
        kws = WakeWordDetector(cfg)
        # 播报中打断：人声叠着回声，信噪比低，用更灵敏的独立检测器
        kws_barge = WakeWordDetector(
            cfg, threshold=cfg["wakeword"].get("barge_in_threshold", 0.12)
        )
        segmenter = SpeechSegmenter(
            sample_rate=cfg["audio"]["sample_rate"],
            threshold=cfg["vad"]["threshold"],
            min_silence_ms=cfg["vad"]["min_silence_ms"],
            max_speech_s=cfg["vad"]["max_speech_s"],
        )
        stream = self.recorder.open_stream()
        name = cfg["wakeword"]["keywords"].split("@")[-1].strip()
        print(f'常驻监听中，喊"{name}"唤醒；播报中再喊可打断。Ctrl+C 退出。\n')
        self.bus.emit_state(self._standby_state())
        def dictating() -> bool:
            return dictation is not None and dictation.wants_audio

        def until_dictation(s):
            """给 capture_utterance 的块迭代器：听写热键按下即中止收音（听写优先）。"""
            for c in iter(s):
                if dictating():
                    return
                yield c

        try:
            while True:
                chunk = stream.get()
                if chunk is None:
                    continue
                if dictating():
                    dictation.feed(chunk)
                    continue
                if not self.wake_enabled or not kws.feed(chunk):
                    continue
                listening = True
                while listening:
                    listening = False
                    print("● 唤醒，请讲...")
                    self.bus.emit_state("listening")
                    self._play_ack()
                    stream.drain()
                    audio = segmenter.capture_utterance(until_dictation(stream))
                    if audio.size < cfg["audio"]["sample_rate"] * 0.3:
                        print("  （没听到内容，回到待机）\n")
                        break
                    text = self.transcribe(audio)
                    if not text:
                        break
                    pipe = self._new_pipeline()
                    pipe.start(text)
                    self.bus.emit_state("speaking")
                    # 播报期间继续监听唤醒词 → barge-in（低阈值检测器）；听写热键同样打断
                    while pipe.is_active():
                        c = stream.get(timeout=0.05)
                        if dictating():
                            print("\n● 听写打断播报")
                            pipe.cancel()
                            pipe.wait()
                            break
                        if c is not None and kws_barge.feed(c):
                            print("\n● 打断")
                            pipe.cancel()
                            pipe.wait()
                            listening = True
                            break
                    if not listening:
                        pipe.wait()
                        print("待机中...\n")
                if not dictating():  # 听写中不清积压，别把用户正说的话冲掉
                    stream.drain()
                    self.bus.emit_state(self._standby_state())
        finally:
            stream.close()

    def run_push_to_talk(self):
        print("按键模式。Ctrl+C 退出。\n")
        while True:
            audio = self.recorder.record_push_to_talk()
            if audio.size < self.cfg["audio"]["sample_rate"] * 0.3:
                print("  （太短，没听清）\n")
                continue
            text = self.transcribe(audio)
            if text:
                pipe = self._new_pipeline()
                pipe.start(text)
                pipe.wait()
            print()

    def run(self):
        if self.cfg["wakeword"]["enabled"]:
            self.run_wakeword()
        else:
            self.run_push_to_talk()


if __name__ == "__main__":
    try:
        Assistant().run()
    except KeyboardInterrupt:
        print("\n再见。")
