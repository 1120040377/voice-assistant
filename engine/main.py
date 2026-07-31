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
        # 收到指令后的确认应答（在 LLM 首句到来前先应一声，走播报管线保证进 AEC 参考）
        self.cmd_acks = self._load_voice_bank(
            self.cfg["wakeword"].get("command_ack_texts") or [])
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

    def _load_voice_bank(self, texts: list[str]) -> list[np.ndarray]:
        """短语音库：预合成并落盘缓存，启动时载入内存实现零延迟播放。"""
        import hashlib
        from pathlib import Path

        import soundfile as sf

        if not texts:
            return []
        cache_dir = Path(self.cfg["project_root"]) / "assets" / "ack_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        volume = self.cfg["tts"].get("volume", 1.0)
        bank = []
        for t in texts:
            f = cache_dir / (hashlib.md5(t.encode()).hexdigest()[:12] + ".wav")
            if not f.exists():
                sr, wav = self.tts.synthesize(t, "用轻快自然的语气说")
                sf.write(f, wav, sr)
            data, _sr = sf.read(f, dtype="float32")
            bank.append(data * volume)
        return bank

    def _load_acks(self) -> list[np.ndarray]:
        return self._load_voice_bank(self.cfg["wakeword"].get("ack_texts") or [])

    def _play_ack(self):
        import random

        if self.acks:
            self.player.play(random.choice(self.acks), self.tts.sample_rate, blocking=True)
        else:
            self.player.play(self.beep, 24000, blocking=True)

    def transcribe(self, audio: np.ndarray, emit: bool = True) -> str:
        """emit=False 用于待判定的候选语音（判定通过后再手动 emit 上屏）。"""
        sr = self.cfg["audio"]["sample_rate"]
        t = time.time()
        text = self.asr.transcribe(audio, sr)
        print(f"  你说: {text}  ({time.time() - t:.2f}s)")
        if text and emit:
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
        # 播报中直接说话打断（能量双讲检测）
        dtcfg = cfg.get("doubletalk") or {}
        dt = None
        if dtcfg.get("enabled", False):
            from engine.doubletalk import DoubleTalkDetector

            dt = DoubleTalkDetector(
                min_ms=dtcfg.get("min_ms", 300),
                min_rms=dtcfg.get("min_rms", 8e-4),
                vad_threshold=dtcfg.get("vad_threshold", 0.6),
                noise_floor_ratio=dtcfg.get("noise_floor_ratio", 3.0),
            )

        def raw_rms(c: np.ndarray) -> float:
            return float(np.sqrt(np.mean(c * c))) / stream.agc_gain

        # AEC 打断：DTLN 残差上做人声/唤醒词检测（密集回声下唯一可靠的路）
        gate = None
        if (cfg.get("aec") or {}).get("enabled", False):
            try:
                from engine.aecgate import AecGate

                gate = AecGate(cfg)
                print("AEC 打断已启用（DTLN 残差检测）")
            except Exception as e:
                print(f"[AEC 初始化失败，播报中打断退回唤醒词] {e}")

        from engine.brain.judge import RelevanceJudge

        judge = RelevanceJudge(cfg)
        followup_s = cfg["wakeword"].get("followup_window_s", 8)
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

        def barge_candidate(pipe, last_q: str) -> str | None:
            """叠话候选：暂停播报（回声消失）→ 听完这句 → ASR → 相关性判定。
            确认对助手说的返回文本；否则恢复播报返回 None。"""
            pipe.pause()
            stream.drain()
            audio = segmenter.capture_utterance(
                until_dictation(stream), wait_timeout_s=2.0
            )
            if audio.size >= cfg["audio"]["sample_rate"] * 0.3:
                text = self.transcribe(audio, emit=False)
                if text and judge.is_directed(text, last_q, speaking=True,
                                              default=False):
                    return text
                if text:
                    print("  （环境人声，继续播报）")
            pipe.resume()
            if gate is not None:
                gate.start()   # 暂停期间时间轴断了，重置对齐（延迟保留）
                stream.drain()  # 关键：清掉判定期积压的旧块，mic/ref 同刻起步
            return None

        try:
            while True:
                chunk = stream.get()
                if chunk is None:
                    continue
                if dictating():
                    dictation.feed(chunk)
                    continue
                if dt is not None:
                    dt.observe_quiet(raw_rms(chunk))  # 待机期学环境底噪
                if not self.wake_enabled or not kws.feed(chunk):
                    continue
                listening = True
                followup = False
                pending_text = None   # 叠话打断时已听清的指令，直接进大脑不用重说
                irrelevant = 0        # 追问窗口连续无关人声计数
                last_q = ""
                dismissed = False     # 本轮是告退："退下吧"照常回一句，但答完直接待机
                while listening:
                    listening = False
                    self.bus.emit_state("listening")
                    if pending_text is not None:
                        text, pending_text = pending_text, None
                    else:
                        if followup:
                            print("● 听追问...")
                        else:
                            print("● 唤醒，请讲...")
                            self._play_ack()
                        # 双段清扫：播放到麦克风有数百毫秒在途延迟（实测~700ms），
                        # 只 drain 一次的话应答/播报的回声尾巴会在开始收音后才到，
                        # 被 VAD 当成人声捕获 → 助手听见自己说话
                        stream.drain()
                        time.sleep(cfg["audio"].get("echo_settle_ms", 500) / 1000)
                        stream.drain()
                        audio = segmenter.capture_utterance(
                            until_dictation(stream),
                            wait_timeout_s=followup_s if followup else 6.0,
                        )
                        if audio.size < cfg["audio"]["sample_rate"] * 0.3:
                            print("  （没听到内容，回到待机）\n" if not followup
                                  else "  （无追问，回到待机）\n")
                            break
                        text = self.transcribe(audio, emit=False)
                        if not text:
                            break
                        # 追问窗口里的话要判相关性：电视/旁人对话不该触发回答
                        if followup and not judge.is_directed(
                                text, last_q, speaking=False, default=True):
                            irrelevant += 1
                            print(f"  （像是环境对话，忽略 {irrelevant}/2）")
                            if irrelevant >= 2:
                                print("待机中...\n")
                                break
                            listening = True
                            continue
                        irrelevant = 0
                    # 告退句照常送大脑（让它自然道别一句），只是答完不再开追问窗口。
                    # 每轮都重算：追问里说了正经问题就会自动解除。
                    dismissed = judge.is_dismiss(text)
                    self.bus.emit({"type": "user_text", "text": text})
                    last_q = text
                    pipe = self._new_pipeline()
                    if gate is not None:
                        pipe.player.ref_tap = gate.feed_ref
                        gate.start()
                    pipe.start(text)
                    if self.cmd_acks:
                        import random

                        # 先应一声再干活：塞进管线播放器（在首句语音前排队），
                        # 回声由 AEC 参考覆盖，不会触发误打断
                        pipe.player.enqueue(random.choice(self.cmd_acks))
                    self.bus.emit_state("speaking")
                    if dt is not None:
                        dt.reset()
                    if gate is not None:
                        # 关键：清积压（ASR/判定期间堆的旧块）。gate 的 mic 时间轴
                        # 按消费的块计数，旧块会把对齐整体拉歪且每轮偏移不同，
                        # 首次标定的延迟就对不上后续播报 → 回声泄漏满屏误报
                        stream.drain()
                    talk_enabled = True   # 连续误报熔断：本轮播报停用叠话检测
                    false_cands = 0
                    # 播报期间监听：唤醒词 → barge-in；直接说话 → 叠话打断；听写热键同样打断
                    while pipe.is_active():
                        c = stream.get(timeout=0.05)
                        if dictating():
                            print("\n● 听写打断播报")
                            pipe.cancel()
                            pipe.wait()
                            break
                        if c is None:
                            continue
                        raw = getattr(c, "raw", None)
                        cand = None
                        if gate is not None and raw is not None:
                            res = gate.feed_mic(raw)
                            if res is None:
                                continue  # 延迟标定期（仅首次播报头几秒）
                            res_agc = gate.norm(res)
                            hit_kws = kws_barge.feed(res_agc)
                            if not hit_kws and talk_enabled:
                                # 后台静默收音：播报不停，收完整句再识别+判定
                                utt = gate.step(res, res_agc)
                                if utt is not None:
                                    peak = float(np.abs(utt).max()) or 1.0
                                    cand = self.asr.transcribe(
                                        (utt / peak * 0.6).astype(np.float32),
                                        cfg["audio"]["sample_rate"],
                                    )
                                    print(f"\n  [后台听到] {cand}")
                        else:
                            hit_kws = kws_barge.feed(c)
                            if (not hit_kws and talk_enabled and dt is not None
                                    and dt.feed(raw_rms(c), pipe.player.out_rms,
                                                dt.vad_prob(c))):
                                print(f"\n● 叠话候选（mic {dt.last_mic:.4f} > "
                                      f"阈 {dt.last_thr:.4f}），暂停判定...")
                                cand = barge_candidate(pipe, last_q)
                                if cand is None:
                                    dt.reset()
                        if hit_kws:
                            print("\n● 打断")
                            pipe.cancel()
                            pipe.wait()
                            listening = True
                            followup = False
                            break
                        if not cand:
                            continue
                        # 判定期间播报继续，确认是对助手说的才打断
                        if not judge.is_directed(cand, last_q, speaking=True,
                                                 default=False):
                            print("  （环境人声，忽略，播报未中断）")
                            false_cands += 1
                            if false_cands >= 5:
                                talk_enabled = False
                                print("  [叠话] 误报过多，本轮播报停用"
                                      "（打断请喊唤醒词）")
                            continue
                        print("● 确认打断")
                        pipe.cancel()
                        pipe.wait()
                        listening = True
                        followup = True
                        # 告退句往往不足 4 字（"退下吧"），豁免长度门槛，
                        # 否则会被丢掉、白等一轮追问才收摊
                        if not judge.is_stop(cand) and (
                                len(cand) >= 4 or judge.is_dismiss(cand)):
                            pending_text = cand  # 听清的指令直接用，不用重说
                        break
                    if not listening:
                        pipe.wait()
                        if (followup_s > 0 and self.wake_enabled
                                and not dictating() and not dismissed):
                            listening = True
                            followup = True
                        else:
                            print("（告退）待机中...\n" if dismissed else "待机中...\n")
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
