"""AEC 门：把 DTLN-aec 接进主循环的胶水层（播报期"直接说话打断"的核心）。

数据流（仅播报期间活跃）：
  播放线程 ref_tap(24k块) → 2/3 重采样 → 参考流（绝对采样索引）
  主循环 feed_mic(512 原始16k块) → 按已标定延迟对齐取参考 → DTLN → 残差
  残差 → AGC 归一 → silero VAD + 原始能量门限 → 持续判定"有人说话"
  （残差同时喂唤醒词检测器：残差上喊唤醒词的检出率远高于原始信号）

延迟标定：首次播报自动做——缓冲开头几秒 (mic, ref) 互相关，白噪级精度；
标定期内不做检测（一次性代价）。延迟跨播报缓存；每次播报/暂停恢复
调 start() 重置时间轴与模型状态（保留延迟）。

真机实测依据（scripts/barge_probe.py）：连续密集回声下原始信号 KWS 全灭，
DTLN 残差安静时 ~1e-4、人声 0.02~0.07（百倍对比），残差 ASR 可认出唤醒词。
"""
import threading
from pathlib import Path

import numpy as np

from engine.audio.capture import _AGC


class _Resample24to16:
    """24k→16k（每 3 入 2 出：out[2k]=in[3k], out[2k+1]=后两点均值），余数跨块缓存。"""

    def __init__(self):
        self.rem = np.zeros(0, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        data = np.concatenate([self.rem, np.asarray(x, dtype=np.float64)])
        n = len(data) // 3 * 3
        self.rem = data[n:]
        if n == 0:
            return np.zeros(0)
        x3 = data[:n].reshape(-1, 3)
        out = np.empty(len(x3) * 2)
        out[0::2] = x3[:, 0]
        out[1::2] = (x3[:, 1] + x3[:, 2]) / 2
        return out


class _RefStream:
    """带绝对索引的参考流：read 越界补零（静默=没在放音），trim 丢弃已消费历史。"""

    def __init__(self):
        self.buf = np.zeros(0)
        self.offset = 0

    def append(self, x: np.ndarray):
        self.buf = np.concatenate([self.buf, x])

    @property
    def end(self) -> int:
        return self.offset + len(self.buf)

    def read(self, begin: int, n: int) -> np.ndarray:
        out = np.zeros(n)
        b0 = begin - self.offset
        s, e = max(0, b0), min(len(self.buf), b0 + n)
        if e > s:
            out[s - b0: e - b0] = self.buf[s:e]
        return out

    def trim(self, before: int):
        cut = before - self.offset
        if cut > 8192:
            self.buf = self.buf[cut:]
            self.offset = before


class AecGate:
    CHUNK = 512   # 主循环块（32ms@16k）
    HOP = 128     # DTLN 步进

    def __init__(self, cfg: dict):
        from engine.aec_dtln import DTLNAec

        acfg = cfg.get("aec") or {}
        root = Path(cfg["project_root"])
        self.aec = DTLNAec(root / acfg.get("model_dir", "models/dtln_aec"))
        self.min_ms = acfg.get("min_ms", 250)
        self.min_rms = acfg.get("min_rms", 0.004)
        self.vad_th = acfg.get("vad_threshold", 0.6)
        self.end_silence_ms = acfg.get("end_silence_ms", 600)
        self.max_utt_ms = acfg.get("max_utt_ms", 6000)
        fixed = acfg.get("delay_ms")
        self.delay = int(fixed * 16) if fixed else None  # 采样@16k，跨播报缓存
        self.max_delay_s = 1.2
        self._vad = None
        self._lock = threading.Lock()  # 保护 ref/_rs（播放线程 vs 主循环）
        self.agc = _AGC()
        self.last_rms = 0.0
        self.last_prob = 0.0
        from collections import deque

        self._pre = deque(maxlen=32)  # ~1s 残差预缓冲：utterance 话头
        self.start()

    # ---------- 生命周期 ----------

    def start(self):
        """每次播报开始 / 暂停恢复时调用：重置时间轴与模型状态，保留已标定延迟。"""
        with self._lock:
            self._rs = _Resample24to16()
            self.ref = _RefStream()
        self.mic_count = 0
        self.aec.reset()
        if self._vad is not None:
            self._vad.reset_states()
        self._talk_ms = 0
        self._collecting = False
        self._buf: list = []
        self._sil_ms = 0
        self._pre.clear()
        self._calib_mic = [] if self.delay is None else None

    # ---------- 播放线程侧 ----------

    def feed_ref(self, block_24k: np.ndarray):
        with self._lock:
            x = self._rs.process(block_24k)
            if x.size:
                self.ref.append(x)

    # ---------- 主循环侧 ----------

    def feed_mic(self, raw_chunk: np.ndarray) -> np.ndarray | None:
        """喂 512 采样原始 mic 块。返回残差块；延迟标定期返回 None。"""
        if self.delay is None:
            self._calib_mic.append(np.asarray(raw_chunk, dtype=np.float64))
            if not self._try_calibrate():
                return None
            # 标定成功：追帧消化积压（残差丢弃，检测从下一块正常开始）
            backlog = np.concatenate(self._calib_mic)
            self._calib_mic = None
            self._run(backlog[: len(backlog) // self.HOP * self.HOP])
            return None
        return self._run(np.asarray(raw_chunk, dtype=np.float64))

    def _run(self, samples: np.ndarray) -> np.ndarray:
        out = np.empty(len(samples), dtype=np.float32)
        for i in range(0, len(samples), self.HOP):
            begin = self.mic_count - self.delay
            with self._lock:
                ref_hop = self.ref.read(begin, self.HOP)
            out[i: i + self.HOP] = self.aec.process(
                samples[i: i + self.HOP].astype(np.float32),
                ref_hop.astype(np.float32),
            )
            self.mic_count += self.HOP
        with self._lock:
            self.ref.trim(self.mic_count - self.delay - 16000)
        return out

    def _try_calibrate(self) -> bool:
        mic_n = sum(len(c) for c in self._calib_mic)
        if mic_n > 20 * 16000:  # 超长未标定（参考一直静默等场景）：重开
            self.start()
            return False
        with self._lock:
            ref_end = self.ref.end
            ref_seg = self.ref.read(0, min(ref_end, int(2.5 * 16000)))
        # 参考要有实际声音（LLM 思考期参考为空，等 TTS 出声）
        if ref_end < int(1.5 * 16000) or np.sqrt(np.mean(ref_seg ** 2)) < 0.005:
            return False
        if mic_n < len(ref_seg) + 16000 // 2:
            return False
        mic = np.concatenate(self._calib_mic)[: len(ref_seg) + int(self.max_delay_s * 16000)]
        n = 1 << int(np.ceil(np.log2(len(mic) + len(ref_seg))))
        c = np.fft.irfft(np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref_seg, n)), n)
        lag = int(np.argmax(np.abs(c[: int(self.max_delay_s * 16000)])))
        self.delay = lag
        print(f"  [AEC] 延迟标定完成：{lag} 采样（{lag / 16:.0f}ms）")
        return True

    # ---------- 检测 ----------

    def norm(self, residual: np.ndarray) -> np.ndarray:
        """残差 AGC 归一（喂 KWS/VAD 用）。"""
        return self.agc(residual.astype(np.float32))

    def vad_prob(self, chunk: np.ndarray) -> float:
        import torch

        if self._vad is None:
            from silero_vad import load_silero_vad

            self._vad = load_silero_vad()
        return self._vad(torch.from_numpy(chunk), 16000).item()

    def step(self, residual: np.ndarray, residual_agc: np.ndarray) -> np.ndarray | None:
        """后台静默收音：检出人声后不打扰播放，持续收残差直到说完，
        返回整段 utterance（含预缓冲话头）；未说完/没人说话返回 None。
        调用方拿到 utterance 后 ASR+判定，确认是指令才打断播放。"""
        self._pre.append(residual)
        self.last_rms = float(np.sqrt(np.mean(residual ** 2)))
        self.last_prob = self.vad_prob(residual_agc)
        talking = self.last_prob >= self.vad_th and self.last_rms > self.min_rms
        chunk_ms = len(residual) * 1000 // 16000

        if not self._collecting:
            self._talk_ms = self._talk_ms + chunk_ms if talking else 0
            if self._talk_ms >= self.min_ms:
                self._collecting = True
                self._buf = list(self._pre)  # 预缓冲兜住话头
                self._sil_ms = 0
            return None

        self._buf.append(residual)
        self._sil_ms = 0 if talking else self._sil_ms + chunk_ms
        dur_ms = len(self._buf) * chunk_ms
        if self._sil_ms >= self.end_silence_ms or dur_ms >= self.max_utt_ms:
            audio = np.concatenate(self._buf)
            self._collecting = False
            self._buf = []
            self._talk_ms = 0
            return audio
        return None
