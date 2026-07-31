"""麦克风采集：48k 打开设备、软件降采样到 16k。

为什么不直接 16k 采集：Windows 会把 16k 麦克风流路由进驱动的"语音增强"DSP，
其回声消除在扬声器出声时把麦克风信号硬门控成全 0（实测），barge-in 就永远收不到人声。
48k 流走原始路径，无此问题。
"""
import queue
import threading

import numpy as np
import sounddevice as sd


def _decimate(data: np.ndarray, ratio: int) -> np.ndarray:
    """boxcar 抗混叠 + 抽取。48k→16k 时 ratio=3。"""
    n = len(data) // ratio * ratio
    return data[:n].reshape(-1, ratio).mean(axis=1).astype(np.float32)


class Chunk(np.ndarray):
    """AGC 后的音频块；raw 属性携带同一块的原始（pre-AGC）信号。

    是 ndarray 子类，所有把它当普通数组用的消费方（KWS/VAD/ASR/听写）无感；
    回声消除（AEC）需要吃原始信号，从 .raw 取。
    """
    raw = None


def _tag(agc_chunk: np.ndarray, raw: np.ndarray) -> "Chunk":
    c = agc_chunk.view(Chunk)
    c.raw = raw
    return c


class _AGC:
    """软件自动增益：原始通道绕过了驱动 DSP，也就没有了驱动的 AGC，这里补上。
    以滚动峰值为基准把信号拉到目标峰值，增益平滑变化避免呼吸声。"""

    def __init__(self, target_peak: float = 0.30, max_gain: float = 15.0):
        self.target = target_peak
        self.max_gain = max_gain
        self.rolling_peak = 0.02
        self.gain = 1.0  # 最近一次应用的增益（叠话检测用它还原原始能量）

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        peak = float(np.abs(chunk).max()) if chunk.size else 0.0
        # 峰值上升快跟随、下降慢衰减
        if peak > self.rolling_peak:
            self.rolling_peak = 0.7 * self.rolling_peak + 0.3 * peak
        else:
            self.rolling_peak = max(0.995 * self.rolling_peak, 1e-4)
        gain = min(self.max_gain, self.target / max(self.rolling_peak, 1e-4))
        self.gain = gain
        return np.clip(chunk * gain, -1.0, 1.0)


class Recorder:
    def __init__(self, sample_rate: int = 16000, channels: int = 1, device=None,
                 capture_sample_rate: int = 48000):
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        # 采集率必须是目标率的整数倍，否则退回直接按目标率采集
        if capture_sample_rate % sample_rate == 0:
            self.capture_sr = capture_sample_rate
        else:
            self.capture_sr = sample_rate
        self.ratio = self.capture_sr // sample_rate

    def record_push_to_talk(self) -> np.ndarray:
        """回车开始录音，再按回车结束。返回 float32 单声道 [-1,1]（目标采样率）。"""
        frames: list[np.ndarray] = []

        def callback(indata, _frames, _time, _status):
            frames.append(indata[:, 0].copy())

        input("  ▶ 按回车开始说话...")
        stream = sd.InputStream(
            samplerate=self.capture_sr,
            channels=self.channels,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        with stream:
            input("  ● 录音中，说完按回车结束...")
        if not frames:
            return np.zeros(0, dtype=np.float32)
        raw = np.concatenate(frames)
        if self.ratio > 1:
            raw = _decimate(raw, self.ratio)
        # 整段峰值归一（录完一次性处理，无需滚动 AGC）
        peak = float(np.abs(raw).max())
        if 0 < peak < 0.3:
            raw = raw * min(15.0, 0.3 / peak)
        return raw

    def open_stream(self, chunk_ms: int = 32) -> "ChunkStream":
        """常驻小块音频流，供唤醒词/VAD 消费；支持 drain 丢弃积压（播报期间的回声）。"""
        return ChunkStream(
            self.sample_rate, self.channels, self.device, chunk_ms,
            self.capture_sr, self.ratio,
        )


class ChunkStream:
    def __init__(self, sample_rate: int, channels: int, device, chunk_ms: int,
                 capture_sr: int | None = None, ratio: int = 1):
        self.q: "queue.Queue[np.ndarray]" = queue.Queue()
        capture_sr = capture_sr or sample_rate
        # 块大小按采集率算；32ms@48k=1536 采样，降采样后正好 512 采样（silero 要求）
        chunk_samples = int(capture_sr * chunk_ms / 1000)

        agc = self._agc = _AGC()

        def callback(indata, _frames, _time, _status):
            mono = indata[:, 0].copy()
            if ratio > 1:
                mono = _decimate(mono, ratio)
            self.q.put(_tag(agc(mono), mono))

        self.stream = sd.InputStream(
            samplerate=capture_sr,
            channels=channels,
            dtype="float32",
            blocksize=chunk_samples,
            device=device,
            callback=callback,
        )
        self.stream.start()

    @property
    def agc_gain(self) -> float:
        """当前 AGC 增益；chunk 的 RMS 除以它可近似还原设备原始能量。"""
        return self._agc.gain

    def get(self, timeout: float | None = None) -> np.ndarray | None:
        """取一块音频；带 timeout 时超时返回 None（供播报期间轮询 KWS 用）。"""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def __iter__(self):
        while True:
            yield self.q.get()

    def drain(self):
        """清空积压块（播报结束后调用，避免自己的声音触发唤醒/VAD）。"""
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def close(self):
        self.stream.stop()
        self.stream.close()
