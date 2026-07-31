"""静默期说话检测：播报的静默时段（LLM 思考期、TTS 合成间隙、句间停顿）
发现有人开口就触发打断候选。

为什么只测静默期：扬声器出声时麦克风里回声占主导，"能量超预测回声"的
比较在实机上不可靠——AGC 增益异步变化导致原始能量还原有竞态误差，
扬声器→麦克风耦合又随音量非线性（v2 实测误报差一个数量级，
反复暂停判定造成播报卡顿）。出声期间的打断交给唤醒词检测（抗回声）。

静默期判定 = silero VAD 人声概率 + 能量盖过环境底噪 + 持续时长。
环境底噪由待机期 observe_quiet() 持续学习（下包络 EMA）。
判定逻辑纯标量，可注入数值做逻辑测试。
"""
import numpy as np


class DoubleTalkDetector:
    def __init__(self, chunk_ms: int = 32, min_ms: int = 300,
                 ref_window_ms: int = 500, min_rms: float = 8e-4,
                 vad_threshold: float = 0.6, noise_floor_ratio: float = 3.0):
        self.chunk_ms = chunk_ms
        self.min_ms = min_ms
        self.min_rms = min_rms
        self.vad_threshold = vad_threshold
        self.floor_ratio = noise_floor_ratio
        self._ref_len = max(1, ref_window_ms // chunk_ms)
        self.noise_floor: float | None = None  # 环境底噪（待机期学习）
        self._vad = None
        self.reset()
        self.last_mic = 0.0
        self.last_thr = 0.0

    def reset(self):
        """每次播报开始/候选判定结束时调用：清计数与参考窗，保留底噪。"""
        self._refs: list[float] = []
        self._talk_ms = 0
        if self._vad is not None:
            self._vad.reset_states()

    def vad_prob(self, chunk: np.ndarray) -> float:
        """silero 人声概率。chunk 为 512 采样 @16k 的后 AGC 块。"""
        import torch

        if self._vad is None:
            from silero_vad import load_silero_vad

            self._vad = load_silero_vad()
        return self._vad(torch.from_numpy(chunk), 16000).item()

    def _floor(self) -> float:
        return max(self.min_rms, (self.noise_floor or 0.0) * self.floor_ratio)

    def observe_quiet(self, mic_rms: float):
        """待机期喂（去 AGC 的）能量，学环境底噪：下包络快降慢升，人声样本自然被拒。"""
        f = self.noise_floor
        if f is None or mic_rms < f:
            self.noise_floor = mic_rms if f is None else 0.9 * f + 0.1 * mic_rms
        elif mic_rms < f * 2:
            self.noise_floor = f + 0.02 * (mic_rms - f)

    def feed(self, mic_rms: float, ref_rms: float, speech_prob: float = 1.0) -> bool:
        """喂一块的（去 AGC）麦克风 RMS、播放 RMS 与人声概率，返回是否确认有人说话。

        参考窗取近 500ms 最大：扬声器刚停时回声还有百毫秒级拖尾，
        窗口滑空之前一律视作"出声期"不检测。
        """
        self._refs.append(ref_rms)
        if len(self._refs) > self._ref_len:
            self._refs.pop(0)
        if max(self._refs) > 1e-3:
            # 出声期（含回声拖尾）：不做能量判定，打断交给唤醒词
            self._talk_ms = 0
            self.last_mic, self.last_thr = mic_rms, float("inf")
            return False

        threshold = self._floor()
        talking = speech_prob >= self.vad_threshold and mic_rms > threshold
        self.last_mic, self.last_thr = mic_rms, threshold
        self._talk_ms = self._talk_ms + self.chunk_ms if talking else 0
        return self._talk_ms >= self.min_ms
