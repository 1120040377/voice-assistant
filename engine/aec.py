"""回声消除（AEC）：分块频域 NLMS 自适应滤波（PBFDAF），纯 numpy。

用途：播报期间从麦克风信号里减掉自己的回声，残差上跑 VAD 即可判断
"有人在叠着说话"——检测级需求（不求通话级音质）。

原理：把扬声器→麦克风的回声路径建模成 FIR 滤波器，按 128 采样块、
频域分块（overlap-save）自适应逼近。NLMS 归一化步长 + 梯度约束，
默认 25 个分块覆盖 200ms 回声尾（含设备缓冲延迟 + 房间混响）。

纯线性模型：笔记本扬声器过载的非线性部分消不掉，作为残差底噪存在，
检测门限据此标定（见 residual_floor 的在线学习）。
"""
import numpy as np


class PBFDAF:
    """Partitioned-Block Frequency-Domain Adaptive Filter（NLMS）。

    process(x, d) 逐块喂参考 x（将要出声的信号）与麦克风 d，
    返回残差 e = d - 估计回声。块大小固定 block 采样。
    """

    def __init__(self, partitions: int = 25, block: int = 128,
                 mu: float = 0.3, eps: float = 1e-6, reg_scale: float = 0.1):
        self.P = partitions
        self.B = block
        self.mu = mu
        self.eps = eps
        self.reg_scale = reg_scale  # 谱均值正则：抑制谱谷 bin 的噪声驱动更新
        bins = block + 1
        self.X = np.zeros((partitions, bins), dtype=np.complex128)
        self.H = np.zeros((partitions, bins), dtype=np.complex128)
        self.x_last = np.zeros(block)
        self.power = np.zeros(bins)
        self.ref_peak = 0.0  # 参考能量滚动峰值：静音段冻结自适应防发散

    def process(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        xb = np.concatenate([self.x_last, x])
        self.x_last = x.astype(np.float64, copy=True)
        Xf = np.fft.rfft(xb)
        self.X[1:] = self.X[:-1]
        self.X[0] = Xf

        y = np.fft.irfft((self.H * self.X).sum(axis=0))[self.B:]
        e = d - y

        # 静音段冻结自适应：语音参考的间隙里归一化功率趋零，
        # 步长会爆炸导致发散（实测 TTS 语音 ERLE 直接转负）
        # 绝对下限 1e-6 挡冷启动：数字静音的抖动噪声能量 ~1e-12，
        # 若只用相对阈值，首块峰值=自身，归一化分母趋零 → H 瞬间爆炸
        xp = float(np.mean(x ** 2))
        self.ref_peak = max(self.ref_peak * 0.999, xp)
        if xp < max(self.ref_peak * 1e-4, 1e-6):
            return e

        # NLMS 归一化：按滤波器输入窗内全部分块的逐 bin 总功率
        # （只用当前块功率近似会在语音能量骤降时对旧分块过步长 → 发散）
        X2 = np.sum(np.abs(self.X) ** 2, axis=0)
        Ef = np.fft.rfft(np.concatenate([np.zeros(self.B), e]))
        reg = self.reg_scale * float(np.mean(X2)) + self.ref_peak * self.B * self.eps
        G = self.mu * Ef / (X2 + reg + 1e-12)
        grad = np.conj(self.X) * G[None, :]
        # 梯度约束：每个分块的冲激响应只允许前半（overlap-save 正确性）
        g = np.fft.irfft(grad, axis=1)
        g[:, self.B:] = 0.0
        self.H += np.fft.rfft(g, axis=1)
        return e

    def erle_db(self, d: np.ndarray, e: np.ndarray) -> float:
        """一段音频的消除量（dB）：mic 能量 / 残差能量。"""
        pd = float(np.mean(np.asarray(d) ** 2)) + 1e-12
        pe = float(np.mean(np.asarray(e) ** 2)) + 1e-12
        return 10.0 * np.log10(pd / pe)


class EchoCanceller:
    """引擎侧封装：参考信号环形缓冲（对齐用）+ 逐块消除。

    play 侧把即将出声的 16k 音频 feed_ref()；capture 侧逐块 cancel()。
    delay_blocks 为播放到麦克风的粗对齐延迟（块数），标定脚本测得后配置；
    滤波器 200ms 尾长可吸收 ±几十毫秒的标定误差。
    """

    def __init__(self, block: int = 128, partitions: int = 25,
                 delay_blocks: int = 0):
        self.block = block
        self.f = PBFDAF(partitions=partitions, block=block)
        self.delay_blocks = delay_blocks
        self._ref = [np.zeros(block)] * delay_blocks

    def feed_ref(self, audio_16k: np.ndarray):
        a = np.asarray(audio_16k, dtype=np.float64)
        for i in range(0, len(a) - self.block + 1, self.block):
            self._ref.append(a[i : i + self.block])

    def cancel(self, mic_block: np.ndarray) -> np.ndarray:
        ref = self._ref.pop(0) if self._ref else np.zeros(self.block)
        return self.f.process(ref, np.asarray(mic_block, dtype=np.float64))
