"""DTLN-aec：深度学习回声消除（onnxruntime 推理），能吃非线性/时变增益路径。

来源：breizhn/DTLN-aec（MIT，AEC Challenge 出身），512 单元两级模型：
  级1 频域：mic 幅度谱 + loopback 幅度谱 → 抑制掩码（LSTM 带状态）
  级2 时域：掩码后波形 + loopback 波形 → 精修输出（LSTM 带状态）
块长 512、步进 128 @16k（8ms 一跳，输出相对输入固有延迟 24ms）。
TFLite 官方模型已离线转 ONNX（数值校验误差 <4e-6），models/dtln_aec/。

输出即"近端人声估计"：回声被压掉、用户声音保留——既可做打断检测，
也可直接送 ASR（保话头）。
"""
from pathlib import Path

import numpy as np


class DTLNAec:
    BLOCK = 512
    SHIFT = 128

    def __init__(self, model_dir: str | Path):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1  # 单跳计算量小，多线程反而抖
        opt.log_severity_level = 3
        d = Path(model_dir)
        self.s1 = ort.InferenceSession(str(d / "dtln_aec_512_1.onnx"),
                                       opt, providers=["CPUExecutionProvider"])
        self.s2 = ort.InferenceSession(str(d / "dtln_aec_512_2.onnx"),
                                       opt, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        z = np.zeros((1, 2, 512, 2), dtype=np.float32)
        self.states_1 = z.copy()
        self.states_2 = z.copy()
        self.in_buf = np.zeros(self.BLOCK, dtype=np.float32)
        self.lpb_buf = np.zeros(self.BLOCK, dtype=np.float32)
        self.out_buf = np.zeros(self.BLOCK, dtype=np.float32)

    def process(self, mic_shift: np.ndarray, lpb_shift: np.ndarray) -> np.ndarray:
        """喂一跳（128 采样）的麦克风与 loopback（播放参考），返回一跳残差。"""
        s = self.SHIFT
        self.in_buf[:-s] = self.in_buf[s:]
        self.in_buf[-s:] = mic_shift
        self.lpb_buf[:-s] = self.lpb_buf[s:]
        self.lpb_buf[-s:] = lpb_shift

        in_fft = np.fft.rfft(self.in_buf).astype(np.complex64)
        in_mag = np.abs(in_fft)[None, None, :].astype(np.float32)
        lpb_mag = np.abs(np.fft.rfft(self.lpb_buf))[None, None, :].astype(np.float32)

        mask, self.states_1 = self.s1.run(None, {
            "input_3": in_mag, "input_4": lpb_mag, "input_5": self.states_1,
        })
        est = np.fft.irfft(in_fft * mask.squeeze()).astype(np.float32)

        out, self.states_2 = self.s2.run(None, {
            "input_6": est[None, None, :],
            "input_7": self.lpb_buf[None, None, :],
            "input_8": self.states_2,
        })

        self.out_buf[:-s] = self.out_buf[s:]
        self.out_buf[-s:] = 0.0
        self.out_buf += out.squeeze()
        return self.out_buf[:s].copy()
