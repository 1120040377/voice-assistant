"""DTLN-aec 离线仿真：专测"时变增益+软削波"路径（真机 DSP 特性，线性 AEC 死穴）。

门槛：时变路径 ERLE>10dB、叠话残差比>3x、单跳<8ms。同场给 PBFDAF 对照。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.aec import PBFDAF
from engine.aec_dtln import DTLNAec

SR, SHIFT = 16000, 128
rng = np.random.default_rng(7)


def load_speech(seconds=20):
    import soundfile as sf

    parts = []
    for w in sorted((ROOT / "assets" / "ack_cache").glob("*.wav")):
        data, sr = sf.read(w, dtype="float64")
        parts.append(np.interp(np.arange(0, len(data), sr / SR),
                               np.arange(len(data)), data))
    s = np.concatenate(parts)
    return np.tile(s, int(np.ceil(seconds * SR / len(s))))[: seconds * SR]


def room_ir(delay_ms=40, tail_ms=75, coupling=0.05):
    delay, tail = int(SR * delay_ms / 1000), int(SR * tail_ms / 1000)
    h = np.zeros(delay + tail)
    t = np.arange(tail)
    h[delay:] = rng.standard_normal(tail) * np.exp(-t / (tail / 5))
    h[delay] = 1.0
    return h * coupling / np.max(np.abs(h))


def dsp_path(ref, h):
    """真机 DSP 模拟：线性房间 → 慢时变增益（0.5Hz, 0.6~1.4）→ 软削波。"""
    echo = np.convolve(ref, h)[: len(ref)]
    t = np.arange(len(ref)) / SR
    g = 1.0 + 0.4 * np.sin(2 * np.pi * 0.5 * t)
    return np.tanh(echo * g / 0.02) * 0.02  # 软削波拐点≈回声峰值量级


def run(aec, ref, mic):
    res = np.zeros_like(mic)
    n = len(ref) // SHIFT
    t0 = time.perf_counter()
    if isinstance(aec, DTLNAec):
        for i in range(n):
            s = slice(i * SHIFT, (i + 1) * SHIFT)
            res[s] = aec.process(mic[s].astype(np.float32),
                                 ref[s].astype(np.float32))
    else:
        for i in range(n):
            s = slice(i * SHIFT, (i + 1) * SHIFT)
            res[s] = aec.process(ref[s], mic[s])
    return res, (time.perf_counter() - t0) / n * 1000


def erle_active(mic, res, s0):
    m, r = mic[s0:], res[s0:]
    env = np.convolve(np.abs(m), np.ones(256) / 256, mode="same")
    mask = env > 3 * np.percentile(env, 20)
    return 10 * np.log10((np.mean(m[mask] ** 2) + 1e-12) /
                         (np.mean(r[mask] ** 2) + 1e-12))


speech = load_speech(20)
h = room_ir()
noise = 2e-4
half = len(speech) // 2

# --- 时变+非线性路径（真机 DSP 模拟）---
mic_tv = dsp_path(speech, h) + rng.standard_normal(len(speech)) * noise
res_d, ms_d = run(DTLNAec(ROOT / "models" / "dtln_aec"), speech, mic_tv)
res_p, _ = run(PBFDAF(), speech, mic_tv)
e_d, e_p = erle_active(mic_tv, res_d, half), erle_active(mic_tv, res_p, half)
print(f"[1] 时变增益+软削波   DTLN {e_d:5.1f} dB（门槛 >10） | PBFDAF 对照 {e_p:5.1f} dB")
assert e_d > 10, "DTLN 时变路径不达标"

# --- 叠话可检测性（同路径，叠入能量≈回声×1.5 的"人声"）---
user = np.zeros_like(speech)
seg = load_speech(4)[: 3 * SR][::-1].copy()
ov = slice(15 * SR, 18 * SR)
echo_rms = np.sqrt(np.mean(dsp_path(speech, h)[ov] ** 2))
user[ov] = seg * echo_rms / (np.sqrt(np.mean(seg ** 2)) + 1e-12) * 1.5
mic_dt = dsp_path(speech, h) + user + rng.standard_normal(len(speech)) * noise
res_dt, _ = run(DTLNAec(ROOT / "models" / "dtln_aec"), speech, mic_dt)
quiet = np.sqrt(np.mean(res_d[ov] ** 2))
talk = np.sqrt(np.mean(res_dt[ov] ** 2))
print(f"[2] 叠话残差比 {talk / (quiet + 1e-12):5.1f}x（门槛 >3）")
assert talk / (quiet + 1e-12) > 3, "叠话不可检测"

# --- 保真：残差与真实人声的相关（话头可用性参考）---
corr = np.corrcoef(res_dt[ov], user[ov])[0, 1]
print(f"[3] 残差与叠入人声相关系数 {corr:.2f}（越高话头越可用）")

# --- 实时性 ---
print(f"[4] 单跳 {ms_d:.2f}ms（预算 8ms）")
assert ms_d < 8, "单跳超实时预算"

print("\nDTLN-aec 离线仿真全部达标")
