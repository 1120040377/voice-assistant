"""AEC 离线仿真（路线 A 第一步验收门槛）：合成房间 + 真实 TTS 语音，
不碰声卡。达标线：白噪 ERLE>15dB、语音 ERLE>10dB、叠话残差比>3x、单块<2ms。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.aec import PBFDAF

SR, B = 16000, 128
rng = np.random.default_rng(7)


def room_ir(delay_ms=40, tail_ms=75, coupling=0.02):
    """合成回声路径：纯延迟 + 指数衰减随机反射。"""
    delay = int(SR * delay_ms / 1000)
    tail = int(SR * tail_ms / 1000)
    h = np.zeros(delay + tail)
    t = np.arange(tail)
    h[delay:] = rng.standard_normal(tail) * np.exp(-t / (tail / 5))
    h[delay] = 1.0  # 直达声
    return h * coupling / np.max(np.abs(h))


def echo_of(ref, h):
    return np.convolve(ref, h)[: len(ref)]


def run_aec(ref, mic):
    f = PBFDAF()
    out = np.zeros_like(mic)
    n = len(ref) // B
    t0 = time.perf_counter()
    for i in range(n):
        s = slice(i * B, (i + 1) * B)
        out[s] = f.process(ref[s], mic[s])
    per_block_ms = (time.perf_counter() - t0) / n * 1000
    return out, per_block_ms


def tail_erle(mic, res, frac=0.5):
    """收敛后（后半段）的消除量。"""
    n = int(len(mic) * frac)
    pd = np.mean(mic[-n:] ** 2) + 1e-12
    pe = np.mean(res[-n:] ** 2) + 1e-12
    return 10 * np.log10(pd / pe)


def load_speech_16k(seconds: int = 8) -> np.ndarray:
    """真实 TTS 语音（ack 缓存 24k → 线性插值到 16k），循环拼到指定秒数。"""
    import soundfile as sf

    wavs = sorted((ROOT / "assets" / "ack_cache").glob("*.wav"))
    parts = []
    for w in wavs:
        data, sr = sf.read(w, dtype="float64")
        x = np.interp(np.arange(0, len(data), sr / SR),
                      np.arange(len(data)), data)
        parts.append(x)
    speech = np.concatenate(parts)
    reps = int(np.ceil(seconds * SR / len(speech)))
    return np.tile(speech, reps)[: seconds * SR]


def active_erle(mic, res, noise, tail_s=8):
    """尾段里"回声活跃"样本上的消除量（静音段没有回声可消，不该计入）。"""
    m, r = mic[-tail_s * SR:], res[-tail_s * SR:]
    env = np.convolve(np.abs(m), np.ones(256) / 256, mode="same")
    mask = env > 3 * noise
    pd = np.mean(m[mask] ** 2) + 1e-12
    pe = np.mean(r[mask] ** 2) + 1e-12
    return 10 * np.log10(pd / pe)


h = room_ir()
noise_floor = 3e-4

# 1) 白噪参考：线性路径的收敛上限
ref = rng.standard_normal(8 * SR) * 0.2
mic = echo_of(ref, h) + rng.standard_normal(8 * SR) * noise_floor
res, ms = run_aec(ref, mic)
erle_noise = tail_erle(mic, res)
print(f"[1] 白噪参考   ERLE {erle_noise:5.1f} dB   （门槛 >15）  单块 {ms:.2f}ms")
assert erle_noise > 15, "白噪 ERLE 不达标"

# 2) 真实 TTS 语音参考（带静音段、能量起伏，更接近实战）；24s 给足收敛时间，
#    ERLE 只在回声活跃段上计量（静音段无回声可消）
speech = load_speech_16k(24)
mic_s = echo_of(speech, h) + rng.standard_normal(len(speech)) * noise_floor
res_s, ms_s = run_aec(speech, mic_s)
erle_speech = active_erle(mic_s, res_s, noise_floor)
print(f"[2] TTS 语音   ERLE {erle_speech:5.1f} dB   （门槛 >10，活跃段）  单块 {ms_s:.2f}ms")
assert erle_speech > 10, "语音 ERLE 不达标"

# 3) 叠话可检测性：收敛后（尾段）叠一段"用户人声"（倒放语音，能量≈回声量级×1.5）
user = np.zeros_like(speech)
seg = load_speech_16k()[: 2 * SR][::-1].copy()
overlay = slice(20 * SR, 22 * SR)
user[overlay] = seg * (np.sqrt(np.mean(echo_of(speech, h)[overlay] ** 2))
                       / (np.sqrt(np.mean(seg ** 2)) + 1e-12)) * 1.5
mic_dt = echo_of(speech, h) + user + rng.standard_normal(len(speech)) * noise_floor
res_dt, _ = run_aec(speech, mic_dt)
quiet = np.sqrt(np.mean(res_s[overlay] ** 2))            # 同窗纯回声残差
talk = np.sqrt(np.mean(res_dt[overlay] ** 2))            # 叠话期残差
ratio = talk / (quiet + 1e-12)
print(f"[3] 叠话残差比 {ratio:5.1f}x（门槛 >3；人声能量≈回声×1.5）")
assert ratio > 3, "叠话不可检测"

# 4) 实时性
assert ms < 2 and ms_s < 2, "单块耗时超预算（8ms 实时窗）"
print(f"[4] 实时性 OK（预算 8ms/块）")

print("\nAEC 离线仿真全部达标")
