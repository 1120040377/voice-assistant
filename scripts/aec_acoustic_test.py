"""AEC 真机声学测试：白噪前导/结尾（互相关无歧义 + 测时钟漂移）+
非平铺语音段，扫描对齐偏移取最优，报真实 ERLE。

会从扬声器出声约 10 秒。建议安静环境；后半段可开口说话目测叠话残差。
用法：.venv\Scripts\python scripts\aec_acoustic_test.py [--dtln]
    --dtln  用 DTLN-aec（深度模型）替代 PBFDAF（线性滤波）
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.aec import PBFDAF

SR, B, PLAY_SR, CAP_SR = 16000, 128, 24000, 48000
NOISE_S = 1.5
rng = np.random.default_rng(3)


def build_ref():
    """16k 参考：白噪 1.5s + ack 语音串×2（不平铺）+ 白噪 1.5s。"""
    import soundfile as sf

    parts = []
    for w in sorted((ROOT / "assets" / "ack_cache").glob("*.wav")):
        data, sr = sf.read(w, dtype="float64")
        parts.append(np.interp(np.arange(0, len(data), sr / SR),
                               np.arange(len(data)), data))
    speech = np.concatenate(parts * 2)
    noise = rng.standard_normal(int(NOISE_S * SR)) * 0.15
    return np.concatenate([noise, speech, noise])


def record_while_playing(ref16):
    """播放（16k→24k 插值）+ 48k 原始采集（无 AGC），返回 16k mic。"""
    import sounddevice as sd

    play = np.interp(np.arange(0, len(ref16), SR / PLAY_SR),
                     np.arange(len(ref16)), ref16) * 0.85
    frames = []
    overflows = [0]

    def cb(indata, _f, status, *_):
        if status:
            overflows[0] += 1
        frames.append(indata[:, 0].copy())

    # latency='high'：抗输入丢帧（丢帧会切碎时间轴，AEC 对齐直接报废）
    stream = sd.InputStream(samplerate=CAP_SR, channels=1, dtype="float32",
                            latency="high", callback=cb)
    stream.start()
    time.sleep(0.3)
    sd.play(play.astype(np.float32), samplerate=PLAY_SR)
    sd.wait()
    time.sleep(0.5)
    stream.stop()
    stream.close()
    print(f"  采集 overflow 次数：{overflows[0]}")
    raw = np.concatenate(frames).astype(np.float64)
    n = len(raw) // 3 * 3
    return raw[:n].reshape(-1, 3).mean(axis=1)


def xcorr_delay(ref_seg, mic, search_from=0, max_lag_s=1.5):
    n = 1 << int(np.ceil(np.log2(len(mic) + len(ref_seg))))
    c = np.fft.irfft(np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref_seg, n)), n)
    lo, hi = search_from, search_from + int(max_lag_s * SR)
    return lo + int(np.argmax(np.abs(c[lo:hi])))


USE_DTLN = "--dtln" in sys.argv


def run_aec(ref, mic_aligned):
    res = np.zeros_like(ref)
    if USE_DTLN:
        from engine.aec_dtln import DTLNAec

        f = DTLNAec(ROOT / "models" / "dtln_aec")
        for i in range(len(ref) // B):
            s = slice(i * B, (i + 1) * B)
            res[s] = f.process(mic_aligned[s].astype(np.float32),
                               ref[s].astype(np.float32))
    else:
        f = PBFDAF()
        for i in range(len(ref) // B):
            s = slice(i * B, (i + 1) * B)
            res[s] = f.process(ref[s], mic_aligned[s])
    return res


def erle_active(mic, res, s0, s1):
    m, r = mic[s0:s1], res[s0:s1]
    env = np.convolve(np.abs(m), np.ones(256) / 256, mode="same")
    mask = env > 3 * np.percentile(env, 20)
    if mask.sum() < SR // 4:
        return float("nan")
    return 10 * np.log10((np.mean(m[mask] ** 2) + 1e-12) /
                         (np.mean(r[mask] ** 2) + 1e-12))


def main():
    ref = build_ref()
    print(f"开始：播放 {len(ref)/SR:.0f}s 并录音（后半段可说话目测叠话）...")
    mic = record_while_playing(ref)

    n_noise = int(NOISE_S * SR)
    # 头部白噪定延迟（白噪自相关尖锐，无周期歧义）
    d1 = xcorr_delay(ref[:n_noise], mic)
    # 尾部白噪再测：搜索窗以"期望位置 ± 0.5s"为中心（v2 的窗没罩住真实峰）
    tail_pos = len(ref) - n_noise
    d2_abs = xcorr_delay(ref[-n_noise:], mic,
                         search_from=max(0, tail_pos + d1 - SR // 2),
                         max_lag_s=1.0)
    drift = d2_abs - tail_pos - d1
    print(f"延迟：头部 {d1} 采样（{d1/SR*1000:.0f}ms），"
          f"全程漂移 {drift} 采样（{drift/SR*1000:+.0f}ms）")

    best = (None, -99)
    for off in (d1 - B, d1 - B // 2, d1, d1 + B // 2, d1 + B):
        if off < 0 or off + len(ref) > len(mic):
            continue
        res = run_aec(ref, mic[off: off + len(ref)])
        e = erle_active(mic[off: off + len(ref)], res,
                        len(ref) // 2, len(ref) - n_noise)
        if e > best[1]:
            best = (off, e)
        print(f"  对齐偏移 {off - d1:+5d}: 语音段 ERLE {e:5.1f} dB")

    off, erle = best
    res = run_aec(ref, mic[off: off + len(ref)])
    print("\n逐秒 mic/残差（最优对齐）：")
    for sec in range(len(ref) // SR):
        s = slice(sec * SR, (sec + 1) * SR)
        m = np.sqrt(np.mean(mic[off:][s.start:s.stop] ** 2))
        r = np.sqrt(np.mean(res[s] ** 2))
        print(f"  t={sec:2d}s  mic {m:.5f} → res {r:.5f}  "
              f"消除 {20*np.log10(m/(r+1e-12)+1e-12):5.1f} dB")
    print(f"\n收敛后语音段 ERLE：{erle:.1f} dB（接入门槛 >8）")


if __name__ == "__main__":
    main()
