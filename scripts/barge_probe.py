"""播报中打断诊断：同一段真机录音上对比两条检测路径。

流程：播放 [白噪 1.5s（测延迟）+ TTS 语音 ~18s]，全程录音；
结束后离线复算：
  A 路（现状）：AGC 后 mic → kws_barge(0.12)   —— 引擎当前路径
  B 路（新）  ：DTLN 残差 → AGC → kws(0.12/0.25) + silero VAD
逐秒打印两路的检出与能量，播放期间请喊 2~3 次"大包大包"。

用法：.venv\Scripts\python scripts\barge_probe.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.aec_dtln import DTLNAec
from engine.audio.capture import _AGC
from engine.config import load_config

SR, PLAY_SR, CAP_SR = 16000, 24000, 48000
NOISE_S = 1.5
rng = np.random.default_rng(11)


def build_ref():
    import soundfile as sf

    parts = []
    for w in sorted((ROOT / "assets" / "ack_cache").glob("*.wav")):
        data, sr = sf.read(w, dtype="float64")
        parts.append(np.interp(np.arange(0, len(data), sr / SR),
                               np.arange(len(data)), data))
    speech = np.concatenate(parts * 8)
    if "--dense" in sys.argv:
        # 剪掉静音段拼成连续密集语音：模拟讲故事的回声密度（引擎实际场景）
        env = np.convolve(np.abs(speech), np.ones(512) / 512, mode="same")
        speech = speech[env > 0.02]
    speech = speech[: 18 * SR]
    noise = rng.standard_normal(int(NOISE_S * SR)) * 0.15
    return np.concatenate([noise, speech])


def record_while_playing(ref16):
    import sounddevice as sd

    play = np.interp(np.arange(0, len(ref16), SR / PLAY_SR),
                     np.arange(len(ref16)), ref16) * 0.85
    frames = []
    stream = sd.InputStream(samplerate=CAP_SR, channels=1, dtype="float32",
                            latency="high",
                            callback=lambda d, *a: frames.append(d[:, 0].copy()))
    stream.start()
    time.sleep(0.3)
    print(">>> 播放开始，请在播报声中喊 2~3 次「大包大包」 <<<")
    sd.play(play.astype(np.float32), samplerate=PLAY_SR)
    sd.wait()
    time.sleep(0.5)
    stream.stop()
    stream.close()
    raw = np.concatenate(frames).astype(np.float64)
    return raw[: len(raw) // 3 * 3].reshape(-1, 3).mean(axis=1)


def xcorr_delay(ref_seg, mic, max_lag_s=1.5):
    n = 1 << int(np.ceil(np.log2(len(mic) + len(ref_seg))))
    c = np.fft.irfft(np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref_seg, n)), n)
    return int(np.argmax(np.abs(c[: int(max_lag_s * SR)])))


def main():
    from engine.wakeword import WakeWordDetector
    from silero_vad import load_silero_vad
    import torch

    cfg = load_config()
    ref = build_ref()
    mic = record_while_playing(ref)
    d = xcorr_delay(ref[: int(NOISE_S * SR)], mic)
    print(f"\n延迟 {d} 采样（{d/SR*1000:.0f}ms）")
    mic_al = mic[d: d + len(ref)]
    n = min(len(mic_al), len(ref)) // 128 * 128
    mic_al, ref_al = mic_al[:n], ref[:n]

    # B 路：DTLN 残差
    aec = DTLNAec(ROOT / "models" / "dtln_aec")
    res = np.zeros(n)
    for i in range(n // 128):
        s = slice(i * 128, (i + 1) * 128)
        res[s] = aec.process(mic_al[s].astype(np.float32),
                             ref_al[s].astype(np.float32))

    # 检测器：A 路喂 AGC 后的原始 mic；B 路喂 AGC 后的残差
    kws_a = WakeWordDetector(cfg, threshold=0.12)
    kws_b12 = WakeWordDetector(cfg, threshold=0.12)
    kws_b25 = WakeWordDetector(cfg, threshold=0.25)
    vad = load_silero_vad()
    agc_a, agc_b = _AGC(), _AGC()

    hits_a, hits_b12, hits_b25 = [], [], []
    vad_secs = {}
    for i in range(n // 512):
        s = slice(i * 512, (i + 1) * 512)
        t = i * 512 / SR
        ca = agc_a(mic_al[s].astype(np.float32))
        cb = agc_b(res[s].astype(np.float32))
        if kws_a.feed(ca):
            hits_a.append(t)
        if kws_b12.feed(cb):
            hits_b12.append(t)
        if kws_b25.feed(cb):
            hits_b25.append(t)
        p = vad(torch.from_numpy(cb), SR).item()
        sec = int(t)
        vad_secs[sec] = max(vad_secs.get(sec, 0.0), p)

    print("\n逐秒：残差RMS | 残差VAD峰值（>0.6≈有人声）")
    for sec in range(n // SR):
        s = slice(sec * SR, (sec + 1) * SR)
        r = np.sqrt(np.mean(res[s] ** 2))
        print(f"  t={sec:2d}s  res {r:.5f}  vad {vad_secs.get(sec, 0):.2f}")

    fmt = lambda h: ", ".join(f"{t:.1f}s" for t in h) if h else "无"
    print(f"\nA 路（现状 AGC mic, 0.12）唤醒词检出: {fmt(hits_a)}")
    print(f"B 路（DTLN 残差, 0.12）    唤醒词检出: {fmt(hits_b12)}")
    print(f"B 路（DTLN 残差, 0.25）    唤醒词检出: {fmt(hits_b25)}")

    # 落盘 + ASR 识别残差：分辨残差里是用户人声还是回声泄漏
    import soundfile as sf

    out = ROOT / "outputs"
    sf.write(out / "probe_mic.wav", mic_al, SR)
    sf.write(out / "probe_res.wav", res / max(1e-6, np.abs(res).max()) * 0.6, SR)
    print("\n已保存 outputs/probe_mic.wav / probe_res.wav")
    print("ASR 识别残差内容（加载 SenseVoice...）：")
    from engine.asr.recognizer import Recognizer

    asr = Recognizer(cfg["asr"]["model"])
    norm = res / max(1e-6, np.abs(res).max()) * 0.6
    for a, b in ((0, 6), (6, 12), (12, n // SR)):
        text = asr.transcribe(norm[a * SR: b * SR].astype(np.float32), SR)
        print(f"  [{a:2d}-{b:2d}s] {text}")


if __name__ == "__main__":
    main()
