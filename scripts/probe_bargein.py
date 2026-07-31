"""打断失效探针：边播报边录麦克风，分析唤醒词在混音里的可检测性。

时间线: 0-1s 安静 | 1s 起播背景(助手播报) | 4s 播唤醒词 | 10s 结束
输出: outputs/probe_mic.wav + 分段 RMS + KWS 检出结果
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import sounddevice as sd
import soundfile as sf

from engine.config import load_config
from engine.wakeword import WakeWordDetector

ROOT = Path(__file__).resolve().parent.parent


def load(path, gain=1.0):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    return d * gain, sr


def main():
    cfg = load_config()
    bg, bg_sr = load(ROOT / "outputs" / "tts_0.wav", 0.85)      # 模拟助手播报
    bg = np.tile(bg, 2)
    wake, wake_sr = load(ROOT / "outputs" / "kws_cases" / "pos_0.wav")

    rec = sd.rec(int(16000 * 10), samplerate=16000, channels=1, dtype="float32")
    time.sleep(1)
    t_bg = threading.Thread(
        target=lambda: (sd.default.reset(), sf and None) or None, daemon=True
    )
    # 背景播报用独立 OutputStream，避免占用 sd.play 全局槽
    stop_bg = threading.Event()

    def bg_play():
        stream = sd.OutputStream(samplerate=bg_sr, channels=1, dtype="float32")
        stream.start()
        block = 2400
        for i in range(0, len(bg), block):
            if stop_bg.is_set():
                break
            stream.write(bg[i : i + block])
        stream.stop(); stream.close()

    t_bg = threading.Thread(target=bg_play, daemon=True)
    t_bg.start()
    time.sleep(3)
    print("播放唤醒词...")
    sd.play(wake, wake_sr)   # 与背景叠着播
    sd.wait()
    time.sleep(2)
    stop_bg.set()
    sd.wait()
    time.sleep(1)
    sd.stop()
    mic = rec.squeeze()
    sf.write(ROOT / "outputs" / "probe_mic.wav", mic, 16000)

    def rms(a):
        return float(np.sqrt((a ** 2).mean()))

    print(f"RMS 安静段(0-1s): {rms(mic[:16000]):.4f}")
    print(f"RMS 纯播报段(2-4s): {rms(mic[32000:64000]):.4f}")
    print(f"RMS 唤醒词叠播报段(4-7s): {rms(mic[64000:112000]):.4f}")

    for th in (0.25, 0.12, 0.06):
        det = WakeWordDetector(cfg, threshold=th)
        hit = any(det.feed(mic[i : i + 1600]) for i in range(0, len(mic), 1600))
        print(f"KWS 阈值 {th}: {'命中' if hit else '漏检'}")


if __name__ == "__main__":
    main()
