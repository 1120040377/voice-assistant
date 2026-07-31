"""AecGate 端到端逻辑测试：合成回声路径，验证延迟标定、时间轴对齐、残差检测。

模拟真实数据流：ref 按 100ms 块喂（24k，模拟播放线程 tap），mic 按 512 块喂
（16k 原始，含 150ms 延迟回声 + 软削波），交错进行。不碰声卡，需载 DTLN 模型。
"""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.aecgate import AecGate

SR = 16000
rng = np.random.default_rng(9)


def load_speech(seconds):
    import soundfile as sf

    parts = []
    for w in sorted((ROOT / "assets" / "ack_cache").glob("*.wav")):
        data, sr = sf.read(w, dtype="float64")
        parts.append(np.interp(np.arange(0, len(data), sr / SR),
                               np.arange(len(data)), data))
    s = np.concatenate(parts)
    return np.tile(s, int(np.ceil(seconds * SR / len(s))))[: seconds * SR]


cfg = {"project_root": str(ROOT), "aec": {"enabled": True}}
gate = AecGate(cfg)

DELAY = int(0.15 * SR)  # 150ms 播放→麦克风延迟
speech = load_speech(12)
echo = np.tanh(np.convolve(speech, [0.0] * 0 + [1.0], mode="same") * 0.03 / 0.02) * 0.02
mic = np.concatenate([np.zeros(DELAY), echo])[: len(speech)]
mic += rng.standard_normal(len(mic)) * 2e-4
# 8~10s 叠入"用户人声"（倒放+剪静音的密集语音，能量 0.02 = 实测喊话量级）
v = load_speech(6)[::-1].copy()
env = np.convolve(np.abs(v), np.ones(512) / 512, mode="same")
voice = v[env > 0.02][: 2 * SR]
voice = voice / (np.sqrt(np.mean(voice ** 2)) + 1e-12) * 0.02
mic[8 * SR: 8 * SR + len(voice)] += voice
voice_end = 8 + len(voice) / SR

# ref 上采样到 24k 供 tap（模拟 StreamingPlayer 播的 24k 块）
ref24 = np.interp(np.arange(0, len(speech), 2 / 3), np.arange(len(speech)), speech)

utts = []          # (返回时刻, 时长s)
calibrated_at = None
ref_pos = 0
for i in range(len(mic) // 512):
    # 每 32ms mic 块对应喂 768 采样 @24k 的 ref（模拟播放线程节奏）
    gate.feed_ref(ref24[ref_pos: ref_pos + 768])
    ref_pos += 768
    res = gate.feed_mic(mic[i * 512: (i + 1) * 512])
    if res is None:
        continue
    if calibrated_at is None:
        calibrated_at = i * 512 / SR
    u = gate.step(res, gate.norm(res))
    if u is not None:
        utts.append((i * 512 / SR, len(u) / SR))

assert gate.delay is not None, "延迟未标定"
err = abs(gate.delay - DELAY)
print(f"标定延迟 {gate.delay}（真值 {DELAY}，误差 {err} 采样），"
      f"标定完成于 t={calibrated_at:.1f}s")
assert err <= 160, f"延迟标定误差过大: {err}"

print(f"收到 utterance {len(utts)} 段: "
      + ", ".join(f"t={t:.1f}s/{d:.1f}s" for t, d in utts))
in_w = [(t, d) for t, d in utts if voice_end - 0.5 <= t <= voice_end + 1.5]
out_w = [(t, d) for t, d in utts if t < 8.0]
assert in_w, "叠话说完后未产出 utterance"
assert in_w[0][1] >= 1.0, f"utterance 太短（话头没兜住）: {in_w[0][1]}"
assert not out_w, "纯回声期误产 utterance"

# 暂停恢复场景：start() 重置后（延迟保留）继续可用
gate.start()
assert gate.delay is not None and gate._calib_mic is None, "重置后延迟丢失"
print("start() 重置后延迟保留，免重标定")

print("\nAecGate 端到端逻辑测试全过")
