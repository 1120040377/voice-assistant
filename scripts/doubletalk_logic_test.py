"""DoubleTalkDetector（静默期版）逻辑测试：注入合成数值，不碰声卡不载模型，秒过。

当前主循环默认关闭该检测（doubletalk.enabled: false，播报中打断走唤醒词），
本测试保证代码留用期间逻辑不腐化。
数值量级：播放 RMS ~0.2，人声原始 ~0.004，环境杂音 ~0.0015，真静默 ~0.0003。
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.doubletalk import DoubleTalkDetector

REF, VOICE, NOISE, QUIET = 0.2, 0.004, 0.0015, 0.0003


def run(dt, seq):
    """seq: (mic, ref, prob) 列表，返回首次触发的下标（无则 -1）。"""
    for i, (mic, ref, prob) in enumerate(seq):
        if dt.feed(mic, ref, prob):
            return i
    return -1


def learn_floor(dt, rms=QUIET, n=200):
    for _ in range(n):
        dt.observe_quiet(rms)


# 1) 出声期一律不触发：哪怕能量爆表、人声概率拉满
dt = DoubleTalkDetector()
learn_floor(dt)
assert run(dt, [(0.1, REF, 1.0)] * 100) == -1, "出声期不应触发"

# 2) 刚停声的拖尾期（参考窗未滑空）也不触发
dt.reset()
run(dt, [(0.003, REF, 1.0)] * 30)
assert run(dt, [(VOICE, 0.0, 0.95)] * 10) == -1, "500ms 拖尾期不应触发"  # 10块=320ms<500ms

# 3) 窗口滑空后的静默期：人声触发，且在 min_ms 内
dt.reset()
run(dt, [(QUIET, 0.0, 0.0)] * 20)          # 静默期，参考窗滑空
idx = run(dt, [(VOICE, 0.0, 0.95)] * 15)
assert 0 <= idx <= 11, f"静默期说话未触发: {idx}"  # 300ms/32ms ≈ 10 块

# 4) 静默期：敲键盘/挪椅子（能量够但不像人声）不触发
dt.reset()
run(dt, [(QUIET, 0.0, 0.0)] * 20)
assert run(dt, [(NOISE, 0.0, 0.1)] * 30) == -1, "非人声噪声误报"

# 5) 底噪抬高后，同等能量的"疑似人声"也过不了能量关
dt_noisy = DoubleTalkDetector()
learn_floor(dt_noisy, rms=NOISE)           # 嘈杂房间：底噪学到 0.0015
assert dt_noisy._floor() >= NOISE * 2.9, f"底噪门限未生效: {dt_noisy._floor()}"
assert run(dt_noisy, [(NOISE * 1.2, 0.0, 0.9)] * 30) == -1, "底噪边缘能量误报"

# 6) 单块瞬时人声样噪声（关门声）不触发
dt.reset()
run(dt, [(QUIET, 0.0, 0.0)] * 20)
assert run(dt, [(0.05, 0.0, 0.9)] * 2 + [(QUIET, 0.0, 0.0)] * 30) == -1, "瞬时噪声误报"

# 7) 底噪学习的下包络特性：说话样本不会把底噪顶上去
dt3 = DoubleTalkDetector()
learn_floor(dt3, rms=QUIET)
f0 = dt3.noise_floor
for _ in range(50):
    dt3.observe_quiet(VOICE)               # 有人在待机期说话
assert dt3.noise_floor < f0 * 1.5, f"底噪被人声顶高: {f0} -> {dt3.noise_floor}"

print("DoubleTalkDetector 逻辑测试全过")
