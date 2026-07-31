"""声学自测驱动：监视引擎日志，按时机从扬声器播放唤醒词/提问音频，
让麦克风隔空收音，验证 唤醒→应答→提问→播报→打断 全链路。

用法: python scripts/selftest_driver.py <引擎日志文件路径>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd
import soundfile as sf

LOG = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parent.parent
WAKE = ROOT / "outputs" / "kws_cases" / "pos_0.wav"
QUESTION = ROOT / "outputs" / "selftest_question.wav"


def log_text() -> str:
    try:
        return LOG.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def wait_for(marker: str, timeout: float, offset: int = 0) -> int:
    """等待日志中 offset 之后出现 marker，返回新的偏移；超时返回 -1。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        text = log_text()
        idx = text.find(marker, offset)
        if idx >= 0:
            return idx + len(marker)
        time.sleep(0.3)
    return -1


def play(path: Path, gain: float = 1.0):
    data, sr = sf.read(path, dtype="float32")
    sd.play(data * gain, sr)
    sd.wait()


def main():
    print("[driver] 等待引擎就绪...")
    pos = wait_for("常驻监听中", 240)
    assert pos >= 0, "引擎未就绪"
    time.sleep(1)

    print("[driver] 播放唤醒词")
    play(WAKE)
    pos = wait_for("唤醒，请讲", 10, pos)
    if pos < 0:
        print("[driver] ✗ 未唤醒（隔空声学，可能需要重试）")
        return
    print("[driver] ✓ 唤醒成功")
    time.sleep(2.2)  # 等语音应答播完

    print("[driver] 播放提问")
    play(QUESTION)
    pos = wait_for("你说:", 15, pos)
    print("[driver] ✓ 识别到提问" if pos >= 0 else "[driver] ✗ 未识别")
    if pos < 0:
        return

    pos = wait_for("[首音", 30, pos)
    print("[driver] ✓ 开始播报" if pos >= 0 else "[driver] ✗ 未开始播报")
    if pos < 0:
        return
    time.sleep(3)  # 让它播一会儿

    print("[driver] 播报中播放唤醒词（测试打断，加大音量模拟近场人声）")
    play(WAKE, gain=1.8)
    pos2 = wait_for("打断", 8, pos)
    if pos2 < 0:
        print("[driver] 第一次未打断，再试一次")
        play(WAKE, gain=2.5)
        pos2 = wait_for("打断", 8, pos)
    print("[driver] ✓ 打断成功" if pos2 >= 0 else "[driver] ✗ 打断失败")
    print("[driver] 自测结束")


if __name__ == "__main__":
    main()
