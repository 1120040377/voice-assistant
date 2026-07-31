"""占位 TTS：打印文本并返回短提示音，用于在 CosyVoice 就绪前联调全链路"""
import numpy as np

from engine.tts.base import BaseTTS


class DummyTTS(BaseTTS):
    def __init__(self, cfg: dict):
        self.sample_rate = 24000

    def synthesize(self, text: str, style: str = "") -> tuple[int, np.ndarray]:
        print(f"  [TTS:{style}] {text}")
        t = np.linspace(0, 0.3, int(self.sample_rate * 0.3), dtype=np.float32)
        beep = 0.2 * np.sin(2 * np.pi * 660 * t) * np.exp(-6 * t)
        return self.sample_rate, beep
