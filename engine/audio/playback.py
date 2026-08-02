"""扬声器播放：一次性短音频（听写提示音等）"""
import numpy as np
import sounddevice as sd


class Player:
    def __init__(self, device=None):
        self.device = device

    def play(self, audio: np.ndarray, sample_rate: int, blocking: bool = True):
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        sd.play(audio, samplerate=sample_rate, device=self.device)
        if blocking:
            sd.wait()

    def stop(self):
        sd.stop()
