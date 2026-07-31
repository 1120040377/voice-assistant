"""silero-vad 流式断句：唤醒后持续收音，静音超过阈值判定说完（阶段2）"""
import numpy as np


class SpeechSegmenter:
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5,
                 min_silence_ms: int = 800, max_speech_s: int = 30):
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_silence_samples = int(sample_rate * min_silence_ms / 1000)
        self.max_speech_samples = int(sample_rate * max_speech_s)
        # silero 要求固定 512 采样(16k)每次
        self.window = 512

    def capture_utterance(self, chunk_iter, wait_timeout_s: float = 6.0) -> np.ndarray:
        """从音频块迭代器里截出一句话：检测到语音开始，静音够长即结束。
        唤醒后 wait_timeout_s 内没人说话则放弃，返回空数组。"""
        import torch

        buf = np.zeros(0, dtype=np.float32)
        speech: list[np.ndarray] = []
        started = False
        silence = 0
        waited = 0

        for chunk in chunk_iter:
            if not started:
                waited += chunk.size
                if waited > wait_timeout_s * self.sample_rate:
                    return np.zeros(0, dtype=np.float32)
            buf = np.concatenate([buf, chunk])
            while buf.size >= self.window:
                frame, buf = buf[: self.window], buf[self.window:]
                prob = self.model(torch.from_numpy(frame), self.sample_rate).item()
                if prob >= self.threshold:
                    started = True
                    silence = 0
                elif started:
                    silence += self.window

                if started:
                    speech.append(frame)
                    total = sum(f.size for f in speech)
                    if silence >= self.min_silence_samples or total >= self.max_speech_samples:
                        return np.concatenate(speech)
        return np.concatenate(speech) if speech else np.zeros(0, dtype=np.float32)
