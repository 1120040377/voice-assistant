"""扬声器播放：一次性播放 + 流式无缝续播（支持 barge-in 掐断）"""
import queue
import threading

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


class StreamingPlayer:
    """接收一段段音频顺序无缝播放。enqueue() 塞音频，finish() 声明不再有新段，
    stop() 立即掐断并清空（barge-in）。is_active() 表示还有声音要出。"""

    _END = object()

    def __init__(self, sample_rate: int, device=None):
        self.sample_rate = sample_rate
        self.device = device
        self.q: "queue.Queue" = queue.Queue()
        self._playing = threading.Event()
        self._stop = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._thread: threading.Thread | None = None

    def start(self):
        self._stop.clear()
        self._done.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, audio: np.ndarray):
        self.q.put(np.asarray(audio, dtype=np.float32).squeeze())

    def finish(self):
        self.q.put(self._END)

    def stop(self):
        self._stop.set()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self.q.put(self._END)

    def is_active(self) -> bool:
        return not self._done.is_set()

    def wait(self):
        self._done.wait()

    def _run(self):
        stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", device=self.device
        )
        stream.start()
        try:
            while True:
                item = self.q.get()
                if item is self._END or self._stop.is_set():
                    break
                # 分小块写入，便于 stop 快速生效
                block = 2400  # 100ms
                for i in range(0, len(item), block):
                    if self._stop.is_set():
                        break
                    stream.write(item[i : i + block])
        finally:
            try:
                if self._stop.is_set():
                    stream.abort()
                stream.stop()
                stream.close()
            except Exception:
                pass
            self._done.set()
