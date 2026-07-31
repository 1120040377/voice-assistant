"""扬声器播放：一次性播放 + 流式无缝续播（支持 barge-in 掐断、暂停判定）"""
import queue
import threading
import time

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
        self._pause = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._thread: threading.Thread | None = None
        self.out_rms = 0.0  # 当前正在输出的 100ms 块 RMS（叠话检测的回声参考）
        self.ref_tap = None  # callable(block)：写设备前回调，AEC 取播放参考用

    def start(self):
        self._stop.clear()
        self._done.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, audio: np.ndarray):
        self.q.put(np.asarray(audio, dtype=np.float32).squeeze())

    def finish(self):
        self.q.put(self._END)

    def pause(self):
        """暂停出声（叠话判定期间），队列保留，resume() 无缝续播。"""
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def stop(self):
        self._stop.set()
        self._pause.clear()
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
                    while self._pause.is_set() and not self._stop.is_set():
                        self.out_rms = 0.0
                        time.sleep(0.02)
                    if self._stop.is_set():
                        break
                    blk = item[i : i + block]
                    self.out_rms = float(np.sqrt(np.mean(blk * blk)))
                    tap = self.ref_tap
                    if tap is not None:
                        try:
                            tap(blk)
                        except Exception:
                            pass
                    stream.write(blk)
        finally:
            try:
                if self._stop.is_set():
                    stream.abort()
                stream.stop()
                stream.close()
            except Exception:
                pass
            self.out_rms = 0.0
            self._done.set()
