"""跨平台推理设备探测：cuda -> mps -> cpu"""
import functools


@functools.lru_cache(maxsize=1)
def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
