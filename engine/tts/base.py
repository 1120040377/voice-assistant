"""TTS 抽象接口：所有后端实现 synthesize(text, style) -> (sample_rate, float32 波形)"""
from abc import ABC, abstractmethod

import numpy as np


class BaseTTS(ABC):
    @abstractmethod
    def synthesize(self, text: str, style: str = "") -> tuple[int, np.ndarray]:
        ...
