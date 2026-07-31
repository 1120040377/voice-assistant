"""ASR：FunASR SenseVoice-Small，中文为主，自动下载 ModelScope 模型"""
import re

import numpy as np

from engine.device import pick_device

# SenseVoice 输出里的事件/情绪标签，如 <|zh|><|NEUTRAL|><|Speech|>
_TAG_RE = re.compile(r"<\|[^|]+\|>")


class Recognizer:
    def __init__(self, model_id: str = "iic/SenseVoiceSmall"):
        from funasr import AutoModel  # 延迟导入，加快无关脚本启动

        self.model = AutoModel(
            model=model_id,
            device=pick_device(),
            disable_update=True,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """输入 float32 单声道波形，返回纯文本（已去掉标签）。"""
        if audio.size == 0:
            return ""
        result = self.model.generate(
            input=audio,
            fs=sample_rate,
            language="auto",
            use_itn=True,  # 数字/标点正规化
        )
        if not result:
            return ""
        text = result[0].get("text", "")
        return _TAG_RE.sub("", text).strip()
