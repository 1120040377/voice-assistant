"""ASR：FunASR SenseVoice-Small，中文为主，自动下载 ModelScope 模型"""
import re
from pathlib import Path

import numpy as np

from engine.device import pick_device

# SenseVoice 输出里的事件/情绪标签，如 <|zh|><|NEUTRAL|><|Speech|>
_TAG_RE = re.compile(r"<\|[^|]+\|>")


def _local_snapshot(model_id: str) -> str | None:
    """已缓存的 ModelScope 快照目录。传 ID 的话 funasr 每次启动都要联网核对
    文件清单，断网/网络抽风时卡死启动；本地有完整缓存就直接用目录，不碰网。"""
    p = (Path.home() / ".cache" / "modelscope" / "models"
         / model_id.replace("/", "--") / "snapshots" / "master")
    return str(p) if (p / "model.pt").exists() else None


class Recognizer:
    def __init__(self, model_id: str = "iic/SenseVoiceSmall"):
        from funasr import AutoModel  # 延迟导入，加快无关脚本启动

        self.model = AutoModel(
            model=_local_snapshot(model_id) or model_id,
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
