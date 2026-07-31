"""CosyVoice 2 后端：instruct 模式做情绪化中文合成。

优化点：
- 参考音色特征在初始化时提取一次并缓存（省掉每句 ~2-3s 的固定开销）
- 语气指令逐次覆盖缓存里的 prompt_text（官方缓存路径会把 instruct 一并缓存掉，这里绕开）
- synthesize_stream 分块产出音频，配合流水线降低首响
"""
import os
import sys
from pathlib import Path

import numpy as np

from engine.tts.base import BaseTTS

# Windows Smart App Control 会拦 matplotlib 的 Agg 编译后端，用纯 Python 的 svg 后端即可
os.environ.setdefault("MPLBACKEND", "svg")

_SPK_ID = "default"


class CosyVoiceTTS(BaseTTS):
    def __init__(self, cfg: dict):
        root = Path(cfg["project_root"])
        repo = root / "CosyVoice"
        if not repo.exists():
            raise RuntimeError("未找到 CosyVoice 仓库，请先运行 scripts/setup_cosyvoice 安装")
        sys.path.insert(0, str(repo))
        matcha = repo / "third_party" / "Matcha-TTS-src"
        if not matcha.exists():
            matcha = repo / "third_party" / "Matcha-TTS"
        sys.path.insert(0, str(matcha))

        from cosyvoice.cli.cosyvoice import CosyVoice2

        model_dir = root / cfg["tts"]["model_dir"]
        self.model = CosyVoice2(str(model_dir), load_jit=False, load_trt=False, fp16=True)
        self.sample_rate = self.model.sample_rate

        prompt_path = root / "assets" / "prompt_voice.wav"
        if not prompt_path.exists():
            # 官方仓库自带的参考音色兜底
            prompt_path = repo / "asset" / "zero_shot_prompt.wav"
        # 一次性提取音色特征并缓存
        self.model.add_zero_shot_spk("", str(prompt_path), _SPK_ID)
        self._spk_cache = self.model.frontend.spk2info[_SPK_ID]
        self.default_style = cfg["tts"].get("default_style", "用自然亲切的语气说")
        # 预热：CUDA 首次推理有编译/初始化开销，归入启动阶段而非第一次回答
        for _ in self.synthesize_stream("你好。", self.default_style):
            pass

    def _model_input(self, text: str, style: str) -> dict:
        fr = self.model.frontend
        mi = dict(self._spk_cache)
        # instruct2 语义：语气指令作为 prompt_text，且不带 llm 侧的 prompt speech token
        instruct = (style or self.default_style) + "<|endofprompt|>"
        tok, tok_len = fr._extract_text_token(instruct)
        mi["prompt_text"], mi["prompt_text_len"] = tok, tok_len
        mi.pop("llm_prompt_speech_token", None)
        mi.pop("llm_prompt_speech_token_len", None)
        mi["text"], mi["text_len"] = fr._extract_text_token(text)
        return mi

    def synthesize(self, text: str, style: str = "") -> tuple[int, np.ndarray]:
        chunks = [chunk for _, chunk in self.synthesize_stream(text, style, stream=False)]
        if not chunks:
            return self.sample_rate, np.zeros(0, dtype=np.float32)
        return self.sample_rate, np.concatenate(chunks).astype(np.float32)

    def synthesize_stream(self, text: str, style: str = "", stream: bool = True):
        """分块产出 (sample_rate, float32 波形)。stream=True 时首块显著提前。"""
        mi = self._model_input(text, style)
        for out in self.model.model.tts(**mi, stream=stream, speed=1.0):
            yield self.sample_rate, out["tts_speech"].numpy().squeeze().astype(np.float32)
