"""sherpa-onnx 中文唤醒词检测（阶段2）

模型: sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01
下载后放 models/kws/，keywords 用拼音+汉字格式写在 config.yaml
"""
from pathlib import Path

import numpy as np


class WakeWordDetector:
    def __init__(self, cfg: dict, threshold: float | None = None):
        import sherpa_onnx

        model_dir = Path(cfg["project_root"]) / "models" / "kws"
        if not model_dir.exists():
            raise RuntimeError("未找到唤醒词模型，请先运行 scripts/download_kws 下载")

        keywords_file = model_dir / "keywords.txt"
        keywords_file.write_text(cfg["wakeword"]["keywords"] + "\n", encoding="utf-8")

        def find(prefix: str) -> str:
            # 同一组权重必须配套：改名后的 {prefix}.onnx 即 epoch-12-avg-2，
            # 因此优先级为 精确名 > epoch-12-avg-2 > 其他；排除 int8
            exact = model_dir / f"{prefix}.onnx"
            if exact.exists():
                return str(exact)
            cands = sorted(
                f for f in model_dir.glob(f"{prefix}-*.onnx") if "int8" not in f.name
            )
            if not cands:
                raise RuntimeError(f"kws 模型缺少 {prefix}*.onnx")
            preferred = [f for f in cands if "epoch-12-avg-2" in f.name]
            return str((preferred or cands)[0])

        self.spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"),
            encoder=find("encoder"),
            decoder=find("decoder"),
            joiner=find("joiner"),
            keywords_file=str(keywords_file),
            keywords_threshold=threshold if threshold is not None
            else cfg["wakeword"].get("threshold", 0.25),
            num_threads=1,
        )
        self.stream = self.spotter.create_stream()
        self.sample_rate = cfg["audio"]["sample_rate"]

    def feed(self, chunk: np.ndarray) -> bool:
        """喂一块音频，命中唤醒词返回 True 并复位。"""
        self.stream.accept_waveform(self.sample_rate, chunk)
        hit = False
        while self.spotter.is_ready(self.stream):
            self.spotter.decode_stream(self.stream)
            if self.spotter.get_result(self.stream):
                self.spotter.reset_stream(self.stream)
                hit = True
        return hit
