"""下载模型：CosyVoice2-0.5B（ModelScope）+ sherpa-onnx 中文唤醒词模型
SenseVoice 由 funasr 首次运行时自动下载，无需在此处理。
"""
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

KWS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2"
)


def download_cosyvoice():
    target = MODELS / "CosyVoice2-0.5B"
    if (target / "cosyvoice2.yaml").exists() or (target / "cosyvoice.yaml").exists():
        print(f"CosyVoice2-0.5B 已存在: {target}")
        return
    print("下载 CosyVoice2-0.5B（约 3GB，来自 ModelScope）...")
    from modelscope import snapshot_download

    snapshot_download("iic/CosyVoice2-0.5B", local_dir=str(target))
    print(f"完成: {target}")


def download_kws():
    target = MODELS / "kws"
    if (target / "tokens.txt").exists():
        print(f"唤醒词模型已存在: {target}")
        return
    print("下载 sherpa-onnx 中文唤醒词模型（约 15MB）...")
    MODELS.mkdir(exist_ok=True)
    tmp = MODELS / "kws.tar.bz2"
    urllib.request.urlretrieve(KWS_URL, tmp)
    with tarfile.open(tmp, "r:bz2") as tf:
        tf.extractall(MODELS)
    # 解压出的目录改名为 kws，模型文件名统一
    extracted = MODELS / "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
    extracted.rename(target)
    for f in target.iterdir():
        name = f.name
        for key in ("encoder", "decoder", "joiner"):
            if name.startswith(key) and name.endswith(".onnx") and "int8" not in name:
                f.rename(target / f"{key}.onnx")
    tmp.unlink()
    print(f"完成: {target}")


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only in (None, "cosyvoice"):
        download_cosyvoice()
    if only in (None, "kws"):
        download_kws()
