#!/usr/bin/env bash
# macOS 一键安装（需先安装 uv 和 git；Apple Silicon 走 MPS）
set -e
cd "$(dirname "$0")/.."

uv venv -p 3.11 .venv
uv pip install torch torchaudio   # 默认 wheel 自带 MPS 支持
uv pip install -r requirements.txt

[ -d CosyVoice ] || git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
uv pip install -r requirements-cosyvoice.txt

.venv/bin/python scripts/download_models.py

[ -f .env ] || cp .env.example .env
echo ""
echo "安装完成。请编辑 .env 填入 ANTHROPIC_API_KEY，然后运行:"
echo "  .venv/bin/python -m engine.main"
