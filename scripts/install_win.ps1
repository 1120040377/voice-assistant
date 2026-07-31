# Windows 一键安装（需先安装 uv 和 git）
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

uv venv -p 3.11 .venv
# RTX 50 系必须 cu128；国内走阿里云镜像，钉 +cu128 本地版本确保不会解析到 PyPI 的 CPU 版
uv pip install "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/
uv pip install -r requirements.txt

if (-not (Test-Path "CosyVoice")) {
    git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
}
uv pip install -r requirements-cosyvoice.txt

.venv\Scripts\python scripts\download_models.py

if (-not (Test-Path ".env")) { Copy-Item .env.example .env }
Write-Host "`n安装完成。请编辑 .env 填入 ANTHROPIC_API_KEY，然后运行:"
Write-Host "  .venv\Scripts\python -m engine.main"
