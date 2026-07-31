"""配置加载：config.yaml + .env"""
import logging
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 第三方库会把 root logger 调到 DEBUG，压掉网络库的刷屏
for _name in ("httpx", "httpcore", "openai", "urllib3", "modelscope"):
    logging.getLogger(_name).setLevel(logging.WARNING)


def load_config() -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg


def require_api_key(cfg: dict | None = None) -> str:
    # provider=claude 走 claude CLI 的订阅登录态，不需要 API key
    if cfg is not None and cfg.get("llm", {}).get("provider", "deepseek") == "claude":
        return ""
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY：请复制 .env.example 为 .env 并填入你的 key"
        )
    return key
