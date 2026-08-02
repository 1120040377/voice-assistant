"""文本模式联调：跳过面板，终端输入 → 大脑 → 打印回复
用法: python scripts/chat_text.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from engine.brain import create_brain
from engine.config import load_config, require_api_key


def main():
    cfg = load_config()
    require_api_key(cfg)
    agent = create_brain(cfg)
    print("就绪。输入内容回车发送，Ctrl+C 退出。\n")

    while True:
        text = input("你: ").strip()
        if not text:
            continue
        t = time.time()
        reply = agent.ask(text)
        print(f"助手: {reply.speech}")
        print(f"  [LLM {time.time() - t:.1f}s]")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n再见。")
