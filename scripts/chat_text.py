"""文本模式联调：跳过麦克风，键盘输入 → Claude → CosyVoice 播放
用法: python scripts/chat_text.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from engine.audio.playback import Player
from engine.brain import create_brain
from engine.config import load_config, require_api_key
from engine.tts import create_tts


def main():
    cfg = load_config()
    require_api_key(cfg)
    print("加载 TTS 模型...")
    tts = create_tts(cfg)
    agent = create_brain(cfg)
    player = Player(device=cfg["audio"]["output_device"])
    print("就绪。输入内容回车发送，Ctrl+C 退出。\n")

    while True:
        text = input("你: ").strip()
        if not text:
            continue
        t = time.time()
        reply = agent.ask(text)
        print(f"助手: {reply.speech}")
        print(f"  [语气: {reply.style} | LLM {time.time() - t:.1f}s]")
        t = time.time()
        sr, wav = tts.synthesize(reply.speech, reply.style)
        print(f"  [合成 {time.time() - t:.1f}s]")
        if wav.size:
            player.play(wav, sr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n再见。")
