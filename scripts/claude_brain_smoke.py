"""ClaudeBrain 冒烟测试（不载 ASR/TTS 模型）。

第一部分：_StyleGate 切流逻辑离线断言（不联网，秒过）。
第二部分：真实常驻会话——连续两问计时、中途打断、追问验证上下文衔接。

用法：.venv\Scripts\python scripts\claude_brain_smoke.py [--offline]
"""
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_style_gate():
    from engine.brain.claude_brain import _StyleGate

    # 首行 style + 正文，任意粒度切块
    g = _StyleGate()
    events = []
    for chunk in ["sty", "le: 轻快", "\n今天", "天气不错。"]:
        events += g.feed(chunk)
    events += g.flush()
    assert events[0] == ("style", "style: 轻快"), events
    assert "".join(v for k, v in events[1:] if k == "text") == "今天天气不错。", events

    # 工具调用后第二段再冒 style 行：也要拦下，不能读出来
    g = _StyleGate()
    events = []
    for chunk in ["我查一下。\n", "style：温柔提醒\n", "查到了，明天有雨。"]:
        events += g.feed(chunk)
    events += g.flush()
    kinds = [k for k, _ in events]
    assert kinds.count("style") == 1, events
    text = "".join(v for k, v in events if k == "text")
    assert "style" not in text and "温柔" not in text, events
    assert "我查一下。" in text and "明天有雨。" in text, events

    # 普通句子里出现"语气"两个字：不能误扣
    g = _StyleGate()
    events = g.feed("语气很重要，说话要注意。")
    text = "".join(v for k, v in events if k == "text")
    assert text == "语气很重要，说话要注意。", events

    # 无 style 行的短回答
    g = _StyleGate()
    events = g.feed("好的。") + g.flush()
    assert events == [("text", "好的。")], events

    print("[offline] _StyleGate 断言全过")


def load_cfg():
    import yaml

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return cfg


def drain(gen, t0, stop_after_chars=None):
    """消费 ask_stream，打印计时；stop_after_chars 时中途 close 模拟 barge-in。"""
    style, text, first = None, "", None
    for kind, val in gen:
        if kind == "style":
            style = val
            continue
        if first is None:
            first = time.perf_counter() - t0
        text += val
        if stop_after_chars and len(text) >= stop_after_chars:
            gen.close()
            print(f"  [打断] 已收 {len(text)} 字后 close()")
            break
    total = time.perf_counter() - t0
    f = f"{first:.2f}s" if first is not None else "-"
    print(f"  首token {f}  总 {total:.2f}s  style={style}")
    print(f"  文本: {text[:80].replace(chr(10), ' ')}")
    return text


def test_live():
    from engine.brain.claude_brain import ClaudeBrain

    cfg = load_cfg()
    print("[live] 初始化 ClaudeBrain（含预热连接）...")
    t0 = time.perf_counter()
    brain = ClaudeBrain(cfg)
    print(f"  构造返回 {time.perf_counter() - t0:.2f}s（连接在后台继续）")

    print("[live] 第 1 问：今天星期几？")
    drain(brain.ask_stream("今天星期几？"), time.perf_counter())

    print("[live] 第 2 问（常驻会话）：给我讲个长一点的故事")
    drain(brain.ask_stream("给我讲个长一点的故事"),
          time.perf_counter(), stop_after_chars=30)

    print("[live] 第 3 问（打断后追问）：刚才讲到哪了？接着讲，一句话讲完")
    text = drain(brain.ask_stream("刚才讲到哪了？接着讲，一句话讲完"),
                 time.perf_counter())
    assert text.strip(), "打断后追问没有拿到回复"

    print("[live] 全部通过")


if __name__ == "__main__":
    test_style_gate()
    if "--offline" not in sys.argv:
        test_live()
