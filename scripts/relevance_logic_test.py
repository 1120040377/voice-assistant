"""RelevanceJudge 测试：规则层离线断言 + DeepSeek 分类两例实测。

用法：.venv\Scripts\python scripts\relevance_logic_test.py [--offline]
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.config import load_config
from engine.brain.judge import RelevanceJudge

cfg = load_config()

# ---- 规则层（不联网）：屏蔽 client 只测规则 ----
j = RelevanceJudge(cfg)
_client = j._client
j._client = None

assert j.is_directed("停停停") is True, "指令词应直判相关"
assert j.is_directed("别说了。") is True
assert j.is_stop("别说了。") is True, "纯闭嘴指令应识别为 stop"
assert j.is_stop("等等，我想问下你刚才说的第二条") is False, "长句不是纯 stop"
assert j.is_directed("嗯。") is False, "碎语应直拒"
assert j.is_directed("哈哈") is False
assert j.is_directed("这句话规则层判不了", default=False) is False, "无 client 按 default"
assert j.is_directed("这句话规则层判不了", default=True) is True
print("[offline] 规则层断言全过")

# ---- DeepSeek 分类层实测 ----
if "--offline" not in sys.argv:
    j._client = _client
    assert j._client is not None, "缺 DEEPSEEK_API_KEY"
    import time

    cases = [
        ("那第一条是谁提的？", "目前有多少个bug", True),   # 明显是追问
        ("老婆，吃饭了没有？", "目前有多少个bug", False),  # 明显是喊别人
    ]
    for text, last_q, expect in cases:
        t0 = time.perf_counter()
        got = j.is_directed(text, last_q, speaking=True)
        ms = (time.perf_counter() - t0) * 1000
        print(f"[live] 「{text}」→ {'相关' if got else '无关'} ({ms:.0f}ms)")
        assert got is expect, f"分类错误: {text}"
    print("[live] DeepSeek 分类两例全对")
