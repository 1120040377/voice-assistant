"""相关性判定：麦克风里听到的话，是不是对助手说的。

用于叠话打断和追问窗口的第二道关卡（第一道是人声检测）：
旁边有人聊天、电视/视频声音、自言自语，都不该打断播报或触发回答。

三层判定：
1. 指令词直判（"停/别说/等等"、"退下吧/没事了"…）→ 一定是对助手说的，零延迟
2. 碎语直拒（单字、"嗯/哦/哈哈"…）→ 一定不是
3. 其余交 DeepSeek 做是/否分类（带上一问上下文，temperature 0、几个 token，
   实测亚秒级）。没配 key 或调用失败时返回调用方给的 default。
"""
import os

STOP_WORDS = ("停", "闭嘴", "别说", "别念", "别讲", "等等", "等一下",
              "打住", "暂停", "安静", "别吵", "算了")
# 告退：该应一声道别再回待机（区别于 STOP_WORDS 的立刻闭嘴、不回答）
DISMISS_WORDS = ("没事了", "没事儿了", "不用了", "不聊了", "就这样",
                 "先这样", "结束吧", "下去吧", "别管我", "休息吧")
# 嵌在长句里另有所指（"退下一个话题"），只在短句里认
DISMISS_SHORT = ("退下",)
# 这几个嵌在长句里会误判（"明天再见面吗"/"结束时间是几点"），只在整句就是它时才算
DISMISS_EXACT = {"再见", "再见了", "拜拜", "拜拜了", "没了", "结束"}
FILLERS = {"嗯", "啊", "哦", "呃", "哈", "哈哈", "嗯嗯", "哦哦", "好", "好的",
           "对", "是", "行", "嗯哼"}
_PUNCT = "。，！？!?,. "
_DISMISS_MAX = 8
_DISMISS_SHORT_MAX = 4


class RelevanceJudge:
    def __init__(self, cfg: dict):
        jcfg = cfg.get("relevance") or {}
        self.enabled = jcfg.get("enabled", True)
        self.model = jcfg.get("model", "deepseek-chat")
        self._client = None
        if self.enabled and os.environ.get("DEEPSEEK_API_KEY"):
            from openai import OpenAI

            self._client = OpenAI(
                api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url=cfg.get("llm", {}).get("base_url", "https://api.deepseek.com"),
                timeout=jcfg.get("timeout_s", 3.0),
            )

    @staticmethod
    def is_stop(text: str) -> bool:
        """纯"闭嘴"类指令：应当停止播报但不值得再送大脑回答。"""
        t = text.strip(_PUNCT)
        return len(t) <= 6 and any(w in t for w in STOP_WORDS)

    @staticmethod
    def is_dismiss(text: str) -> bool:
        """告退类（"退下吧/没事了/拜拜"）：照常送大脑回一句道别，但答完这轮就结束，
        不再开追问窗口。与 is_stop 的区别是它该出声——是收摊，不是闭嘴。"""
        t = text.strip(_PUNCT)
        if not t:
            return False
        if t in DISMISS_EXACT:
            return True
        if len(t) <= _DISMISS_SHORT_MAX and any(w in t for w in DISMISS_SHORT):
            return True
        return len(t) <= _DISMISS_MAX and any(w in t for w in DISMISS_WORDS)

    def is_directed(self, text: str, last_q: str = "", speaking: bool = False,
                    default: bool = False) -> bool:
        t = text.strip()
        if not self.enabled:
            return True
        if any(w in t for w in STOP_WORDS) or self.is_dismiss(t):
            return True
        if len(t) <= 1 or t.strip(_PUNCT) in FILLERS:
            return False
        if self._client is None:
            return default
        scene = ("语音助手正在播报回答" if speaking
                 else "语音助手刚播完回答，正在等用户追问")
        prompt = (
            f"你是语音助手的旁听判定器。场景：{scene}。\n"
            f"用户此前的问题是：「{last_q or '（无）'}」\n"
            f"现在麦克风听到一句话：「{t}」\n"
            "如果这句话是用户对语音助手说的（打断、追问、新问题、新指令都算），输出：是\n"
            "如果更像环境里其他人的对话、电视或视频的声音、或用户的自言自语，输出：否\n"
            "只输出一个字。"
        )
        try:
            r = self._client.chat.completions.create(
                model=self.model,
                max_tokens=4,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            ans = (r.choices[0].message.content or "").strip()
            return "是" in ans
        except Exception as e:
            print(f"  [相关性判定失败，按默认{'相关' if default else '无关'}处理] {e}")
            return default
