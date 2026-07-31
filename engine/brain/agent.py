"""大脑：DeepSeek（OpenAI 兼容接口）+ 客户端 function calling，支持流式输出。

输出协议（为流式切句设计，不用 JSON）：
    style: 用轻快开心的语气说
    今天天气不错，适合出去走走。
首行为语气指令，其余为播报正文。
"""
import os
from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from engine.brain.tools import TOOLS, dispatch

_FORMAT_RULE = """
输出格式（严格遵守）：
第一行固定为语气指令，以 style: 开头，例如：style: 用轻快开心的语气说
（可选语气：轻快开心/温柔提醒/沉稳/抱歉/兴奋 等，按内容自选）
从第二行起是要朗读给用户听的正文。不要输出 JSON，不要 markdown，不要任何其他标记。"""

_ERROR_REPLY = "抱歉，我这边出了点问题，稍后再试试吧。"
_STYLE_PREFIXES = ("style:", "style：", "语气:", "语气：")


@dataclass
class Reply:
    speech: str
    style: str


class Agent:
    def __init__(self, cfg: dict):
        llm = cfg["llm"]
        self.client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=llm.get("base_url", "https://api.deepseek.com"),
        )
        self.model = llm["model"]
        self.max_tokens = llm.get("max_tokens", 2048)
        self.default_style = cfg["tts"].get("default_style", "用自然亲切的语气说")
        self.history: list[dict] = [
            {"role": "system", "content": llm["system_prompt"] + _FORMAT_RULE}
        ]
        self.max_tool_rounds = llm.get("max_tool_rounds", 4)

    def ask_stream(self, user_text: str) -> Iterator[tuple[str, str]]:
        """流式回答：先产出一次 ("style", 语气)，随后多次 ("text", 文本增量)。

        工具调用轮在内部完成（对用户不可见），最终回答边生成边产出。
        下游 close() 本生成器即可取消（barge-in），已生成部分会记入历史。
        """
        self.history.append({"role": "user", "content": user_text})
        style_sent = False
        head_buf = ""
        content_parts: list[str] = []
        try:
            for _round in range(self.max_tool_rounds + 1):
                stream = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=self.history,
                    tools=TOOLS,
                    stream=True,
                )
                tool_calls: dict[int, dict] = {}
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    # 工具调用按 index 累积增量
                    for tc in delta.tool_calls or []:
                        slot = tool_calls.setdefault(
                            tc.index,
                            {"id": "", "type": "function",
                             "function": {"name": "", "arguments": ""}},
                        )
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function and tc.function.name:
                            slot["function"]["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            slot["function"]["arguments"] += tc.function.arguments
                    # 文本增量：首行是 style 指令，之后即时转发
                    if delta.content:
                        content_parts.append(delta.content)
                        if not style_sent:
                            head_buf += delta.content
                            if "\n" in head_buf:
                                head, rest = head_buf.split("\n", 1)
                                yield ("style", self._parse_style(head))
                                style_sent = True
                                if rest:
                                    yield ("text", rest)
                        else:
                            yield ("text", delta.content)

                if not tool_calls:
                    if not style_sent and head_buf:
                        # 模型没输出换行（极短回答）：整段按正文处理
                        yield ("style", self._parse_style(head_buf))
                        yield ("text", self._strip_style_prefix(head_buf))
                    self.history.append(
                        {"role": "assistant", "content": "".join(content_parts)}
                    )
                    return
                calls = [tool_calls[i] for i in sorted(tool_calls)]
                self.history.append(
                    {"role": "assistant", "content": None, "tool_calls": calls}
                )
                for tc in calls:
                    result = dispatch(tc["function"]["name"], tc["function"]["arguments"])
                    self.history.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": result}
                    )
        except GeneratorExit:
            self.history.append(
                {"role": "assistant",
                 "content": "".join(content_parts) + "……（播报被用户打断）"}
            )
            raise
        except Exception as e:
            print(f"  [LLM 错误] {e}")
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            if not style_sent:
                yield ("style", "用抱歉的语气说")
            yield ("text", _ERROR_REPLY)

    def _parse_style(self, head: str) -> str:
        head = head.strip()
        for prefix in _STYLE_PREFIXES:
            if head.lower().startswith(prefix):
                return head[len(prefix):].strip() or self.default_style
        return self.default_style

    def _strip_style_prefix(self, text: str) -> str:
        first, *rest = text.split("\n", 1)
        if any(first.lower().strip().startswith(p) for p in _STYLE_PREFIXES):
            return rest[0] if rest else ""
        return text

    def ask(self, user_text: str) -> Reply:
        """非流式便捷接口（chat_text 等调试场景）。"""
        style = self.default_style
        parts: list[str] = []
        for kind, val in self.ask_stream(user_text):
            if kind == "style":
                style = val
            else:
                parts.append(val)
        return Reply(speech="".join(parts).strip() or _ERROR_REPLY, style=style)

    def reset(self):
        self.history = self.history[:1]
