"""大脑（DeepSeek 备胎）：OpenAI 兼容接口 + 客户端 function calling，支持流式输出。

流式协议（与 ClaudeBrain 一致）：先产出一次 ("style", 语气)，随后多次 ("text", 增量)。
语音播报已移除，style 只是接口兼容的占位。
"""
import os
from dataclasses import dataclass
from typing import Iterator

from openai import OpenAI

from engine.brain.tools import TOOLS, dispatch

_ERROR_REPLY = "抱歉，我这边出了点问题，稍后再试试吧。"
# 历史遗留：模型偶尔会在行首输出语气指令，按这些前缀识别并剥掉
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
        self.default_style = cfg.get("tts", {}).get("default_style", "自然")
        self.history: list[dict] = [
            {"role": "system", "content": llm["system_prompt"]}
        ]
        self.max_tool_rounds = llm.get("max_tool_rounds", 4)

    def ask_stream(self, user_text: str) -> Iterator[tuple[str, str]]:
        """流式回答。工具调用轮在内部完成（对用户不可见），最终回答边生成边产出。
        下游 close() 本生成器即可取消，已生成部分会记入历史。"""
        self.history.append({"role": "user", "content": user_text})
        style_sent = False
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
                    if delta.content:
                        content_parts.append(delta.content)
                        if not style_sent:
                            yield ("style", self.default_style)
                            style_sent = True
                        yield ("text", delta.content)

                if not tool_calls:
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
                 "content": "".join(content_parts) + "……（回复被用户中断）"}
            )
            raise
        except Exception as e:
            print(f"  [LLM 错误] {e}")
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            if not style_sent:
                yield ("style", self.default_style)
            yield ("text", _ERROR_REPLY)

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
