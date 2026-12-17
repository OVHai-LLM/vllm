# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala tool-call parser for the channels-v7 chat template (vLLM olala-v0.33).

From the Olala-v1.1 checkpoint repository (parsers/), registered as `olala`. It also reads Olala 1.0
outputs (analysis prefilled, then final and/or tools); the 1.0 parser stays available as `olala_v1_0`.

A tool-calling turn is
    [analysis] [<|channel_start|>commentary<|content|>{text}<|channel_end|>]
    <|channel_start|>tools<|content|><toolcalls>
        <call id="call_0"><name>fn</name><arguments>{"k": "v"}</arguments></call>
    </toolcalls><|channel_end|>
and any other turn ends with a final channel instead. The first visible channel
(commentary or final) is returned as `content`.

This parser sees what follows reasoning (see olala_reasoning_parser.py, same
folder): text that starts with a channel marker, or plain final-channel text
when the prompt already opened final.
"""

import re
from collections.abc import Iterator, Sequence

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser

CHANNEL_START = "<|channel_start|>"
CHANNEL_END = "<|channel_end|>"
CONTENT = "<|content|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
END_OF_TEXT = "<|endoftext|>"

TOOLS = "tools"
VISIBLE_CHANNELS = ("final", "commentary")

_MARKER_RE = re.compile(
    "("
    + "|".join(
        re.escape(m)
        for m in (CHANNEL_START, CHANNEL_END, CONTENT, IM_START, IM_END, END_OF_TEXT)
    )
    + ")"
)


def _channel_events(text: str) -> Iterator[tuple[str, str | None, str]]:
    """("text" | "close", channel, text) events over `text`.

    The text starts inside an implicit final channel; a marker, or stray text
    taken as a channel name ("final<|content|>"), switches channel. Mirrors
    ChannelLexer in olala_reasoning_parser.py.
    """
    mode, channel, name = "content", "final", ""
    for piece in _MARKER_RE.split(text):
        if not piece:
            continue
        if piece in (CHANNEL_START, IM_START):
            if mode == "content":
                yield ("close", channel, "")
            mode, channel, name = "name", None, ""
        elif piece == CONTENT:
            if mode in ("name", "between"):
                mode, channel, name = "content", name.strip(), ""
        elif piece == CHANNEL_END:
            if mode == "content":
                yield ("close", channel, "")
            mode, channel, name = "between", None, ""
        elif piece in (IM_END, END_OF_TEXT):
            if mode == "content":
                yield ("close", channel, "")
            return
        elif mode == "content":
            yield ("text", channel, piece)
        else:
            name += piece


def split_channels(text: str) -> tuple[str, str | None]:
    """(first visible channel's text, first tools channel's text or None).

    Both are raw and grow monotonically with `text`, so streaming can diff them.
    """
    visible: list[str] = []
    visible_channel: str | None = None
    visible_done = False
    tools: list[str] | None = None
    tools_done = False
    for kind, channel, piece in _channel_events(text):
        if kind == "text":
            if channel in VISIBLE_CHANNELS and not visible_done:
                if visible_channel in (None, channel):
                    visible_channel = channel
                    visible.append(piece)
            elif channel == TOOLS and not tools_done:
                tools = (tools or []) + [piece]
        elif channel == visible_channel:
            visible_done = True
        elif channel == TOOLS and tools is not None:
            tools_done = True
    return "".join(visible), None if tools is None else "".join(tools)


class OlalaToolParser(ToolParser):
    """Tool-call parser for the Olala channels-v7 chat format."""

    ARGS_OPEN = "<arguments>"
    ARGS_CLOSE = "</arguments>"
    COMPLETE_CALL_RE = re.compile(
        r'<call\s+id="([^"]*)">'
        r"\s*<name>(.*?)</name>"
        r"\s*<arguments>(.*?)</arguments>"
        r"\s*</call>",
        re.DOTALL,
    )
    CALL_OPEN_RE = re.compile(r'<call\s+id="([^"]*)">')
    NAME_RE = re.compile(r"<name>(.*?)</name>", re.DOTALL)

    # The calls are XML, so vLLM's JSON handling of "required" and named
    # tool_choice cannot parse them: route those through the auto path.
    supports_required_and_named = False
    # Run this parser for streamed tool_choice="none" too, for clean content.
    parse_content_when_tool_choice_none = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self._sent_content_chars = 0
        self._sent_args_chars: list[int] = []
        # Ids for calls without one, stable across deltas.
        self._synth_ids: dict[int, str] = {}

    def _call_id(self, index: int, raw_id: str) -> str:
        if raw_id:
            return raw_id
        if index not in self._synth_ids:
            self._synth_ids[index] = make_tool_call_id()
        return self._synth_ids[index]

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ExtractedToolCallInformation:
        visible, tools_raw = split_channels(model_output)
        tool_calls = [
            ToolCall(
                id=self._call_id(i, m.group(1)),
                function=FunctionCall(
                    name=m.group(2).strip(), arguments=m.group(3).strip()
                ),
            )
            for i, m in enumerate(self.COMPLETE_CALL_RE.finditer(tools_raw or ""))
        ]
        return ExtractedToolCallInformation(
            tools_called=bool(tool_calls),
            tool_calls=tool_calls,
            content=visible.strip() or None,
        )

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    @staticmethod
    def _held_back(text: str, tag: str) -> int:
        """Length of the end of `text` that is a proper prefix of `tag`."""
        for n in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:n]):
                return n
        return 0

    def _args_so_far(self, after_name: str) -> str | None:
        """The call's `arguments` so far, never including part of </arguments>."""
        idx = after_name.find(self.ARGS_OPEN)
        if idx == -1:
            return None
        args = after_name[idx + len(self.ARGS_OPEN) :]
        close = args.find(self.ARGS_CLOSE)
        if close != -1:
            return args[:close]
        return args[: len(args) - self._held_back(args, self.ARGS_CLOSE)]

    def _content_delta(self, visible: str) -> str:
        # Non-streaming strips the content; only its start can be stripped here.
        delta = (
            visible.lstrip()
            if self._sent_content_chars == 0
            else visible[self._sent_content_chars :]
        )
        self._sent_content_chars = len(visible)
        return delta

    def _tool_call_deltas(self, tools_raw: str) -> list[DeltaToolCall]:
        deltas: list[DeltaToolCall] = []
        opens = list(self.CALL_OPEN_RE.finditer(tools_raw))
        for i, open_m in enumerate(opens):
            body_end = opens[i + 1].start() if i + 1 < len(opens) else len(tools_raw)
            body = tools_raw[open_m.end() : body_end]
            name_m = self.NAME_RE.search(body)
            if not name_m:
                break
            args = self._args_so_far(body[name_m.end() :]) or ""
            if i < len(self._sent_args_chars):
                args_delta = args[self._sent_args_chars[i] :]
                if args_delta:
                    self._sent_args_chars[i] = len(args)
                    deltas.append(
                        DeltaToolCall(
                            index=i, function=DeltaFunctionCall(arguments=args_delta)
                        )
                    )
            else:
                self._sent_args_chars.append(len(args))
                deltas.append(
                    DeltaToolCall(
                        index=i,
                        id=self._call_id(i, open_m.group(1)),
                        type="function",
                        function=DeltaFunctionCall(
                            name=name_m.group(1).strip(), arguments=args or None
                        ),
                    )
                )
        return deltas

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> DeltaMessage | None:
        visible, tools_raw = split_channels(current_text)
        content_delta = self._content_delta(visible)
        deltas = self._tool_call_deltas(tools_raw) if tools_raw else []
        if not content_delta and not deltas:
            return None
        return DeltaMessage(content=content_delta or None, tool_calls=deltas)

    # ------------------------------------------------------------------
    # Request adjustment
    # ------------------------------------------------------------------

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request.skip_special_tokens = False
        # A streamed request without tools defaults to tool_choice="none", and
        # vLLM then streams the raw text after reasoning, markers included.
        # "auto" routes it through this parser; with no tools the model has
        # nothing to call. Non-streaming content is already clean.
        if (
            getattr(request, "stream", False)
            and not getattr(request, "tools", None)
            and getattr(request, "tool_choice", None) == "none"
        ):
            request.tool_choice = "auto"
        return request
