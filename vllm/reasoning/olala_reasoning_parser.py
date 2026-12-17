# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala reasoning parser for the channels-v7 chat template (vLLM olala-v0.33).

From the Olala-v1.1 checkpoint repository (parsers/), registered as `olala`. It also reads Olala 1.0
outputs (analysis prefilled, then final and/or tools); the 1.0 parser stays available as `olala_v1_0`.

An assistant turn is
    [analysis]  then  [commentary] tools  |  final
and the v7 generation prompt pre-fills its start:
    thinking on              ...assistant<|channel_start|>analysis<|content|>
    thinking off, tools      ...assistant<|channel_start|>
    thinking off, no tools   ...assistant<|channel_start|>final<|content|>

The analysis channel goes to `reasoning`. Reasoning ends where the content of
the first other channel starts. From there on the tool parser
(olala_tool_parser.py, same folder) owns the text, so serve with
`--enable-auto-tool-choice --tool-call-parser olala`.
"""

import re
from collections.abc import Iterable, Iterator, Sequence

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.mcp.tool_server import ToolServer
from vllm.reasoning import ReasoningParser
from vllm.tokenizers import TokenizerLike

CHANNEL_START = "<|channel_start|>"
CHANNEL_END = "<|channel_end|>"
CONTENT = "<|content|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
END_OF_TEXT = "<|endoftext|>"

ANALYSIS = "analysis"
TOOLS = "tools"
VISIBLE_CHANNELS = ("final", "commentary")
CHANNEL_NAMES = (ANALYSIS, *VISIBLE_CHANNELS, TOOLS)
TOOLS_MARKER = f"{CHANNEL_START}{TOOLS}{CONTENT}"

_MARKER_RE = re.compile(
    "("
    + "|".join(
        re.escape(m)
        for m in (CHANNEL_START, CHANNEL_END, CONTENT, IM_START, IM_END, END_OF_TEXT)
    )
    + ")"
)
_BARE_NAME_RE = re.compile(
    r"\s*(?:" + "|".join(CHANNEL_NAMES) + ")" + re.escape(CONTENT)
)
_COMPLETE_CALL_RE = re.compile(
    r'<call\s+id="[^"]*">\s*<name>.*?</name>\s*<arguments>.*?</arguments>\s*</call>',
    re.DOTALL,
)

# The v7 generation prompt, after "<|im_start|>assistant".
_PREFILL_THINKING = f"{CHANNEL_START}{ANALYSIS}{CONTENT}"
_PREFILL_TOOLS = CHANNEL_START
_PREFILL_PLAIN = f"{CHANNEL_START}final{CONTENT}"


class ChannelLexer:
    """Tracks the open channel of one assistant turn over its rendered text.

    `feed` yields ("open", channel, end), ("text", channel, text, end) and
    ("close", channel, end) events, `end` being the offset in the fed text just
    past the piece. Stray text between channels is taken as a channel name, so a
    bare "final<|content|>" (after a pre-filled <|channel_start|>) opens final.
    """

    def __init__(self, mode: str = "between", channel: str | None = None):
        self.mode = mode  # between | name | content | done
        self.channel = channel
        self.name = ""

    @classmethod
    def after(cls, text: str) -> "ChannelLexer":
        """The lexer state at the end of `text` (an assistant turn prefix)."""
        lexer = cls()
        for _ in lexer.feed(text):
            pass
        return lexer

    def feed(self, text: str) -> Iterator[tuple]:
        end = 0
        for piece in _MARKER_RE.split(text):
            if not piece:
                continue
            end += len(piece)
            if piece in (CHANNEL_START, IM_START):
                if self.mode == "content":
                    yield ("close", self.channel, end)
                self.mode, self.channel, self.name = "name", None, ""
            elif piece == CONTENT:
                if self.mode in ("name", "between"):
                    self.mode, self.channel = "content", self.name.strip()
                    self.name = ""
                    yield ("open", self.channel, end)
            elif piece == CHANNEL_END:
                if self.mode == "content":
                    yield ("close", self.channel, end)
                self.mode, self.channel, self.name = "between", None, ""
            elif piece in (IM_END, END_OF_TEXT):
                if self.mode == "content":
                    yield ("close", self.channel, end)
                self.mode, self.channel = "done", None
            elif self.mode == "content":
                yield ("text", self.channel, piece, end)
            elif self.mode in ("name", "between"):
                self.name += piece


def thinking_enabled(chat_template_kwargs: dict | None) -> bool:
    """Mirror the v7 template: reasoning_effort, then enable_thinking, else on."""
    kwargs = chat_template_kwargs or {}
    effort = kwargs.get("reasoning_effort")
    if effort is not None:
        return str(effort).lower() not in ("none", "disabled")
    enable = kwargs.get("enable_thinking")
    if enable is None:
        return True
    if isinstance(enable, str):
        return enable.lower() not in ("false", "0", "no", "off", "none", "disabled")
    return bool(enable)


class OlalaParser(ReasoningParser):
    """Reasoning parser for the Olala channels-v7 chat format."""

    # How far back a channel name can start before its <|content|>.
    _MAX_NAME_TOKENS = 16

    @property
    def reasoning_start_str(self) -> str:
        return _PREFILL_THINKING

    @property
    def reasoning_end_str(self) -> str:
        return CHANNEL_END

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        vocab = self.vocab
        self._channel_start_id = vocab[CHANNEL_START]
        self._channel_end_id = vocab[CHANNEL_END]
        self._content_id = vocab[CONTENT]
        self._im_start_id = vocab[IM_START]
        self._im_end_id = vocab[IM_END]
        self._name_stops = {
            self._channel_start_id,
            self._channel_end_id,
            self._content_id,
            self._im_start_id,
            self._im_end_id,
        }
        self._chat_template_kwargs = kwargs.get("chat_template_kwargs") or {}
        # Text of the prompt's last turn after "<|im_start|>", when known.
        self._prompt_turn: str | None = None
        # Streaming state.
        self._stream: ChannelLexer | None = None
        self._stream_pos = 0

    # ------------------------------------------------------------------
    # Where the output starts
    # ------------------------------------------------------------------

    def _turn_start(self, ids: Sequence[int]) -> int:
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] in (self._im_start_id, self._im_end_id):
                return i + 1
        return 0

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        ids = list(prompt_token_ids)
        self._prompt_turn = self.model_tokenizer.decode(
            ids[self._turn_start(ids) :], skip_special_tokens=False
        )

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        self.set_prompt_token_ids(prompt_token_ids)

    def _initial_lexer(self, request=None, output: str = "") -> ChannelLexer:
        """The channel state the output starts in."""
        if self._prompt_turn is not None:
            return ChannelLexer.after(self._prompt_turn)
        # No prompt: re-derive the generation prompt the v7 template rendered.
        kwargs = self._chat_template_kwargs
        if not kwargs and request is not None:
            kwargs = getattr(request, "chat_template_kwargs", None) or {}
        if thinking_enabled(kwargs):
            prefill = _PREFILL_THINKING
        elif getattr(request, "tools", None) or _BARE_NAME_RE.match(output):
            prefill = _PREFILL_TOOLS
        else:
            prefill = _PREFILL_PLAIN
        return ChannelLexer.after(prefill)

    # ------------------------------------------------------------------
    # Token-level reasoning end (also used by the engine for structured
    # outputs, on prompt + output ids: keep these pure)
    # ------------------------------------------------------------------

    def _opens_answer(self, ids: Sequence[int], k: int) -> bool:
        """Whether ids[k] is a <|content|> opening a channel other than analysis."""
        if ids[k] != self._content_id:
            return False
        j = k - 1
        while (
            j >= 0 and k - j <= self._MAX_NAME_TOKENS and ids[j] not in self._name_stops
        ):
            j -= 1
        name = self.model_tokenizer.decode(list(ids[j + 1 : k])).strip()
        return name != ANALYSIS

    def _answer_start(self, ids: Sequence[int], start: int) -> int | None:
        for k in range(start, len(ids)):
            if self._opens_answer(ids, k):
                return k + 1
        return None

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """True once the current turn has opened a channel other than analysis."""
        return self._answer_start(input_ids, self._turn_start(input_ids)) is not None

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        n = len(list(delta_ids))
        return self._answer_start(input_ids, max(len(input_ids) - n, 0)) is not None

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        start = self._answer_start(input_ids, self._turn_start(input_ids))
        return [] if start is None else list(input_ids[start:])

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        lexer = self._initial_lexer()
        mode, channel = lexer.mode, lexer.channel
        name: list[int] = []
        count = 0
        for tok in token_ids:
            if tok == self._channel_start_id:
                mode, name = "name", []
            elif tok == self._content_id:
                if mode != "content":
                    mode = "content"
                    channel = self.model_tokenizer.decode(name).strip()
            elif tok == self._channel_end_id:
                mode, name = "between", []
            elif tok in (self._im_end_id, self._im_start_id):
                break
            elif mode == "content":
                count += channel == ANALYSIS
            else:
                name.append(tok)
        return count

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------

    @staticmethod
    def _tools_expected(request) -> bool:
        """Whether the tool parser runs on `content`: only then may it carry the
        raw tools channel, which nothing else would strip."""
        if request is None:
            return True
        if not getattr(request, "tools", None):
            return False
        return getattr(request, "tool_choice", None) != "none"

    def extract_reasoning(
        self, model_output: str, request
    ) -> tuple[str | None, str | None]:
        lexer = self._initial_lexer(request, model_output)
        analysis: list[str] = []
        visible: list[str] = []
        visible_channel: str | None = None
        visible_done = False
        tools: list[str] = []
        tools_state = "none"  # none | open | closed
        for event in lexer.feed(model_output):
            kind, channel = event[0], event[1]
            if kind == "text":
                text = event[2]
                if channel == ANALYSIS:
                    analysis.append(text)
                elif channel in VISIBLE_CHANNELS and not visible_done:
                    if visible_channel in (None, channel):
                        visible_channel = channel
                        visible.append(text)
                elif channel == TOOLS and tools_state != "closed":
                    tools_state = "open"
                    tools.append(text)
            elif kind == "close":
                if channel == visible_channel:
                    visible_done = True
                elif channel == TOOLS and tools_state == "open":
                    tools_state = "closed"

        reasoning = "".join(analysis).strip() or None
        content = "".join(visible).strip() or None
        tools_raw = "".join(tools)
        # Hand the tool parser the tools channel only when it holds a complete
        # call: without one, vLLM returns this `content` as is.
        if self._tools_expected(request) and _COMPLETE_CALL_RE.search(tools_raw):
            content = f"{content or ''}{TOOLS_MARKER}{tools_raw}{CHANNEL_END}"
        return reasoning, content

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        if self._stream is None:
            self._stream = self._initial_lexer(output=current_text)
            self._stream_pos = len(current_text) - len(delta_text)
        text = current_text[self._stream_pos :]
        self._stream_pos = len(current_text)

        reasoning: list[str] = []
        content = None
        for event in self._stream.feed(text):
            kind, channel = event[0], event[1]
            if kind == "text" and channel == ANALYSIS:
                reasoning.append(event[2])
            elif kind == "open" and channel != ANALYSIS:
                # Reasoning ends here (is_reasoning_end_streaming agrees). vLLM
                # hands this `content` to the tool parser as the start of its
                # text, so keep the channel marker: it tells final, commentary
                # and tools apart.
                content = f"{CHANNEL_START}{channel}{CONTENT}{text[event[2] :]}"
                break

        if not reasoning and content is None:
            return None
        return DeltaMessage(reasoning="".join(reasoning) or None, content=content)

    # ------------------------------------------------------------------
    # Request adjustment
    # ------------------------------------------------------------------

    def adjust_request(self, request):
        request.skip_special_tokens = False
        return request

    def prepare_structured_tag(
        self, original_tag: str | None, tool_server: ToolServer | None
    ) -> str | None:
        return None
