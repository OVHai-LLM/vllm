# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Olala parsers: streamed content and tool calls must equal non-streamed ones.

The model sometimes writes the final channel twice before <|im_end|>:

    ...<|channel_end|><|channel_start|>final<|content|>X<|channel_end|>
    <|channel_start|>final<|content|>X<|channel_end|><|im_end|>

Non-streaming keeps the first final channel only. Streaming used to return
"XX" glued together (and, at some chunkings, the second copy lost its first
token), which broke code answers served through a streaming gateway.

Also: a tools channel that arrives in the same delta as the final marker
used to be dropped in streaming.
"""

import os

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.tokenizers.registry import get_tokenizer

MODEL = os.environ.get("OLALA_TEST_TOKENIZER", "OVHaiLLM/Olala-v1.0-mini-7A1B")

PROMPT = (
    "<|im_start|>user<|content|>hi<|im_end|>"
    "<|im_start|>assistant<|channel_start|>analysis<|content|>"
)
CODE = "def f(x):\n    return x * 2"
FINAL = "<|channel_start|>final<|content|>"
END = "<|channel_end|>"

ONE_FINAL = f"Think.{END}{FINAL}{CODE}{END}<|im_end|>"
TWO_FINALS = f"Think.{END}{FINAL}{CODE}{END}{FINAL}{CODE}{END}<|im_end|>"
TWO_FINALS_DIFFERENT = (
    f"Think.{END}{FINAL}{CODE}{END}{FINAL}def f(x):\n    return 2*x{END}<|im_end|>"
)
FINAL_THEN_TOOLS = (
    f"Think.{END}{FINAL}Let me call it.{END}"
    '<|channel_start|>tools<|content|><toolcalls><call id="c1"><name>get</name>'
    '<arguments>{"a": 1}</arguments></call></toolcalls>'
    f"{END}<|im_end|>"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
            },
        },
    }
]


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL, trust_remote_code=True)


@pytest.fixture(scope="module")
def parser_cls(tokenizer):
    return ParserManager.get_parser(
        tool_parser_name="olala",
        reasoning_parser_name="olala",
        enable_auto_tools=True,
        model_name=MODEL,
        tokenizer=tokenizer,
    )


def _request(stream: bool, tools):
    return ChatCompletionRequest(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        tools=tools,
        **({"tool_choice": "auto"} if tools else {}),
    )


def _non_streamed(parser_cls, tokenizer, text, tools):
    request = _request(False, tools)
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    request = parser.adjust_request(request)
    ids = tokenizer.encode(text, add_special_tokens=False)
    _, content, calls = parser.parse(
        text, request, enable_auto_tools=True, model_output_token_ids=ids
    )
    return (content or "").strip(), [(c.name, c.arguments) for c in calls or []]


def _streamed(parser_cls, tokenizer, text, tools, chunk):
    request = _request(True, tools)
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    request = parser.adjust_request(request)
    prompt_ids = tokenizer.encode(PROMPT, add_special_tokens=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    content, calls = "", {}
    for start in range(0, len(ids), chunk):
        delta_ids = ids[start : start + chunk]
        delta = parser.parse_delta(
            tokenizer.decode(delta_ids, skip_special_tokens=False),
            delta_ids,
            request,
            prompt_ids,
            finished=start + chunk >= len(ids),
        )
        if delta is None:
            continue
        content += delta.content or ""
        for call in delta.tool_calls or []:
            name, args = calls.get(call.index, ("", ""))
            if call.function is not None:
                name += call.function.name or ""
                args += call.function.arguments or ""
            calls[call.index] = (name, args)
    return content.strip(), list(calls.values())


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 10_000])
@pytest.mark.parametrize(
    "text",
    [ONE_FINAL, TWO_FINALS, TWO_FINALS_DIFFERENT],
    ids=["one_final", "two_finals", "two_finals_different"],
)
def test_streamed_content_keeps_first_final_only(parser_cls, tokenizer, text, chunk):
    expected = _non_streamed(parser_cls, tokenizer, text, None)
    assert expected == (CODE, [])
    assert _streamed(parser_cls, tokenizer, text, None, chunk) == expected


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 10_000])
def test_final_then_tools(parser_cls, tokenizer, chunk):
    # chunk=10_000: the final marker and the whole tools channel arrive in one
    # delta. The reasoning parser used to keep only the final channel's text
    # from that delta, so the tool parser never saw the tools channel.
    expected = _non_streamed(parser_cls, tokenizer, FINAL_THEN_TOOLS, TOOLS)
    assert expected == ("Let me call it.", [("get", '{"a": 1}')])
    assert _streamed(parser_cls, tokenizer, FINAL_THEN_TOOLS, TOOLS, chunk) == expected
