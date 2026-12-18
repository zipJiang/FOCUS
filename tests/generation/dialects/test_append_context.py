"""Appending renders a small probe context; it must agree with rendering everything.

``append_tokens`` renders only a stub user turn and the last assistant message before
the new messages, so a turn costs what its new messages cost. That is only sound if
real templates render new messages from their neighbours alone; this checks it against
a full-history render on pinned templates and, when cached, on the real tokenizers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from focus.codec import ChatCodec, Message
from focus.generation.dialects import (
    Dialect,
    HermesDialect,
    MuseDialect,
    QwenXMLDialect,
)
from tests.generation.dialects._tokenizers import MarkerTokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]

XML = (
    "<tool_call>\n<function=search>\n<parameter=query>\n{q}\n</parameter>\n"
    + "</function>\n</tool_call>"
)
JSON = (
    '<tool_call>\n{{"name": "search", "arguments": {{"query": "{q}"}}}}\n</tool_call>'
)
ATEM = (
    "<|start|>assistant to=search<|message|><atem:function_calls>\n"
    + '<atem:invoke name="search">\n<atem:parameter name="query">{q}'
    + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
)


def _completion(dialect: Dialect, calls: int, *, cut: bool, i: int) -> str:
    """One turn in ``dialect``'s own format: reasoning, ``calls`` calls, an ending."""
    queries = [f"q{i}-{j}" for j in range(calls)]
    if isinstance(dialect, MuseDialect):
        body = "".join(ATEM.format(q=q) + "<|eom|>" for q in queries[:-1])
        tail = (
            ATEM.format(q=queries[-1])
            if queries
            else ("<|start|>assistant to=user<|message|>done")
        )
        text = f" to=self<|message|>think {i}<|eom|>{body}{tail}"
        return text if cut else text + "<|eot|>"
    block = XML if isinstance(dialect, QwenXMLDialect) else JSON
    calls_text = "\n".join(block.format(q=q) for q in queries) or "done"
    text = f"think {i}\n</think>\n\n{calls_text}"
    return text if cut else text + "<|im_end|>"


def _conversation(
    dialect: Dialect, turns: int, *, user_between: bool
) -> tuple[list[Message], Sequence[int], list[Message]]:
    """History of ``turns`` tool exchanges ending in an assistant turn, and new msgs."""
    messages: list[Message] = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "question"},
    ]
    tokens: Sequence[int] = ()
    for i in range(turns):
        last = i == turns - 1
        tokens = dialect.codec.encode(
            _completion(dialect, calls=1 + i % 2, cut=last and turns % 2 == 0, i=i)
        )
        parsed = dialect.parse_tokens(tokens)
        messages.append(dialect.reply_message(parsed))
        replies = [
            {
                "role": "tool",
                "content": f"result {c.call_id}",
                "tool_call_id": c.call_id,
            }
            for c in parsed.turn.tool_calls
        ]
        if not last:
            messages.extend(replies)
            if user_between:
                messages.append({"role": "user", "content": f"nudge {i}"})
        else:
            new = replies or [{"role": "tool", "content": "No answer was recorded."}]
    if user_between:
        new = [*new, {"role": "user", "content": "final: answer now"}]
    return messages, tokens, new


def _full(dialect: Dialect) -> Callable[..., tuple[int, ...]]:
    """``append_tokens`` with the whole history as its context: the reference."""

    class Full(type(dialect)):  # type: ignore[misc]
        def append_context(self, history: Sequence[Message]) -> list[Message]:
            return list(history)

    full: Dialect = Full(dialect.codec)
    return full.append_tokens


def _dialects() -> list[tuple[str, Dialect]]:
    found: list[tuple[str, Dialect]] = [
        ("pinned-qwen35", QwenXMLDialect(ChatCodec(MarkerTokenizer("qwen35.jinja")))),
        (
            "pinned-qwen25",
            HermesDialect(ChatCodec(MarkerTokenizer("qwen25_hermes.jinja"))),
        ),
    ]
    try:
        from transformers import AutoTokenizer
    except ImportError:  # pragma: no cover
        return found
    for name, model, cls in [
        ("real-qwen35", "Qwen/Qwen3.5-27B", QwenXMLDialect),
        ("real-qwen25", "Qwen/Qwen2.5-7B-Instruct", HermesDialect),
        ("real-muse", "meta-models/Muse-Glimmer-30B", MuseDialect),
    ]:
        try:
            tokenizer: Any = AutoTokenizer.from_pretrained(model, local_files_only=True)
        except Exception:  # not cached here: covered where it is
            continue
        found.append((name, cls(ChatCodec(tokenizer))))
    return found


DIALECTS = _dialects()


@pytest.mark.parametrize(("name", "dialect"), DIALECTS, ids=[n for n, _ in DIALECTS])
@pytest.mark.parametrize("turns", [1, 2, 3])
@pytest.mark.parametrize("user_between", [False, True])
@pytest.mark.parametrize("tools", [False, True])
def test_the_probe_context_appends_what_the_full_history_would(
    name: str, dialect: Dialect, turns: int, user_between: bool, tools: bool
) -> None:
    del name
    history, tokens, new = _conversation(dialect, turns, user_between=user_between)
    schemas = TOOLS if tools else ()
    assert dialect.append_tokens(tokens, history, new, schemas) == _full(dialect)(
        tokens, history, new, schemas
    )
