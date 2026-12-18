"""Extending the harness to a new model family: one dialect class, one registration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from focus.codec import ChatCodec
from focus.generation import PolicyFormat
from focus.generation.dialects import (
    Dialect,
    HermesDialect,
    MuseDialect,
    ParsedTurn,
    QwenXMLDialect,
    TurnBuilder,
    dialect_for_model,
    register_dialect,
)
from tests.helpers import FakeChatTokenizer, parse_turn


class BangDialect(Dialect):
    """A toy format: ``!name arg`` lines are calls, everything else is text.

    The whole of a new dialect: walk the format, report to a :class:`TurnBuilder`.
    """

    name = "bang"

    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        turn = TurnBuilder(self, tokens, tools)
        for line in self.codec.decode(turn.tokens).splitlines(keepends=True):
            if line.startswith("!"):
                name, _, arg = line[1:].strip().partition(" ")
                turn.call(name, {"arg": arg})
            else:
                turn.say(line)
        turn.span("text", 0, len(turn.tokens))
        return turn.build(stop_reason)


def test_built_in_families_resolve_by_model_name() -> None:
    tokenizer = FakeChatTokenizer()
    for model, cls in [
        ("Qwen/Qwen3.5-27B", QwenXMLDialect),
        ("Qwen/Qwen2.5-7B-Instruct", HermesDialect),
        ("meta-models/Muse-Glimmer-30B", MuseDialect),
    ]:
        format = PolicyFormat.resolve(model, tokenizer=tokenizer)
        assert type(format.dialect) is cls
        assert format.codec.tokenizer is tokenizer


def test_an_unknown_family_needs_a_profile() -> None:
    with pytest.raises(ValueError, match="supply a profile"):
        PolicyFormat.resolve("org/Unknown-1B", tokenizer=FakeChatTokenizer())
    with pytest.raises(ValueError, match="Unknown dialect"):
        PolicyFormat.resolve("org/X", tokenizer=FakeChatTokenizer(), profile="nope")


def test_a_registered_dialect_is_resolved_and_parses_turns() -> None:
    register_dialect(BangDialect, families=("bang-model-",))
    assert dialect_for_model("org/Bang-Model-3B") == "bang"
    format = PolicyFormat.resolve("org/Bang-Model-3B", tokenizer=FakeChatTokenizer())
    assert isinstance(format.dialect, BangDialect)
    turn = parse_turn("hello\n!search cats", BangDialect)
    assert turn.text == "hello"
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("search", {"arg": "cats"})
    ]
    # defaults a new dialect gets for free: history, transcript view
    parsed = format.dialect.parse_tokens(format.codec.encode("hi"))
    assert format.reply(parsed) == {"role": "assistant", "content": "hi"}
    assert format.dialect.view({"role": "assistant", "content": "hi"}).text == "hi"


def test_markers_must_encode_to_something() -> None:
    class Empty(Dialect):
        name = "empty"
        markers = {"x": ""}

        def parse_tokens(self, tokens, *, prefix=(), stop_reason="stop", tools=()):
            raise NotImplementedError

    with pytest.raises(ValueError, match="encode to nothing"):
        Empty(ChatCodec(FakeChatTokenizer()))
