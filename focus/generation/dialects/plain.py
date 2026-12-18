"""The trivial dialect: a completion is its text, with no reasoning and no calls.

For models (and tests) with no tool-call format: an env that reads text gets the whole
completion, decoded without special tokens. A context manager that continues one
response in token segments uses it too, since a segment is not a turn to interpret.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from focus.generation.dialects.base import Dialect, ParsedTurn, TurnBuilder


class PlainDialect(Dialect):
    """Everything is visible text.

    Exact appending needs to know the token that closes a turn; a subclass for a
    concrete template declares it (``markers = {"turn_end": "<|im_end|>"}`` and
    ``turn_end = "turn_end"``).
    """

    name: ClassVar[str] = "plain"
    supports_tools: ClassVar[bool] = False

    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        del prefix, tools
        return text_turn(self, tokens, stop_reason)


def text_turn(dialect: Dialect, tokens: Sequence[int], stop_reason: str) -> ParsedTurn:
    """``tokens`` as one run of visible text, recorded as such in the history."""
    turn = TurnBuilder(dialect, tokens)
    text = dialect.codec.decode(turn.tokens, skip_special_tokens=True)
    turn.say(text)
    turn.span("text", 0, len(turn.tokens))
    return turn.build(stop_reason, message={"role": "assistant", "content": text})


__all__ = ["PlainDialect", "text_turn"]
