"""Actions: what an environment receives from a parsed turn.

The dialect reads a completion once (:class:`~focus.generation.dialects.ParsedTurn`);
an :class:`ActionReader` then picks the slice of it the consumer acts on. Three kinds
cover the harness:

* ``"tool"`` -- the :class:`~focus.generation.dialects.ToolTurn` (reasoning, visible
  text, calls), for tool environments;
* ``"text"`` -- the visible text alone, for environments that read an answer;
* ``"tokens"`` -- the raw :class:`TokenChunk`, for context managers that continue one
  response in exact segments.

Keeping the choice here, separate from the dialect, is what lets one model drive a
tool env, a text env, and a segment-continuation rollout without three formats.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from focus.generation.dialects.base import ParsedTurn, ToolTurn
from focus.generation.types import TokenId

#: What an action is: reply text, a tool-calling turn, or an exact token chunk.
type ActionKind = Literal["text", "tool", "tokens"]


class ActionReader[A](ABC):
    """Choose the action a parsed turn expresses for one consumer."""

    #: The kind of action produced; ``None`` marks a task-specific reader.
    kind: ActionKind | None = None

    @abstractmethod
    def read(self, parsed: ParsedTurn) -> A:
        """Return the action ``parsed`` expresses."""


class ToolTurnReader(ActionReader[ToolTurn]):
    """The whole turn: reasoning, visible text, calls, and issues."""

    kind: ActionKind | None = "tool"

    def read(self, parsed: ParsedTurn) -> ToolTurn:
        return parsed.turn


class TextReader(ActionReader[str]):
    """The visible text -- never the reasoning, never the call markup."""

    kind: ActionKind | None = "text"

    def read(self, parsed: ParsedTurn) -> str:
        return parsed.turn.text


@dataclass(frozen=True)
class TokenChunk:
    """One generated segment and whether the model finished its response."""

    tokens: tuple[TokenId, ...]
    finished: bool


class TokenChunkReader(ActionReader[TokenChunk]):
    """The exact tokens. ``length`` leaves the response open; ``stop`` finishes it."""

    kind: ActionKind | None = "tokens"

    def read(self, parsed: ParsedTurn) -> TokenChunk:
        if parsed.stop_reason not in {"length", "stop"}:
            raise ValueError(f"Unexpected finish reason: {parsed.stop_reason}")
        return TokenChunk(parsed.tokens, parsed.stop_reason == "stop")


#: The built-in readers. Stateless, so one of each serves every agent.
_READERS: dict[ActionKind, ActionReader[Any]] = {
    "tool": ToolTurnReader(),
    "text": TextReader(),
    "tokens": TokenChunkReader(),
}


def reader_for(kind: ActionKind) -> ActionReader[Any]:
    """The built-in reader for ``kind``."""
    return _READERS[kind]


__all__ = [
    "ActionKind",
    "ActionReader",
    "TextReader",
    "TokenChunk",
    "TokenChunkReader",
    "ToolTurnReader",
    "reader_for",
]
