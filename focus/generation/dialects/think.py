"""The ``[reasoning] </think> [text] <tool_call>...</tool_call>`` family.

Hermes (Qwen2.5) and Qwen3.5 write a turn the same way and differ only *inside* a call
block -- a JSON object for Hermes, nested ``<function=...>`` XML for Qwen3.5 -- so this
module is the turn grammar and a subclass is one :meth:`ThinkDialect.decode_call`.

The reasoning region is decided with the prompt in view. Qwen3.5's generation prompt
ends in an open ``<think>``, so a completion with no ``</think>`` is reasoning that was
cut off (:attr:`~focus.generation.dialects.base.Issue.UNCLOSED_REASONING`), not an
answer. Without that opener (Qwen2.5, or a non-thinking template) a completion with no
``</think>`` is all visible. A ``</think>`` with no opener in sight is read the way
qwen-agent reads it: everything before it was thought.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from focus.codec import Message
from focus.generation.dialects.base import (
    Dialect,
    Issue,
    ParsedTurn,
    Piece,
    ToolTurn,
    TurnBuilder,
)

_CALL_MARKERS = ("call_open", "call_close")
#: What ends a call block: its closer, or the turn ending without one.
_CALL_ENDS = ("call_close", "turn_end", "eos")


class ThinkDialect(Dialect):
    """The turn grammar shared by ``<tool_call>`` dialects; subclasses decode a block.

    Override :meth:`decode_call` (block body -> ``(name, arguments)``) and
    :meth:`write_call` (for :meth:`example_call`). Override :attr:`markers` for a
    model that spells the same grammar with other tokens. A format that writes
    argument values as text sets :attr:`text_arguments`.
    """

    markers: ClassVar[Mapping[str, str]] = {
        "think_open": "<think>",
        "think_close": "</think>",
        "call_open": "<tool_call>",
        "call_close": "</tool_call>",
        "turn_end": "<|im_end|>",
        "eos": "<|endoftext|>",
    }
    turn_end: ClassVar[str | None] = "turn_end"

    def decode_call(self, body: str) -> tuple[str, Mapping[str, Any] | None]:
        """A block body as ``(name, arguments as written)``.

        ``arguments`` is ``None`` when the body does not decode, with ``name`` still
        given if the format names the tool apart from its arguments, else ``""``.
        """
        raise NotImplementedError

    def write_call(self, name: str, arguments: Mapping[str, str]) -> str:
        """One call's block body, as the model writes it (without the outer tags)."""
        raise NotImplementedError

    def example_call(self, name: str, arguments: Mapping[str, str]) -> str:
        open_, close = self.markers["call_open"], self.markers["call_close"]
        return f"{open_}\n{self.write_call(name, arguments)}\n{close}"

    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        turn = TurnBuilder(self, tokens, tools)
        pieces = self.pieces(turn.tokens)
        i = 0
        start = self._reasoning_start(turn.tokens, pieces, prefix)
        if start is not None:
            for piece in pieces[:start]:  # whitespace before the model's own opener
                self._say(turn, piece)
            i = self._read_reasoning(turn, pieces, start)
        while i < len(pieces):
            piece = pieces[i]
            if piece.marker == "call_open":
                i = self._read_call(turn, pieces, i)
                continue
            if piece.marker is None:
                self._say(turn, piece)
            else:
                turn.keep(piece)
                turn.span("markup", piece.start, piece.end)
            i += 1
        # History keeps the raw completion: record it without decoding it again.
        content = turn.history_text
        return turn.build(
            stop_reason,
            message=None
            if content is None
            else {"role": "assistant", "content": content},
        )

    def _say(self, turn: TurnBuilder, piece: Piece) -> None:
        """Visible text -- unless it spells out call markup as plain tokens."""
        text = turn.decode(piece.start, piece.end)
        if self.literal_markers(text, _CALL_MARKERS):
            turn.issue(Issue.LITERAL_MARKER)
        turn.say(text)
        turn.span("text", piece.start, piece.end)

    def _read_reasoning(self, turn: TurnBuilder, pieces: list[Piece], i: int) -> int:
        """Read reasoning from piece ``i`` through ``</think>``; the index after it."""
        for j in range(i, len(pieces)):
            piece = pieces[j]
            if piece.marker is None:
                turn.think(turn.decode(piece.start, piece.end))
                turn.span("reasoning", piece.start, piece.end)
                continue
            turn.keep(piece)
            if piece.marker in _CALL_MARKERS:  # thinking about a call is not one
                turn.issue(Issue.CALL_IN_REASONING)
                turn.think(self.markers[piece.marker])
                turn.span("reasoning", piece.start, piece.end)
                continue
            turn.span("markup", piece.start, piece.end)
            if piece.marker == "think_close":
                return j + 1
        turn.issue(Issue.UNCLOSED_REASONING)
        return len(pieces)

    def _read_call(self, turn: TurnBuilder, pieces: list[Piece], i: int) -> int:
        """Read the call block opened at piece ``i``; the index after it."""
        opener = pieces[i]
        end = i + 1
        while end < len(pieces) and pieces[end].marker not in _CALL_ENDS:
            end += 1
        closed = end < len(pieces) and pieces[end].marker == "call_close"
        body_end = pieces[end - 1].end if end > i + 1 else opener.end
        turn.keep(opener)
        body = turn.decode(opener.end, body_end)
        if closed:
            turn.keep(pieces[end])
        else:
            turn.issue(Issue.UNCLOSED_CALL)
        turn.span("call", opener.start, pieces[end].end if closed else body_end)
        name, arguments = self.decode_call(body)
        turn.call(name, arguments, raw=body)
        return end + 1 if closed else end

    def _reasoning_start(
        self, tokens: Sequence[int], pieces: list[Piece], prefix: Sequence[int]
    ) -> int | None:
        """The piece index reasoning starts at, or ``None`` if the turn has none."""
        if self.ends_with(prefix, "think_open"):
            return 0
        for index, piece in enumerate(pieces):
            if piece.marker == "think_open":
                if all(
                    p.marker is None and not self.text(tokens, p.start, p.end).strip()
                    for p in pieces[:index]
                ):
                    return index
                break
        if any(piece.marker == "think_close" for piece in pieces):
            return 0
        return None

    def view(self, message: Message) -> ToolTurn:
        """History keeps the raw completion as ``content``; read it as a turn."""
        if message.get("role") != "assistant" or not isinstance(
            message.get("content"), str
        ):
            return super().view(message)
        parsed = self.parse_tokens(self.codec.encode(message["content"])).turn
        structured = super().view(message)
        return ToolTurn(
            text=parsed.text,
            tool_calls=(*parsed.tool_calls, *structured.tool_calls),
            reasoning=parsed.reasoning or structured.reasoning,
            issues=parsed.issues,
        )


__all__ = ["ThinkDialect"]
