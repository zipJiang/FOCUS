"""Showing a conversation back to a model: ``role: content``, calls flattened.

The rollout's source of truth is a list of messages, and the loop's own direction of
travel is forward -- render them to token ids and generate. This module is the *other*
direction: :func:`format_transcript` renders messages back into flat text for another
model to read (a summarizing fold, a critic's view of a rollout).

Each message is read through the model's dialect (:meth:`Dialect.view
<focus.generation.dialects.Dialect.view>`), so a transcript shows what was *said* and
*done* -- visible text and inert ``[tool call: ...]`` lines -- in one form whatever
dialect wrote it, and never the reasoning or the raw call markup. A call rendered
verbatim is read as content rather than as a thing that happened: a fold imitates the
calls it can see, and a critic asked to score an answer is handed markup instead.
Without a dialect, only structured fields are read (``content`` is shown as is).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from focus.codec import Message
from focus.generation.dialects import Dialect, ToolTurn
from focus.generation.dialects.base import structured_view

#: How much of a flattened call to keep: enough to be a reminder that one happened, not
#: a transcript of it.
_CALL_CHARS = 200


def format_transcript(
    messages: Sequence[Message],
    *,
    sep: str = "\n",
    dialect: Dialect | None = None,
) -> str:
    """``role: text`` join, calls flattened -- for folds and reward views."""
    return sep.join(f"{m['role']}: {message_text(m, dialect)}" for m in messages)


def message_text(message: Message, dialect: Dialect | None = None) -> str:
    """One message's visible text, each call appended as an inert line."""
    turn: ToolTurn = (
        dialect.view(message) if dialect is not None else structured_view(message)
    )
    lines = [turn.text] if turn.text else []
    for call in turn.tool_calls:
        # Truncated mid-word, not on a word boundary: compact JSON arguments can be
        # one long "word", and dropping all of it hides the call.
        written = (
            call.raw
            if call.raw is not None
            else json.dumps(call.arguments, ensure_ascii=False)
        )
        body = " ".join(f"{call.name} {written}".split())
        clipped = body if len(body) <= _CALL_CHARS else body[:_CALL_CHARS] + "..."
        lines.append(f"[tool call: {clipped}]")
    return "\n".join(lines)


__all__ = ["format_transcript", "message_text"]
