"""Muse Glimmer's ATEM dialect: a turn is a run of addressed messages.

::

    <|start|>assistant to=self<|message|>We need to search.<|eom|>
    <|start|>assistant to=search<|message|><atem:function_calls>
    <atem:invoke name="search">
    <atem:parameter name="query">who founded it</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>

``to=self`` is reasoning, ``to=user`` (or a bare ``<|message|>`` header) is the visible
reply, and any other recipient is a tool whose body is an ``<atem:invoke>`` block. The
generation prompt ends at ``<|start|>assistant``, so a completion opens on a bare
`` to=...<|message|>`` header. The headers and terminators are special tokens, which is
why this dialect is the clearest case for parsing token ids rather than text.

The channel rules follow vLLM's ``muse_glimmer`` tool and reasoning parsers (the port
of the model's own ``response_schema``):

* Calls are *selected* from tool-addressed messages; an ``<atem:invoke>`` in reasoning
  or in the answer never fires (the latter is reported as
  :attr:`~focus.generation.dialects.base.Issue.CALL_IN_TEXT`).
* A message ends at its terminator *or* where the next header starts, so a reasoning
  message whose ``<|eom|>`` is missing cannot swallow the call after it.
* A tool registered as ``search`` is listed to the model as recipient ``"search.*"``,
  and the model then often writes ``search.search``. That doubled form is collapsed
  for dispatch; the history keeps the name as written so it re-renders exactly.

One deliberate difference: vLLM's Glimmer mode ``json.loads`` every parameter value, so
a string answer ``391`` arrives as an int. Here values are read by the tool's schema
(:attr:`~MuseDialect.text_arguments`), so ``391`` stays a string where a string is
declared.

The template renders a turn from message *fields* (``reasoning_content``, and
``tool_calls`` whose ``arguments`` must be a mapping), so the parse writes those
fields from the verbatim bodies -- the names and parameter text as written, not the
typed values -- which makes the history re-render to the exact tokens the model
generated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from focus.codec import Message
from focus.generation.dialects.base import (
    Dialect,
    Issue,
    ParsedTurn,
    SpanKind,
    TurnBuilder,
)

_RECIPIENT = re.compile(r"\bto=([A-Za-z0-9_.\-]+)")
_CALLS = re.compile(r"<atem:function_calls>.*?(?:</atem:function_calls>|\Z)", re.DOTALL)
_INVOKE = re.compile(r'<atem:invoke name="([^"]*)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_PARAMETER = re.compile(
    r'<atem:parameter name="([^"]*)"\s*>(.*?)</atem:parameter>', re.DOTALL
)
_TERMINATORS = ("eom", "eot", "end")
_REASONING = "self"
_CONTENT = (None, "user")


@dataclass(frozen=True)
class _Message:
    """One addressed message: its recipient, its body, whether it was terminated."""

    recipient: str | None
    body: str
    terminated: bool


@dataclass(frozen=True)
class _Written:
    """One call as the model wrote it: the name, and each parameter's text."""

    name: str
    arguments: dict[str, str]


class MuseDialect(Dialect):
    """Muse Glimmer's addressed messages and ATEM calls."""

    name: ClassVar[str] = "muse"
    markers: ClassVar[Mapping[str, str]] = {
        "start": "<|start|>",
        "message": "<|message|>",
        "eom": "<|eom|>",
        "eot": "<|eot|>",
        "end": "<|end_of_text|>",
    }
    turn_end: ClassVar[str | None] = "eot"
    text_arguments: ClassVar[bool] = True

    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        del prefix  # the header names the channel; the prompt adds nothing
        turn = TurnBuilder(self, tokens, tools)
        #: Each call as written -- name and parameter text -- for the history, which
        #: must re-render exactly (dispatch gets the name canonical, values typed).
        written: list[_Written] = []
        messages = self._messages(turn)
        if not messages:
            # No framing at all: read it as one answer whose calls still fire, the
            # way vLLM's parser does -- and say so.
            turn.issue(Issue.UNFRAMED)
            body = self.codec.decode(turn.tokens, skip_special_tokens=True)
            turn.span("text", 0, len(turn.tokens))
            self._invokes(turn, body, written)
            turn.say(_CALLS.sub("", body))
        for message in messages:
            if message.recipient == _REASONING:
                turn.think(message.body)
                if not message.terminated:
                    turn.issue(Issue.UNCLOSED_REASONING)
            elif message.recipient in _CONTENT:
                if _INVOKE.search(message.body):  # an echo in the answer, not a call
                    turn.issue(Issue.CALL_IN_TEXT)
                turn.say(_CALLS.sub("", message.body))
            else:
                if not message.terminated:
                    turn.issue(Issue.UNCLOSED_CALL)
                if not self._invokes(turn, message.body, written):
                    # The header still names the tool, so the error can too.
                    recipient = message.recipient or ""
                    written.append(_Written(recipient, {}))
                    turn.call(_canonical(recipient), None, raw=message.body)
        parsed = turn.build(stop_reason)
        return replace(parsed, message=self._history(turn, parsed, written))

    def _messages(self, turn: TurnBuilder) -> list[_Message]:
        """Segment the completion into addressed messages, labelling every token."""
        tokens = turn.tokens
        pieces = self.pieces(tokens)
        out: list[_Message] = []
        i = 0
        while i < len(pieces):
            header = i
            while i < len(pieces) and pieces[i].marker != "message":
                i += 1
            if i == len(pieces):
                # A header that never reached <|message|>: scaffolding, cut off.
                if out:
                    turn.span("markup", pieces[header].start, len(tokens))
                return out
            head = self.codec.decode(
                tokens[pieces[header].start : pieces[i].start], skip_special_tokens=True
            )
            match = _RECIPIENT.search(head)
            recipient = match[1] if match else None
            channel = recipient or ""
            turn.span("markup", pieces[header].start, pieces[i].end, channel)
            body_start = pieces[i].end
            i += 1
            while i < len(pieces) and pieces[i].marker not in (*_TERMINATORS, "start"):
                i += 1
            body_end = pieces[i].start if i < len(pieces) else len(tokens)
            terminated = i < len(pieces) and pieces[i].marker in _TERMINATORS
            turn.span(_kind(recipient), body_start, body_end, channel)
            out.append(
                _Message(recipient, turn.decode(body_start, body_end), terminated)
            )
            if terminated:
                turn.span("markup", pieces[i].start, pieces[i].end, channel)
                i += 1
        return out

    @staticmethod
    def _invokes(turn: TurnBuilder, body: str, written: list[_Written]) -> bool:
        """Record every ``<atem:invoke>`` in ``body`` as a call; whether any was."""
        found = False
        for match in _INVOKE.finditer(body):
            found = True
            call = _Written(match[1].strip(), dict(_PARAMETER.findall(match[2])))
            written.append(call)
            turn.call(_canonical(call.name), call.arguments)
        return found

    @staticmethod
    def _history(
        turn: TurnBuilder, parsed: ParsedTurn, written: list[_Written]
    ) -> Message:
        """The fields the template renders, verbatim, so the history re-renders to
        the generated tokens. A tool reply finds its tool's name by call id."""
        message: Message = {"role": "assistant", "content": "".join(turn.text)}
        reasoning = "".join(turn.reasoning)
        if reasoning:
            message["reasoning_content"] = reasoning
        if parsed.turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": as_written.name,
                        "arguments": as_written.arguments,
                    },
                }
                for call, as_written in zip(
                    parsed.turn.tool_calls, written, strict=True
                )
            ]
        return message

    def example_call(self, name: str, arguments: Mapping[str, str]) -> str:
        params = "".join(
            f'<atem:parameter name="{key}">{value}</atem:parameter>\n'
            for key, value in arguments.items()
        )
        return (
            f"to={name}\n\n<atem:function_calls>\n"
            + f'<atem:invoke name="{name}">\n{params}</atem:invoke>\n'
            + "</atem:function_calls>"
        )


def _kind(recipient: str | None) -> SpanKind:
    if recipient == _REASONING:
        return "reasoning"
    if recipient in _CONTENT:
        return "text"
    return "call"


def _canonical(name: str) -> str:
    """``search.search`` -> ``search``: a bare tool name the model namespaced itself.

    Only the exactly doubled form collapses. Keeping just the last segment would not be
    safe: ``weather.get`` must not dispatch to a tool registered as ``calendar.get``.
    """
    head, dot, tail = name.partition(".")
    return head if dot and head == tail else name


__all__ = ["MuseDialect"]
