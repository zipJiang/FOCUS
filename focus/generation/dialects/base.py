"""Dialects: how one model family writes a turn, read off the token ids it generated.

A :class:`Dialect` is the single place that knows a model's output format. Everything
that needs to understand a completion -- the env's action, the history message, a
compaction's kept text, a transcript, the exact tokens that continue a conversation --
asks the dialect, so supporting a new model family is one subclass and one
:func:`~focus.generation.dialects.registry.register_dialect` call.

Parsing is done on **token ids**, not decoded text. In every family the harness speaks
(Hermes, Qwen3.5, Muse Glimmer) the structural markers -- ``<think>``, ``<tool_call>``,
``<|start|>``, ``<|message|>``, ``<|eot|>`` ... -- are single added tokens, so splitting
on them is exact and decode-independent: no ``skip_special_tokens`` choice can erase
them, a marker the model spelled out as ordinary text is distinguishable from the real
one, and every piece of the turn comes with the token span it occupies. Only the bodies
between markers are decoded.

What a parse produces is a :class:`ParsedTurn`: the :class:`ToolTurn` an environment
acts on, the :class:`Span` s that label every completion token (for loss masks and
per-segment credit), and the :class:`Issue` s found on the way (for format rewards,
filtering, and monitoring). Nothing is silently repaired: a turn the parser had to
rescue says so.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from array import array
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, ClassVar, Literal

from focus.codec import ChatCodec, Message
from focus.generation.dialects.arguments import (
    json_object,
    schema_properties,
    typed_arguments,
)
from focus.generation.types import GenerateResult

#: What a completion token is: thought, said, an action, or format scaffolding.
type SpanKind = Literal["reasoning", "text", "call", "markup"]


class Issue(StrEnum):
    """A format problem a dialect found while reading a turn.

    Recorded on the turn (:attr:`ToolTurn.issues`, and on the logged
    :class:`~focus.harness.turn.Turn`) so a reward can penalize it, a trainer can
    filter on it, and a run can report its rate. Each issue says what was done about
    it in its own docstring-comment below; none of them is silent.
    """

    #: The completion stopped at the token limit (``stop_reason == "length"``).
    TRUNCATED = "truncated"
    #: Reasoning was opened (by the prompt or the model) and never closed; the whole
    #: tail is read as reasoning, so the turn has no visible text.
    UNCLOSED_REASONING = "unclosed_reasoning"
    #: A call block was opened and never closed; its body is still decoded if it can be.
    UNCLOSED_CALL = "unclosed_call"
    #: A call whose body could not be decoded; it stays a call (carrying its text as
    #: ``ToolCall.raw``) so dispatch reports the problem back to the model instead of
    #: the turn reading as an answer.
    UNDECODABLE_CALL = "undecodable_call"
    #: Call markup inside the reasoning region; ignored (reasoning never acts).
    CALL_IN_REASONING = "call_in_reasoning"
    #: Call markup inside the visible answer channel; ignored (an echo, not an action).
    CALL_IN_TEXT = "call_in_text"
    #: A structural marker written as ordinary text tokens rather than the marker token;
    #: left as text, because the tokens are not the format the template renders.
    LITERAL_MARKER = "literal_marker"
    #: The dialect's framing was missing entirely; the completion was read leniently.
    UNFRAMED = "unframed"
    #: Neither visible text nor a call (reasoning alone, or nothing at all).
    EMPTY = "empty"


@dataclass(frozen=True)
class Span:
    """A labelled run of completion tokens, ``[start, end)`` into ``ParsedTurn.tokens``.

    ``channel`` names where it was addressed when the dialect has addressing (Muse's
    ``to=self`` / ``to=user`` / ``to=<tool>``); it is empty otherwise.
    """

    kind: SpanKind
    start: int
    end: int
    channel: str = ""

    def __len__(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class ToolCall:
    """One parsed call: the function name and its arguments as JSON values.

    ``arguments`` are typed alike whichever format the model wrote them in: a JSON
    format carries its own types, and one that writes every value as text is read by
    the tool's schema (:attr:`Dialect.text_arguments`). Treat them as read-only.

    ``raw`` is set only when the call could not be decoded: its text as written, with
    ``arguments`` empty (and ``name`` empty unless the format names the tool apart from
    its arguments). Dispatch reports such a call back to the model.

    ``call_id`` is unique to the completion that made the call. A tool reply carries
    it back as ``tool_call_id``, which is how templates that label results by call
    (Muse's) find the tool's name, and how a submit that wins over its siblings
    answers each of them.
    """

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    raw: str | None = None


@dataclass(frozen=True)
class ToolTurn:
    """What an environment acts on: the reasoning, the visible text, and the calls.

    The three are disjoint slices of one completion. A turn that did nothing but call
    a tool therefore has no visible text. ``issues`` travel with it so an env can
    shape its reward on format problems without knowing the dialect.
    """

    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str = ""
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True)
class ParsedTurn:
    """A completion read by its dialect: the action, its token spans, and its issues.

    ``spans`` tile ``tokens`` exactly, in order. ``message`` is the history message
    this reply is recorded as, when the parse could build it from what it already
    decoded (see :meth:`Dialect.reply_message`); ``None`` leaves that to a decode.
    """

    turn: ToolTurn
    tokens: tuple[int, ...]
    spans: tuple[Span, ...] = ()
    stop_reason: str = "stop"
    message: Message | None = None

    @property
    def issues(self) -> tuple[Issue, ...]:
        return self.turn.issues


@dataclass(frozen=True)
class Piece:
    """A run of tokens between markers (``marker is None``), or one marker."""

    start: int
    end: int
    marker: str | None = None


class AppendError(ValueError):
    """The template cannot extend this conversation by appending tokens."""


class Dialect(ABC):
    """One model family's output format, bound to its tokenizer.

    Subclasses declare :attr:`markers` (role -> literal text) and implement
    :meth:`parse_tokens`: split the completion with :meth:`pieces`, walk the format,
    and report what it holds to a :class:`TurnBuilder`, whose ``build`` produces the
    :class:`ParsedTurn`. Everything else -- history messages, transcript views, exact
    appending -- has a working default.

    ``codec`` is bound at construction because a dialect's markers are token ids, and
    ids only mean something under one tokenizer. Markers are encoded once here; one
    that is not a single token still works (it is matched as an id sequence), so a
    character-level test tokenizer and a production BPE use the same code path.
    """

    #: Registry name; also the profile users pass to ``PolicyFormat.resolve``.
    name: ClassVar[str] = ""
    #: Structural markers this dialect splits on, by role name.
    markers: ClassVar[Mapping[str, str]] = {}
    #: The marker that closes an assistant turn in the rendered template.
    turn_end: ClassVar[str | None] = None
    #: Whether actions live in the generated tokens. ``False`` only for a backend's
    #: structured channel, whose actions never were tokens (see ``NativeDialect``).
    trainable: ClassVar[bool] = True
    #: Whether parsing reads ``GenerateResult.native_tool_calls``.
    requires_native_channel: ClassVar[bool] = False
    #: Whether the dialect can express tool calls at all.
    supports_tools: ClassVar[bool] = True
    #: Whether the format writes every argument value as text, with no types (Qwen3.5's
    #: XML, Muse's ATEM). The values are then read by the tool's schema when the call
    #: is recorded (see :mod:`~focus.generation.dialects.arguments`); a JSON format
    #: leaves this ``False`` and its values keep the types the model wrote.
    text_arguments: ClassVar[bool] = False

    def __init__(self, codec: ChatCodec) -> None:
        self.codec = codec
        self._ids: dict[str, tuple[int, ...]] = {
            role: tuple(codec.encode(text)) for role, text in self.markers.items()
        }
        empty = [role for role, ids in self._ids.items() if not ids]
        if empty:
            raise ValueError(f"{self.name} markers encode to nothing: {empty}")
        self._by_first: dict[int, list[str]] = {}
        # Longest first, so a marker that prefixes another never shadows it.
        for role in sorted(self._ids, key=lambda r: -len(self._ids[r])):
            self._by_first.setdefault(self._ids[role][0], []).append(role)
        self._first = frozenset(self._by_first)
        #: Each marker as the history stores it: dropped when it is a special token.
        self._kept = {
            role: "" if set(ids) <= codec.special_ids else self.markers[role]
            for role, ids in self._ids.items()
        }

    # ------------------------------------------------------------------ parsing

    def parse(
        self,
        result: GenerateResult,
        *,
        prefix: Sequence[int] = (),
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        """Read one generation.

        ``prefix`` is the prompt it continued, when known; ``tools`` are the schemas
        it was offered, which type the arguments of a :attr:`text_arguments` format.
        """
        return self.parse_tokens(
            result.tokens, prefix=prefix, stop_reason=result.stop_reason, tools=tools
        )

    @abstractmethod
    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        """Read a completion given as token ids (see :meth:`parse`)."""

    # ------------------------------------------------------------------ history

    def reply_message(
        self, parsed: ParsedTurn, result: GenerateResult | None = None
    ) -> Message:
        """The history message this reply is recorded as.

        The message the parse built, when it built one; otherwise the completion
        decoded without special tokens, as ``content`` -- which a template whose
        format is plain text inside the content (Hermes, Qwen3.5) renders back as the
        same text. A dialect whose template renders reasoning and calls from message
        *fields* builds those fields while parsing (see ``MuseDialect``).
        """
        del result
        if parsed.message is not None:
            return deepcopy(parsed.message)
        return {
            "role": "assistant",
            "content": self.codec.decode(parsed.tokens, skip_special_tokens=True),
        }

    def view(self, message: Message) -> ToolTurn:
        """How a history message reads -- for transcripts and anything that shows one.

        Reads structured fields (``content``, ``reasoning_content``, ``tool_calls``).
        A dialect whose history keeps the raw completion in ``content`` overrides this
        to parse it.
        """
        return structured_view(message)

    def example_call(self, name: str, arguments: Mapping[str, str]) -> str:
        """``name(arguments)`` written exactly as this model writes a call.

        For prompts that must show the model its own syntax (a forced final answer, a
        few-shot example) without hard-coding one dialect's markup.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot write a tool call")

    # ------------------------------------------------------------------ appending

    def append_tokens(
        self,
        completion: Sequence[int],
        history: Sequence[Message],
        new: Sequence[Message],
        tools: Sequence[dict[str, Any]] = (),
    ) -> tuple[int, ...]:
        """Tokens that follow ``completion`` so the next prompt extends it exactly.

        ``history`` ends with the assistant message ``completion`` was recorded as;
        ``new`` are the messages that followed (tool results, a nudge, a final-answer
        prompt). The result closes the turn if the completion did not (a length
        cutoff), then renders ``new`` and the generation prompt.

        Found by counting turn-end tokens rather than by diffing two renders, because
        templates rewrite the *last* assistant message depending on what follows it
        (Qwen3.5 drops its reasoning once a user turn arrives). Every earlier message
        renders the same number of turn-end tokens either way, so the assistant's own
        closer is the k-th one in both renders, and everything after it in the new
        render is exactly what the template puts between that turn and the next.

        Both renders cover only :meth:`append_context`, not the whole history, so a
        turn costs what its new messages cost rather than two renders of a context
        that grows every turn.
        """
        if self.turn_end is None:
            raise AppendError(f"{self.name} has no turn-end marker to append after")
        end = self._single(self.turn_end)
        context = self.append_context(history)
        before = self.codec.render(context, tools=tools, add_generation_prompt=False)
        after = self.codec.render(
            [*context, *new], tools=tools, add_generation_prompt=True
        )
        k = before.count(end)
        closers = [i for i, token in enumerate(after) if token == end]
        if k == 0 or len(closers) < k:
            raise AppendError("the template does not close the assistant turn")
        closing = () if completion and completion[-1] == end else (end,)
        return (*closing, *after[closers[k - 1] + 1 :])

    def append_context(self, history: Sequence[Message]) -> list[Message]:
        """The messages :meth:`append_tokens` renders the new messages after.

        By default a stub user turn and the last assistant message with its text
        blanked: chat templates render a message from its neighbours' *structure* (a
        tool reply checks the role before it; a template that labels results by call id
        finds the ids on that assistant message's ``tool_calls``) and the generation
        prompt from nothing at all. Blanking the text keeps a long reasoning turn from
        being re-tokenized twice per turn. A template whose rendering of new messages
        depends on earlier history or on that text -- numbering images across the whole
        conversation, say -- overrides this to return ``history``.
        """
        last = {
            key: value
            for key, value in history[-1].items()
            if key not in ("content", "reasoning_content")
        }
        return [{"role": "user", "content": ""}, {**last, "content": ""}]

    # ------------------------------------------------------------------ helpers

    def pieces(self, tokens: Sequence[int]) -> list[Piece]:
        """Split ``tokens`` on this dialect's markers, in order, covering them all.

        Only positions holding some marker's first id are examined, found in one
        comprehension, so a long completion costs a set lookup per token rather than a
        Python-level match attempt per token.
        """
        first = self._first
        out: list[Piece] = []
        text_start = 0
        for i in [i for i, token in enumerate(tokens) if token in first]:
            if i < text_start:  # inside a marker already consumed
                continue
            role = self._marker_at(tokens, i)
            if role is None:
                continue
            if text_start < i:
                out.append(Piece(text_start, i))
            text_start = i + len(self._ids[role])
            out.append(Piece(i, text_start, role))
        if text_start < len(tokens):
            out.append(Piece(text_start, len(tokens)))
        return out

    def text(
        self, tokens: Sequence[int], start: int = 0, end: int | None = None
    ) -> str:
        """Decode ``tokens[start:end]`` with special tokens kept."""
        return self.codec.decode(tokens[start:end], skip_special_tokens=False)

    def literal_markers(self, text: str, roles: Iterable[str]) -> bool:
        """Whether ``text`` spells out any of ``roles``' markers as plain text."""
        return any(self.markers[role] in text for role in roles)

    def ends_with(self, prefix: Sequence[int], role: str) -> bool:
        """Whether ``prefix`` ends with ``role``'s marker, ignoring trailing space."""
        if not prefix or role not in self.markers:
            return False
        tail = self.codec.decode(prefix[-8:], skip_special_tokens=False)
        return tail.rstrip().endswith(self.markers[role])

    def _marker_at(self, tokens: Sequence[int], i: int) -> str | None:
        for role in self._by_first.get(tokens[i], ()):
            ids = self._ids[role]
            if len(ids) == 1 or tuple(tokens[i : i + len(ids)]) == ids:
                return role
        return None

    def _single(self, role: str) -> int:
        ids = self._ids[role]
        if len(ids) != 1:
            raise AppendError(f"{self.markers[role]!r} is not a single token")
        return ids[0]


class TurnBuilder:
    """One parse in progress; :meth:`build` turns it into a :class:`ParsedTurn`.

    A dialect walks its own grammar and reports what it finds -- :meth:`span` labels
    tokens, :meth:`think` and :meth:`say` collect reasoning and visible text,
    :meth:`call` records an action, :meth:`issue` a problem -- and :meth:`build` does
    what every dialect shares: call ids, the truncation and emptiness checks, and
    ordered, merged spans. Text is read through :meth:`decode` and markers through
    :meth:`keep`, which also assemble the completion as a raw-text history stores it
    (:attr:`history_text`) so recording the reply need not decode it again.
    """

    def __init__(
        self,
        dialect: Dialect,
        tokens: Sequence[int],
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.dialect = dialect
        self.tokens = tuple(tokens)
        self.tools = tools
        self._properties: dict[str, Mapping[str, Any]] | None = None
        #: What was thought and said, verbatim, in order (the turn strips the joins).
        self.reasoning: list[str] = []
        self.text: list[str] = []
        self._spans: list[Span] = []
        self._issues: list[Issue] = []
        self._calls: list[ToolCall] = []
        self._history: list[str] = []
        self._exact = dialect.codec.piecewise_decode
        self._special = dialect.codec.special_ids

    def decode(self, start: int, end: int) -> str:
        """``tokens[start:end]`` decoded, special tokens kept."""
        text = self.dialect.text(self.tokens, start, end)
        self._history.append(text)
        if self._exact and not self._special.isdisjoint(self.tokens[start:end]):
            self._exact = False  # dropping a special mid-text would change it
        return text

    def keep(self, piece: Piece) -> None:
        """Account for a marker piece in the history text."""
        assert piece.marker is not None
        self._history.append(self.dialect._kept[piece.marker])

    def span(self, kind: SpanKind, start: int, end: int, channel: str = "") -> None:
        self._spans.append(Span(kind, start, end, channel))

    def think(self, text: str) -> None:
        self.reasoning.append(text)

    def say(self, text: str) -> None:
        self.text.append(text)

    def issue(self, issue: Issue) -> None:
        self._issues.append(issue)

    def call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        *,
        raw: str = "",
        call_id: str = "",
    ) -> None:
        """A call to ``name``; ``arguments`` ``None`` if ``raw`` would not decode.

        Arguments are recorded as written by a JSON format and read by the tool's
        schema for a :attr:`~Dialect.text_arguments` one. An undecodable call stays a
        call carrying ``raw``, so dispatch reports the problem back instead of the turn
        reading as an answer. ``call_id`` is for calls that arrive with one (an
        API's); others get theirs in :meth:`build`.
        """
        if arguments is None:
            self.issue(Issue.UNDECODABLE_CALL)
            self._calls.append(ToolCall(name, {}, call_id, raw.strip()))
            return
        if self.dialect.text_arguments:
            if self._properties is None:
                self._properties = schema_properties(self.tools)
            arguments = typed_arguments(arguments, self._properties.get(name, {}))
        self._calls.append(ToolCall(name, dict(arguments), call_id))

    @property
    def history_text(self) -> str | None:
        """The completion without special tokens, if assembling it piecewise is exact.

        Exact when the codec decodes piecewise (see ``ChatCodec.piecewise_decode``),
        every token went through :meth:`decode` or :meth:`keep`, and no special token
        sat inside decoded text; ``None`` otherwise.
        """
        return "".join(self._history) if self._exact else None

    def build(self, stop_reason: str, *, message: Message | None = None) -> ParsedTurn:
        ids = iter(_call_ids(self.tokens, sum(not c.call_id for c in self._calls)))
        calls = tuple(
            call if call.call_id else replace(call, call_id=next(ids))
            for call in self._calls
        )
        text = "".join(self.text).strip()
        issues = self._issues
        if stop_reason == "length":
            issues.append(Issue.TRUNCATED)
        if not text and not calls:
            issues.append(Issue.EMPTY)
        return ParsedTurn(
            turn=ToolTurn(
                text=text,
                tool_calls=calls,
                reasoning="".join(self.reasoning).strip(),
                issues=tuple(dict.fromkeys(issues)),
            ),
            tokens=self.tokens,
            spans=_merged(sorted(self._spans, key=lambda span: span.start)),
            stop_reason=stop_reason,
            message=message,
        )


def _call_ids(tokens: Sequence[int], count: int) -> tuple[str, ...]:
    """``count`` call ids unique to this completion, deterministic in its tokens.

    Deterministic so a replayed completion reproduces its history exactly; hashed on
    the tokens so ids never repeat across turns of one rollout (a template that looks
    a result's tool name up by id scans *every* earlier call, last match winning).
    """
    if count == 0:
        return ()
    data = array("q", tokens).tobytes()
    digest = hashlib.blake2b(data, digest_size=6).hexdigest()
    return tuple(f"call_{digest}_{i}" for i in range(count))


def _merged(spans: Iterable[Span]) -> tuple[Span, ...]:
    """Adjacent spans of the same kind and channel merged; empty ones dropped."""
    out: list[Span] = []
    for span in spans:
        if span.start >= span.end:
            continue
        last = out[-1] if out else None
        if (
            last is not None
            and last.end == span.start
            and (last.kind, last.channel) == (span.kind, span.channel)
        ):
            out[-1] = Span(last.kind, last.start, span.end, last.channel)
        else:
            out.append(span)
    return tuple(out)


def structured_view(message: Message) -> ToolTurn:
    """A message read from its structured fields alone, with no dialect knowledge."""
    return ToolTurn(
        text=_content_text(message.get("content")),
        tool_calls=_message_calls(message),
        reasoning=str(message.get("reasoning_content") or ""),
    )


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") for part in content if part.get("type") == "text"
    )


def _message_calls(message: Message) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    for call in message.get("tool_calls") or ():
        function = call["function"]
        name, call_id = function["name"], call.get("id", "")
        written = function.get("arguments", {})
        arguments = json_object(written) if isinstance(written, str) else written
        if isinstance(arguments, Mapping):
            calls.append(ToolCall(name, dict(arguments), call_id))
        else:
            calls.append(ToolCall(name, {}, call_id, str(written)))
    return tuple(calls)


__all__ = [
    "AppendError",
    "Dialect",
    "Issue",
    "ParsedTurn",
    "Piece",
    "Span",
    "SpanKind",
    "ToolCall",
    "ToolTurn",
    "TurnBuilder",
    "structured_view",
]
