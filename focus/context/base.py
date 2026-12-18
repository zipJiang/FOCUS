"""What the policy sees: context managers render prompts and compact long contexts.

A :class:`ContextManager` decides two things the agent asks before every generation:
how to render the branch's context as a prompt (:meth:`ContextManager.prepare`), and
whether to compact it first (:meth:`ContextManager.should_compact`, then
:meth:`ContextManager.compact`). The agent records every compaction -- its generated
turns, the context version, a branch-point effect -- so a manager only produces the
new context.

:class:`AppendOnly` keeps the whole transcript (re-rendered each turn, or -- with
``exact_append=True`` -- extended by exact tokens so a rollout packs into one training
sequence); :class:`Segments` continues one assistant response in exact token segments;
:class:`~focus.context.compaction.Summarize` folds the transcript into notes when a
:class:`~focus.context.triggers.Trigger` fires. :class:`ContextTools` lets the model
edit its own context through tools.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from focus.branching import BranchPoints, EveryDecision, SparseCheckpoints
from focus.codec import Message
from focus.context.triggers import Trigger
from focus.execution import Usage
from focus.generation import GenerateResult, PolicyFormat, PreparedPrompt
from focus.generation.actions import ActionKind
from focus.generation.dialects import AppendError, ParsedTurn, ToolTurn
from focus.harness.env import StepResult
from focus.harness.rollout import AnyRollout
from focus.harness.tools.dispatch import tool_reply, unreadable
from focus.harness.turn import Effect, Turn
from focus.harness.workspace import Workspace

if TYPE_CHECKING:
    from focus.generation.policy import Policy
    from focus.harness.agent import Agent


class ContextError(ValueError):
    """Invalid context operation; safe to return to the model as corrective feedback."""


class IncompleteCompactionError(ValueError):
    """Rejected model output, including the exact generations that produced it.

    Callers may treat this as a terminal task failure. Transport and implementation
    errors remain ordinary exceptions and must not become training outcomes.
    """

    def __init__(
        self, *, turns: tuple[Turn[Any], ...], reasons: tuple[str, ...]
    ) -> None:
        super().__init__(
            "Incomplete compaction reply; refusing to replace task context"
            + (f" ({', '.join(reasons)})" if reasons else "")
        )
        self.turns = turns
        self.reasons = reasons


@dataclass(frozen=True)
class Compaction[S]:
    """Everything a compaction is handed -- the conversation to fold, and the agent.

    A context manager reads ``messages`` (the grown conversation), persists what
    matters into ``workspace``, and returns the messages to continue from -- ``seed``
    (the system and first user message) for a plain reset, or ``seed`` with what it
    kept folded in.

    A model-driven fold is a rollout under the *same* policy in a different
    environment, so it calls :meth:`~focus.harness.agent.Agent.derive` on ``agent``
    and inherits the rollout's model, codec, and tool dialect. A manager that
    generates nothing ignores it.
    """

    messages: tuple[Message, ...]
    seed: tuple[Message, ...]
    state: S
    workspace: Workspace
    #: The agent whose rollout is being folded. Loose in the action parameter because
    #: a fold's environment speaks the parser's actions, which need not be the task's.
    agent: Agent[S, Any]

    checkpoint: Any = None


@dataclass(frozen=True)
class CompactionResult[S]:
    """What one compaction produced: the messages to continue from, and the new state.

    Compaction is a state transition like ``env.step`` -- it reads ``state`` (via
    :class:`Compaction`) and returns a new one, so a context manager can reset the
    counters its trigger watched (e.g. a per-compaction search budget), which is what
    :meth:`~focus.context.triggers.Trigger.relieve` is for.

    ``turns`` are the turns a model-driven fold generated getting here --
    transition-free, because a fold rewrites the working context rather than acting on
    the world. The agent appends them to its log tagged ``"fold"``, so a fold's turns
    are trainable data like any others. A manager that generates nothing returns none,
    and the agent records one zero-token ``"fold"`` turn as the marker of the fold.
    """

    messages: tuple[Message, ...]
    state: S
    #: ``Turn[Any]``, not ``Turn[S]``: a model-driven fold's turns are
    #: generated in the *fold's* own environment, so their state
    #: parameter is not the task's -- and it is vacuous besides, since these
    #: turns are retagged transition-free before they get here.
    turns: tuple[Turn[Any], ...] = ()


@dataclass(frozen=True)
class Applied:
    rollout: AnyRollout
    transition: StepResult[Any] | None = None


class ContextManager[S]:
    """Render a branch's context, and compact it when :attr:`trigger` fires.

    A manager is shared by every branch, so branch-owned data belongs in the rollout
    state. The two methods most managers implement are :meth:`should_compact` (by
    default, whether :attr:`trigger` fires on the rendered prompt) and :meth:`compact`.
    :meth:`prepare`, :meth:`record_reply`, :meth:`apply`, and :meth:`schemas` let a
    manager change rendering, replies, or add context operations of its own.
    """

    #: When to compact; ``None`` never compacts.
    trigger: Trigger[S] | None = None
    #: Generated tokens allowed per request; ``None`` leaves the limit to sampling.
    max_tokens: int | None = None
    #: Whether a rollout out of steps takes a final-answer turn by default.
    final_answer: bool = True
    #: The action kind this manager's decisions need, overriding the environment's:
    #: ``"tokens"`` for exact segments, ``"tool"`` for context operations the model
    #: calls. ``None`` leaves it to :attr:`~focus.harness.env.Env.action`.
    action: ActionKind | None = None
    #: Build each prompt by *appending* to the last one -- its exact prefix, its exact
    #: completion, then the dialect's rendering of what followed -- instead of
    #: re-rendering the conversation. Every turn of a rollout then chains, so the
    #: rollout packs into one training sequence, and the model conditions on exactly
    #: what it generated (a template that strips earlier reasoning no longer does).
    #: Falls back to a re-render after a fold or context edit, when the tool schemas
    #: change (a final-answer turn), or when the template cannot be appended to.
    exact_append: bool = False

    @property
    def manages_context(self) -> bool:
        """Whether this manager may rewrite the context during a rollout.

        A manager that does not never compacts, so the agent skips rendering for it.
        """
        return self.trigger is not None

    def branch_points(self) -> BranchPoints:
        """Where search may continue when the agent is given no branch points."""
        return SparseCheckpoints()

    def check_policy(self, policy: Policy) -> None:
        """Refuse a policy this manager cannot render for; the agent calls it once."""

    def should_compact(self, rs: AnyRollout, prompt: Sequence[int]) -> bool:
        """Whether to compact before generating from ``prompt``."""
        return self.trigger is not None and self.trigger.fires(prompt, rs.state)

    async def compact(self, compaction: Compaction[S]) -> CompactionResult[S]:
        """Return the context and task state to continue from.

        Called by the agent when :meth:`should_compact` is true or when the caller
        forces a fold; the agent records the result. A manager that compacts must
        also relieve its trigger in the returned state.
        """
        raise ValueError(f"{type(self).__name__} does not compact context")

    def prepare(
        self,
        rs: AnyRollout,
        agent: Agent[Any, Any],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> PreparedPrompt:
        """Render this branch's context; ``tools`` overrides the agent's schemas."""
        schemas = agent.tools if tools is None else tuple(tools)
        # Tool schemas render into the system prompt, so a turn offered different
        # ones (a final-answer turn) cannot extend the chain.
        if self.exact_append and (tools is None or schemas == agent.tools):
            appended = self._append(rs, agent, schemas)
            if appended is not None:
                return appended
        return agent.policy.prepare(rs.messages, tools=schemas)

    def _append(
        self,
        rs: AnyRollout,
        agent: Agent[Any, Any],
        schemas: Sequence[dict[str, Any]],
    ) -> PreparedPrompt | None:
        """The last turn's exact prefix and completion, extended by what followed.

        ``None`` when the chain cannot continue: no earlier task turn in this context
        version, or a template the dialect cannot append to.
        """
        last = rs.turns[-1] if rs.turns else None
        if (
            last is None
            or last.tag != "task"
            or last.context_version != rs.context_version
            or last.invocation_id != rs.invocation_id
        ):
            return None
        index = next(
            (
                i
                for i in reversed(range(len(rs.messages)))
                if rs.messages[i].get("role") == "assistant"
            ),
            None,
        )
        if index is None:
            return None
        history, new = rs.messages[: index + 1], rs.messages[index + 1 :]
        try:
            tail = agent.policy.format.dialect.append_tokens(
                last.tokens, history, new, schemas
            )
        except AppendError:
            return None
        return PreparedPrompt(
            (*last.prefix, *last.tokens, *tail),
            agent.policy.format,
            deepcopy(tuple(rs.messages)),
            deepcopy(tuple(schemas)),
        )

    def record_reply(
        self,
        parsed: ParsedTurn,
        result: GenerateResult,
        messages: list[Message],
        agent: Agent[Any, Any],
    ) -> None:
        """Append the parsed reply, as its dialect records it, to the conversation."""
        messages.append(agent.policy.format.reply(parsed, result))

    def schemas(self) -> tuple[dict[str, Any], ...]:
        return ()

    async def initialize(self, rs: AnyRollout, agent: Agent[Any, Any]) -> AnyRollout:
        """Check the root state; a trigger refuses state fields it cannot read."""
        if self.trigger is not None:
            self.trigger.check(rs.state)
        return rs

    async def apply(
        self,
        rs: AnyRollout,
        action: Any,
        agent: Agent[Any, Any],
        *,
        ending: bool,
    ) -> Applied:
        if not ending and isinstance(action, ToolTurn):
            agent.services.usage.setdefault(rs.episode_id, Usage()).tool_calls += len(
                action.tool_calls
            )
        transition = (
            await agent.env.finish(rs.state, action)
            if ending
            else await agent.env.step(rs.state, action, workspace=rs.workspace)
        )
        messages = () if ending or transition.done else transition.messages
        return Applied(
            replace(
                rs,
                state=transition.next_state,
                messages=(*rs.messages, *messages),
                history=(*rs.history, *messages),
                context_refs=(
                    *rs.context_refs,
                    *range(len(rs.history), len(rs.history) + len(messages)),
                ),
            ),
            transition,
        )


class AppendOnly(ContextManager[Any]):
    """Retain context as chat turns or exact segments of one assistant response.

    ``exact_append=True`` extends each prompt by exact tokens instead of re-rendering
    (see :attr:`ContextManager.exact_append`). ``continuation=True`` instead continues
    *one* assistant response across requests, preserving its token IDs; it requires
    uninterrupted assistant output. Both require an exact token-input policy.
    """

    def __init__(
        self, *, continuation: bool = False, exact_append: bool = False
    ) -> None:
        if continuation and exact_append:
            raise ValueError("continuation already appends exact tokens")
        self.continuation = continuation
        self.exact_append = exact_append
        # Each decision continues one reply, so it is read as an exact token chunk.
        self.action: ActionKind | None = "tokens" if continuation else None

    def check_policy(self, policy: Policy) -> None:
        if (self.continuation or self.exact_append) and (
            not policy.provides_exact_tokens or policy.provides_native_tool_calls
        ):
            raise ValueError(
                "Exact token appending requires an exact token-input policy"
            )

    async def initialize(self, rs: AnyRollout, agent: Agent[Any, Any]) -> AnyRollout:
        self.check_policy(agent.policy)
        return rs

    def _boundary(self, messages: Sequence[Message], agent: Agent[Any, Any]) -> int:
        boundary = next(
            (
                i
                for i, message in enumerate(messages)
                if "focus_continuation_tokens" in message
            ),
            len(messages),
        )
        for message in messages[boundary:]:
            if (
                message.get("role") != "assistant"
                or "focus_continuation_tokens" not in message
            ):
                raise ValueError(
                    "Token continuation requires uninterrupted assistant output"
                )
            tokens = message["focus_continuation_tokens"]
            if not isinstance(tokens, (tuple, list)) or any(
                type(token) is not int for token in tokens
            ):
                raise ValueError("Continuation metadata must contain integer token IDs")
            if message.get("content") != _recorded_content(
                agent.policy.format, tuple(tokens)
            ):
                raise ValueError(
                    "Continuation text was edited; its token IDs are unchanged"
                )
        return boundary

    def prepare(
        self,
        rs: AnyRollout,
        agent: Agent[Any, Any],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> PreparedPrompt:
        """Render chat context, or append exact segments to the initial prompt."""
        if not self.continuation:
            return super().prepare(rs, agent, tools=tools)
        self.check_policy(agent.policy)
        boundary = self._boundary(rs.messages, agent)
        initial = agent.policy.prepare(
            rs.messages[:boundary], tools=agent.tools if tools is None else tools
        )
        tokens = initial.tokens + tuple(
            token
            for message in rs.messages[boundary:]
            for token in message["focus_continuation_tokens"]
        )
        return replace(
            initial,
            tokens=tokens,
            _messages=deepcopy(rs.messages),
            exact_continuation=True,
        )

    def record_reply(
        self,
        parsed: ParsedTurn,
        result: GenerateResult,
        messages: list[Message],
        agent: Agent[Any, Any],
    ) -> None:
        """Keep exact token IDs with each assistant segment in continuation mode."""
        if self.continuation and (
            not result.exact_generation
            or result.native_tool_calls
            or result.native_output
        ):
            raise ValueError("Token continuation requires an exact text completion")
        super().record_reply(parsed, result, messages, agent)
        if self.continuation:
            messages[-1]["focus_continuation_tokens"] = tuple(result.tokens)


@lru_cache(maxsize=4096)
def _recorded_content(format: PolicyFormat, tokens: tuple[int, ...]) -> Any:
    """The ``content`` a segment of ``tokens`` was recorded with, memoized.

    Every prompt re-checks every earlier segment of the response, so without this a
    long continuation would re-parse its whole past on every turn.
    """
    return format.reply(format.dialect.parse_tokens(tokens)).get("content")


class Segments(AppendOnly):
    """Continue one assistant response in exact segments of at most ``tokens`` tokens.

    Each decision generates one segment, appended to the prompt by its original token
    IDs. The agent defaults to branch points after every segment and to ending without
    a final-answer prompt when its step budget runs out. The policy must accept token
    input and parse segments as :class:`~focus.generation.TokenChunk` actions.
    """

    final_answer = False

    def __init__(self, tokens: int) -> None:
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Segments.tokens must be a positive integer")
        super().__init__(continuation=True)
        self.tokens = tokens
        self.max_tokens = tokens

    def branch_points(self) -> BranchPoints:
        return EveryDecision()


class ContextTools(ContextManager[Any]):
    """Context operations the model calls as tools; mixed batches are refused.

    Implement :meth:`schemas` and :meth:`operation`. Each successful operation
    records a ``"context"`` effect, which branch-point policies may select.
    """

    action = "tool"

    @property
    def manages_context(self) -> bool:
        return True

    async def operation(
        self,
        rs: AnyRollout,
        name: str,
        arguments: dict[str, Any],
        agent: Agent[Any, Any],
    ) -> tuple[AnyRollout, str, str]:
        raise NotImplementedError

    async def apply(
        self,
        rs: AnyRollout,
        action: Any,
        agent: Agent[Any, Any],
        *,
        ending: bool,
    ) -> Applied:
        contracts = {
            s["function"]["name"]: s["function"]["parameters"] for s in self.schemas()
        }
        if (
            ending
            or not isinstance(action, ToolTurn)
            or not any(c.name in contracts for c in action.tool_calls)
        ):
            return await super().apply(rs, action, agent, ending=ending)
        # Native adapters require the active call and all of its replies to remain
        # contiguous. Edit only settled context, then restore this exchange intact.
        # History still records every original message at its stable index.
        exchange: tuple[Message, ...] = ()
        exchange_refs: tuple[int | None, ...] = ()
        if agent.policy.provides_native_tool_calls and rs.messages[-1].get(
            "tool_calls"
        ):
            exchange = rs.messages[-1:]
            exchange_refs = rs.context_refs[-1:]
            rs = replace(
                rs, messages=rs.messages[:-1], context_refs=rs.context_refs[:-1]
            )
        origin = len(rs.turns) - 1
        mixed = any(c.name not in contracts for c in action.tool_calls)
        for index, call in enumerate(action.tool_calls):
            kind = ""
            before = rs.context_version
            try:
                if rs.truncated:
                    raise ContextError(
                        "rollout is truncated; no further operations can run"
                    )
                if mixed:
                    raise ContextError(
                        "issue context operations separately from task tools"
                    )
                if call.raw is not None:
                    raise ContextError(unreadable(call))
                arguments = dict(call.arguments)
                contract = contracts[call.name]
                missing = set(contract.get("required", ())) - arguments.keys()
                if missing:
                    raise ContextError(f"missing arguments: {sorted(missing)}")
                candidate, text, effect_kind = await self.operation(
                    rs, call.name, arguments, agent
                )
                # Complete pending responses provisionally for validation only.
                # Commit neither context nor execution state if the edit is invalid.
                context = candidate.messages
                if exchange:
                    context = (
                        *context,
                        *exchange,
                        *(tool_reply(c, "") for c in action.tool_calls[index:]),
                    )
                try:
                    agent.policy.validate_context(context)
                except ValueError as exc:
                    raise ContextError(str(exc)) from exc
                rs, kind = candidate, effect_kind
            except ContextError as exc:
                text = f"Invalid {call.name}: {exc}. Previous valid context preserved."
            message: Message = {**tool_reply(call, text), "name": call.name}
            if exchange:
                exchange = (*exchange, message)
                exchange_refs = (*exchange_refs, len(rs.history))
                rs = replace(rs, history=(*rs.history, message))
            else:
                rs = replace(
                    rs,
                    messages=(*rs.messages, message),
                    history=(*rs.history, message),
                    context_refs=(*rs.context_refs, len(rs.history)),
                )
            if kind:
                rs = replace(
                    rs,
                    effects=(
                        *rs.effects,
                        Effect(
                            kind,
                            origin,
                            before,
                            rs.context_version,
                            call.name,
                            rs.invocation_id,
                            turn_end=len(rs.turns),
                        ),
                    ),
                )
        return Applied(
            replace(
                rs,
                messages=(*rs.messages, *exchange),
                context_refs=(*rs.context_refs, *exchange_refs),
            )
        )


__all__ = [
    "AppendOnly",
    "Compaction",
    "CompactionResult",
    "ContextError",
    "ContextManager",
    "ContextTools",
    "IncompleteCompactionError",
    "Segments",
]
