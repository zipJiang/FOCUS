"""Model-free tool dispatch, ending on the environment's own terminal tool."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from typing import Any, TypeVar, final

from focus.generation.dialects import ToolCall, ToolTurn
from focus.harness.env import Env, StepResult
from focus.harness.tools.base import Tool, ToolError, tool_schema
from focus.harness.tools.budget import RoundBudget
from focus.harness.tools.dispatch import dispatch, tool_reply, unreadable
from focus.harness.tools.submission import Submission, SubmitFields, is_terminal
from focus.harness.workspace import Workspace

S = TypeVar("S")


class ToolEnv(Env[S, ToolTurn], ABC):
    """Dispatch tools, or end the episode on a call to one of its terminal tools.

    Which tool ends the episode is the environment's choice: register a terminal tool
    (a :class:`~focus.harness.tools.submission.SubmitTool`, or any tool with
    ``terminal = True``) among ``tools``. The first terminal call in a turn takes
    precedence and its siblings are not run. A turn with no call gets feedback until
    the agent's budget expires. An env with *no* terminal tool instead ends on the
    first reply without a call, keeping its visible text (fold environments do this).

    A task state that inherits :class:`~focus.harness.tools.submission.SubmitFields`
    records :attr:`Submission.answer`; one that inherits
    :class:`~focus.harness.tools.budget.RoundBudget` is charged one call per dispatched
    tool call. ``issue_penalty`` subtracts that much ``reward_step`` per format issue
    the dialect reported on a turn (``ToolTurn.issues``); zero leaves rewards alone.
    """

    action = "tool"

    def __init__(self, tools: Sequence[Tool], *, issue_penalty: float = 0.0) -> None:
        names = [tool.name for tool in tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate tool names: {duplicates}")
        self._tools = tuple(tools)
        self._by_name = {t.name: t for t in tools if not is_terminal(t)}
        self._terminal = {t.name: t for t in tools if is_terminal(t)}
        self._issue_penalty = issue_penalty

    def validate_workspace(self, workspace: Workspace) -> None:
        """Run each tool's workspace check, when it provides one."""
        for tool in self._tools:
            validate = getattr(tool, "validate_workspace", None)
            if callable(validate):
                validate(workspace)

    @final
    async def reset(self) -> S:
        """The initial task state; implement :meth:`initial_state`."""
        return await self.initial_state()

    @abstractmethod
    async def initial_state(self) -> S:
        """Build fresh task state."""
        ...

    @property
    def tools(self) -> tuple[Tool, ...]:
        """Registered tools, terminal ones included."""
        return self._tools

    @property
    def terminal_tools(self) -> tuple[Tool, ...]:
        """The tools whose call ends the episode."""
        return tuple(self._terminal.values())

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """Tool schemas for the policy's template or native API."""
        return [tool_schema(t) for t in self._tools]

    def terminal_call(self, turn: ToolTurn) -> ToolCall | None:
        """The first call in ``turn`` to a terminal tool, which takes precedence."""
        return next((c for c in turn.tool_calls if c.name in self._terminal), None)

    async def step(
        self, state: S, turn: ToolTurn, *, workspace: Workspace | None = None
    ) -> StepResult[S]:
        return self._shaped(await self._step(state, turn, workspace), turn)

    async def _step(
        self, state: S, turn: ToolTurn, workspace: Workspace | None
    ) -> StepResult[S]:
        call = self.terminal_call(turn)
        if call is not None:
            return self._terminal_step(state, turn, call)
        if not turn.tool_calls:
            if not self._terminal:
                return self._ended(state, turn, Submission(text=turn.text))
            names = " or ".join(self._terminal)
            # Logical feedback, not a new query: reasoning-preserving templates
            # render this as a tool response; native policies adapt it for their API.
            return StepResult(
                state,
                messages=(
                    {
                        "role": "tool",
                        "content": "No answer was recorded. "
                        "Call a tool to continue working, "
                        f"or call {names} with your final answer.",
                    },
                ),
            )
        results = await asyncio.gather(
            *(
                dispatch(self._by_name, call, workspace=workspace)
                for call in turn.tool_calls
            )
        )
        messages = tuple(
            tool_reply(call, result)
            for call, result in zip(turn.tool_calls, results, strict=True)
        )
        return StepResult(self.on_tool_calls(state, turn), messages=messages)

    def _terminal_step(self, state: S, turn: ToolTurn, call: ToolCall) -> StepResult[S]:
        """End on a valid terminal call; report an invalid one so the model retries.

        Siblings of the terminal call are never run, but each gets a reply, so every
        call the turn made is answered.
        """
        try:
            submission = self._submission(call)
        except ToolError as exc:
            return StepResult(
                state,
                messages=tuple(
                    tool_reply(
                        sibling,
                        f"error: {exc}"
                        if sibling is call
                        else f"Not executed: {call.name} took precedence in this "
                        + "turn.",
                    )
                    for sibling in turn.tool_calls
                ),
            )
        return self._ended(state, turn, submission)

    def _submission(self, call: ToolCall) -> Submission:
        """A terminal call, verified by its tool; :class:`ToolError` if invalid."""
        if call.raw is not None:
            raise ToolError(unreadable(call))
        tool = self._terminal[call.name]
        verify = getattr(tool, "verify_args", None)
        payload = verify(call.arguments) if callable(verify) else call.arguments
        return Submission(dict(payload), call, tool)

    def _ended(self, state: S, turn: ToolTurn, submission: Submission) -> StepResult[S]:
        return StepResult(
            self.on_submit(state, turn, submission),
            reward_outcome=self.reward(state, turn, submission),
            done=True,
        )

    def _shaped(self, result: StepResult[S], turn: ToolTurn) -> StepResult[S]:
        if not self._issue_penalty or not turn.issues:
            return result
        penalty = self._issue_penalty * len(turn.issues)
        return replace(result, reward_step=result.reward_step - penalty)

    async def finish(self, state: S, turn: ToolTurn) -> StepResult[S]:
        """Read the final submission without executing tools or retrying errors."""
        return self._shaped(self._finish(state, turn), turn)

    def _finish(self, state: S, turn: ToolTurn) -> StepResult[S]:
        if not self._terminal:
            return self._ended(state, turn, Submission(text=turn.text))
        call = self.terminal_call(turn)
        if call is not None:
            with suppress(ToolError):  # no turn is left to retry an invalid one
                return self._ended(state, turn, self._submission(call))
        # An unsubmitted final turn is unanswered, regardless of visible prose.
        if isinstance(state, SubmitFields):
            state = replace(state, answer=None)
        return StepResult(state, done=True)

    def reward(self, state: S, turn: ToolTurn, submission: Submission) -> float:
        """Score how the episode ended: a terminal call, or text if none exists."""
        return 0.0

    def on_submit(self, state: S, turn: ToolTurn, submission: Submission) -> S:
        """Record how the episode ended; by default the answer, in ``SubmitFields``."""
        if not isinstance(state, SubmitFields):
            return state
        return replace(state, answer=submission.answer)

    def on_tool_calls(self, state: S, turn: ToolTurn) -> S:
        """Charge optional per-round budget once per dispatched tool call."""
        if not isinstance(state, RoundBudget):
            return state
        return replace(
            state, calls_remaining=state.calls_remaining - len(turn.tool_calls)
        )


__all__ = ["ToolEnv"]
