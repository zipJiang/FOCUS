"""ToolEnv: dispatch, endings on the env's own terminal tools, and feedback.

Each branch of `step`/`finish` in isolation; `tools/test_submission.py` drives the same
convention end-to-end through the Agent.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

import pytest

from focus.generation.dialects import Issue, ToolCall, ToolTurn
from focus.harness import (
    InMemoryWorkspace,
    RoundBudget,
    StorageTool,
    Submission,
    SubmitFields,
    SubmitTool,
    ToolEnv,
)
from tests.helpers import SubmitEnv, SubmitState, parse_turn, tool_call

TOOL_CALL = tool_call("storage", operate="put", key="k", value="v")


def _submit(answer: str) -> str:
    return tool_call("submit", answer=answer)


def _turn(*calls: str) -> ToolTurn:
    """One Hermes assistant turn making ``calls``."""
    return parse_turn("go</think>" + "\n".join(calls))


@pytest.mark.asyncio
async def test_env_dispatches_tool_calls_into_tool_messages() -> None:
    env = SubmitEnv([StorageTool()])
    turn = parse_turn(f"go\n</think>\n\n{TOOL_CALL}")
    step = await env.step(SubmitState(), turn)
    assert not step.done
    # every in-band call carries an id, so its reply names the call it answers
    assert step.messages == (
        {
            "role": "tool",
            "content": "Successfully saved k.",
            "tool_call_id": turn.tool_calls[0].call_id,
        },
    )
    assert step.next_state.calls == 1


@pytest.mark.asyncio
async def test_env_ends_the_episode_on_a_submit_call() -> None:
    env = SubmitEnv([StorageTool()])
    turn = parse_turn(f"done\n</think>\n\n{_submit('42')}")
    step = await env.step(SubmitState(), turn)
    assert step.done
    assert step.reward == 1.0
    assert step.next_state.answer == "42"  # read out of the call, not the visible text


@pytest.mark.asyncio
async def test_env_does_not_dispatch_a_terminal_call() -> None:
    # a terminal tool ends the episode instead of running -- a workspace left untouched
    # here is what proves the ending happens before dispatch
    ws = InMemoryWorkspace()
    env = SubmitEnv([StorageTool()])
    step = await env.step(
        SubmitState(), parse_turn(f"d</think>{_submit('x')}"), workspace=ws
    )
    assert step.messages == ()  # a terminal transition contributes no observation
    assert ws.paths() == ()


@pytest.mark.asyncio
async def test_a_terminal_call_wins_and_its_siblings_are_not_run() -> None:
    ws = InMemoryWorkspace()
    env = SubmitEnv([StorageTool()])
    turn = _turn(TOOL_CALL, _submit("42"))
    step = await env.step(SubmitState(), turn, workspace=ws)
    assert step.done
    assert step.next_state.answer == "42"
    assert ws.paths() == ()  # the storage sibling never ran


@pytest.mark.asyncio
async def test_env_nudges_a_turn_that_called_nothing() -> None:
    # with a terminal tool registered, silence is not an answer but a turn that did
    # nothing
    env = SubmitEnv([StorageTool()])
    step = await env.step(SubmitState(), parse_turn("done\n</think>\n\nfinal answer"))
    assert not step.done
    assert step.messages[0]["role"] == "tool"
    assert "submit" in step.messages[0]["content"]
    assert step.next_state == SubmitState()


@pytest.mark.asyncio
async def test_a_malformed_submit_is_handed_back_rather_than_ending_the_episode() -> (
    None
):
    env = SubmitEnv([StorageTool()])
    step = await env.step(SubmitState(), parse_turn(f"d</think>{tool_call('submit')}"))
    assert not step.done  # ending on arguments nobody could read helps no one
    assert "answer" in step.messages[0]["content"]


@pytest.mark.asyncio
async def test_every_sibling_of_a_malformed_terminal_call_gets_a_reply() -> None:
    env = SubmitEnv([StorageTool()])
    turn = _turn(TOOL_CALL, tool_call("submit"))
    step = await env.step(SubmitState(), turn)
    assert not step.done
    ids = [m["tool_call_id"] for m in step.messages]
    assert ids == [call.call_id for call in turn.tool_calls]
    storage, submit = step.messages
    assert storage["content"].startswith("Not executed: submit took precedence")
    assert submit["content"].startswith("error:")


class _TextEnv(ToolEnv[SubmitState]):
    """No terminal tool registered: the first reply without a call ends it."""

    async def initial_state(self) -> SubmitState:
        return SubmitState()


@pytest.mark.asyncio
async def test_an_env_with_no_terminal_tool_ends_on_a_text_reply() -> None:
    env = _TextEnv([StorageTool()])
    step = await env.step(SubmitState(), parse_turn("done\n</think>\n\nfinal answer"))
    assert step.done
    assert step.next_state.answer == "final answer"
    assert [s["function"]["name"] for s in env.schemas] == ["storage"]
    assert env.terminal_tools == ()


@pytest.mark.asyncio
async def test_an_env_with_no_terminal_tool_still_dispatches_calls() -> None:
    env = _TextEnv([StorageTool()])
    step = await env.step(
        SubmitState(), _turn(TOOL_CALL), workspace=InMemoryWorkspace()
    )
    assert not step.done
    assert step.messages[0]["content"] == "Successfully saved k."


def test_env_exposes_tool_schemas_including_its_terminal_tool() -> None:
    env = SubmitEnv([StorageTool()])
    assert [s["function"]["name"] for s in env.schemas] == ["storage", "submit"]
    assert [tool.name for tool in env.terminal_tools] == ["submit"]


def test_tool_names_must_be_unique() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _TextEnv([SubmitTool(), SubmitTool()])


# -- several terminal tools: the env chooses its endings ------------------------------


class _Endings(ToolEnv[SubmitState]):
    """``submit`` answers; ``give_up`` ends with no answer. Scored by which one."""

    def __init__(self) -> None:
        super().__init__(
            [
                StorageTool(),
                SubmitTool(),
                SubmitTool(
                    name="give_up",
                    description="Stop without an answer.",
                    parameters={"type": "object", "properties": {}},
                    field="reason",
                ),
            ]
        )

    async def initial_state(self) -> SubmitState:
        return SubmitState()

    def reward(
        self, state: SubmitState, turn: ToolTurn, submission: Submission
    ) -> float:
        assert submission.tool is not None
        assert submission.call is not None
        return 1.0 if submission.tool.name == "submit" else -1.0


@pytest.mark.asyncio
async def test_each_registered_terminal_tool_ends_the_episode_its_own_way() -> None:
    env = _Endings()
    answered = await env.step(SubmitState(), _turn(_submit("42")))
    quit_ = await env.step(SubmitState(), _turn(tool_call("give_up")))
    assert answered.done
    assert quit_.done
    assert (answered.reward, quit_.reward) == (1.0, -1.0)
    assert answered.next_state.answer == "42"
    assert quit_.next_state.answer is None  # give_up's `reason` field was not given


@pytest.mark.asyncio
async def test_the_nudge_names_every_terminal_tool() -> None:
    step = await _Endings().step(SubmitState(), parse_turn("d</think>thinking aloud"))
    assert not step.done
    assert "submit or give_up" in step.messages[0]["content"]


@pytest.mark.asyncio
async def test_the_first_terminal_call_in_a_turn_takes_precedence() -> None:
    env = _Endings()
    turn = _turn(tool_call("give_up"), _submit("42"))
    assert env.terminal_call(turn) == turn.tool_calls[0]
    assert (await env.step(SubmitState(), turn)).reward == -1.0


def test_a_submission_reads_its_answer_from_the_tools_field() -> None:
    call = ToolCall("submit", {"answer": "42"}, "c0")
    assert Submission({"answer": "42"}, call, SubmitTool()).answer == "42"
    assert Submission({"x": 1}, call, SubmitTool(field="x")).answer == "1"
    assert Submission({}, call, SubmitTool()).answer is None
    assert Submission(text="prose").answer == "prose"


# -- format issues as shaping ---------------------------------------------------------


@pytest.mark.asyncio
async def test_issue_penalty_shapes_reward_step_per_reported_issue() -> None:
    env = SubmitEnv([StorageTool()], issue_penalty=0.5)
    clean = await env.step(SubmitState(), _turn(_submit("42")))
    # an undecodable call is one issue; a turn that made no readable call is nudged
    sloppy = parse_turn("d</think><tool_call>not json</tool_call>")
    assert sloppy.issues == (Issue.UNDECODABLE_CALL,)
    shaped = await env.step(SubmitState(), sloppy)
    assert clean.reward_step == 0.0
    assert shaped.reward_step == -0.5
    assert not shaped.done


@pytest.mark.asyncio
async def test_issue_penalty_applies_to_a_forced_ending_too() -> None:
    env = SubmitEnv([StorageTool()], issue_penalty=0.25)
    turn = replace(_turn(_submit("42")), issues=(Issue.TRUNCATED, Issue.LITERAL_MARKER))
    step = await env.finish(SubmitState(), turn)
    assert step.done
    assert step.reward_step == -0.5


@pytest.mark.asyncio
async def test_no_issue_penalty_by_default() -> None:
    env = SubmitEnv([StorageTool()])
    turn = replace(_turn(_submit("42")), issues=(Issue.TRUNCATED,))
    assert (await env.step(SubmitState(), turn)).reward_step == 0.0


# -- finalization -----------------------------------------------------------


@pytest.mark.asyncio
async def test_finish_reads_the_answer_out_of_an_undispatched_submit_call() -> None:
    # the bug that motivated all of this: out of steps, the model still ends on a call,
    # `finish` runs no tools, and the visible text is empty -- so the answer must be
    # read from the call or the whole rollout scores blank
    env = SubmitEnv([StorageTool()])
    step = await env.finish(SubmitState(), parse_turn(f"d</think>{_submit('42')}"))
    assert step.done
    assert step.next_state.answer == "42"


@pytest.mark.asyncio
async def test_finish_with_nothing_submitted_records_no_answer() -> None:
    env = SubmitEnv([StorageTool()])
    step = await env.finish(SubmitState(), parse_turn("d</think>my best guess"))
    assert step.done
    assert step.next_state.answer is None
    assert step.reward == 0


@pytest.mark.asyncio
async def test_finish_without_a_terminal_tool_takes_the_visible_text() -> None:
    step = await _TextEnv([]).finish(SubmitState(), parse_turn("d</think>my guess"))
    assert step.done
    assert step.next_state.answer == "my guess"


# -- the state contract: only what the configuration actually writes ------------------


@dataclass(frozen=True)
class _Budgeted(SubmitFields, RoundBudget):
    """The two harness mixins composed, which is how a task opts into both."""


class _BudgetEnv(ToolEnv[_Budgeted]):
    async def initial_state(self) -> _Budgeted:
        return _Budgeted(calls_remaining=5, calls_max=5)


@dataclass(frozen=True)
class _Plain:
    """A task state that carries none of the harness's bookkeeping."""

    n: int = 0


class _PlainEnv(ToolEnv[_Plain]):
    async def initial_state(self) -> _Plain:
        return _Plain()


@pytest.mark.asyncio
async def test_dispatching_charges_the_round_budget_one_per_call() -> None:
    """`RoundBudget` is spent here, which is what makes a `StateCounter` fold ever fire.

    Two calls in one turn cost two: the budget is a tool-call budget, not a turn budget,
    and a model that batches its calls has done the same amount of looking.
    """
    env = _BudgetEnv([StorageTool(), SubmitTool()])
    turn = _turn(TOOL_CALL, TOOL_CALL)

    step = await env.step(await env.reset(), turn, workspace=InMemoryWorkspace())

    assert len(turn.tool_calls) == 2
    assert step.next_state.calls_remaining == 3
    assert step.next_state.calls_max == 5  # the refill line is the trigger's to write


@pytest.mark.asyncio
async def test_a_state_without_the_budget_fields_is_left_alone() -> None:
    """A task naming its budget something else still charges it in its own override."""
    env = SubmitEnv([StorageTool()])

    ws = InMemoryWorkspace()

    step = await env.step(SubmitState(), _turn(TOOL_CALL), workspace=ws)

    assert not hasattr(step.next_state, "calls_remaining")


@pytest.mark.asyncio
async def test_a_state_with_no_submit_fields_can_dispatch_and_receive_feedback() -> (
    None
):
    """Endings and reminders require no bookkeeping on task state."""
    env = _PlainEnv([StorageTool(), SubmitTool()])
    state = await env.reset()  # the check passes: nothing is in play

    ran = await env.step(state, _turn(TOOL_CALL), workspace=InMemoryWorkspace())
    assert ran.next_state is state  # not even copied

    # No-tool feedback leaves this plain state unchanged.
    silent = await env.step(state, parse_turn("d</think>x"))
    assert not silent.done
    assert silent.next_state is state

    ended = await env.step(state, _turn(_submit("x")))
    assert ended.done
    assert ended.next_state is state


@pytest.mark.asyncio
async def test_reset_validates_initial_state_supplied_by_a_mixin() -> None:
    """A shared initial-state hook still passes through the common validation."""

    class _ResetMixin:
        async def initial_state(self) -> _Plain:
            return _Plain()

    class _Mixed(_ResetMixin, ToolEnv[_Plain]):
        pass

    assert await _Mixed([StorageTool()]).reset() == _Plain()


@pytest.mark.asyncio
async def test_reset_builds_fresh_state_from_environment_configuration() -> None:
    class _Seeded(ToolEnv[_Plain]):
        def __init__(self, seed: int = 0) -> None:
            super().__init__([StorageTool()])
            self.seed = seed

        async def initial_state(self) -> _Plain:
            return _Plain(n=self.seed)

    env = _Seeded(seed=3)
    first, second = await asyncio.gather(env.reset(), env.reset())
    assert first.n == second.n == 3
    assert first is not second
    assert (await _Seeded().reset()).n == 0


@pytest.mark.asyncio
async def test_only_the_mixins_opt_a_state_into_charging_and_answers() -> None:
    """A field that merely shares a name is the task's own business."""

    @dataclass(frozen=True)
    class _Named:
        calls_remaining: int = 3
        answer: str | None = None

    class _NamedEnv(ToolEnv[_Named]):
        async def initial_state(self) -> _Named:
            return _Named()

    env = _NamedEnv([])
    state = await env.reset()
    assert env.on_tool_calls(state, ToolTurn(text="", tool_calls=())) is state
    submission = Submission({"answer": "x"}, tool=SubmitTool())
    assert env.on_submit(state, ToolTurn(text=""), submission) is state
