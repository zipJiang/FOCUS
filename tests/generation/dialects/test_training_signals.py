"""What the dialect records reaches training: spans narrow masks, issues travel on."""

from __future__ import annotations

import pytest

from focus.generation.dialects import HermesDialect, Issue, Span
from focus.harness import regions
from focus.harness.packing import train_on
from focus.harness.turn import Turn
from tests.helpers import (
    ScriptedGenerator,
    SubmitEnv,
    complete,
    tool_call,
    toy_runner,
)


def _turn(tokens: int, spans: tuple[Span, ...]) -> Turn[object]:
    return Turn(prefix=(1, 2), tokens=tuple(range(10, 10 + tokens)), spans=spans)


def test_a_span_mask_keeps_masked_tokens_as_context() -> None:
    turn = _turn(6, (Span("reasoning", 0, 3), Span("call", 3, 5), Span("markup", 5, 6)))
    full = regions([turn])[0]
    narrow = regions([turn], mask=train_on("call"))[0]
    assert full.tokens == narrow.tokens
    assert sum(full.trainable) == 6
    assert narrow.trainable == (False, False, False, False, False, True, True, False)


def test_a_turn_without_spans_is_untouched_by_a_mask() -> None:
    turn = _turn(3, ())
    assert sum(regions([turn], mask=train_on("call"))[0].trainable) == 3


async def test_issues_reach_the_turn_the_pack_and_the_reward() -> None:
    gen = ScriptedGenerator(
        [
            "r</think><tool_call>not json</tool_call>",
            f"r</think>{tool_call('submit', answer='42')}",
        ]
    )
    agent = toy_runner(gen, env=SubmitEnv(issue_penalty=0.25), dialect=HermesDialect)
    rs = await complete(agent, "q")
    first, second = rs.turns
    assert first.issues == (Issue.UNDECODABLE_CALL,)
    assert second.issues == ()
    assert first.transition is not None
    assert first.transition.reward_step == pytest.approx(-0.25)
    assert rs.state.answer == "42"
    # every pack lists the issues of the turns it packs, for filtering
    assert [issue for pack in regions(rs.turns) for _, issue in pack.issues] == [
        Issue.UNDECODABLE_CALL
    ]
    # and the recorded spans tile each completion
    assert first.spans[0].start == 0
    assert first.spans[-1].end == len(first.tokens)
