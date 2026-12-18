"""Critic warm-up: critic-only steps before the trainer's first step."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from focus import Collector
from focus.integrations import Problem
from focus.integrations.warmup import WarmUp, warm_up
from tests.integrations.test_slime import (
    StepRecorder,
    _batch,
    _collector,
    _scripted,
    _submit,
    searching,
)

PROBLEMS = [Problem(f"p{i}", "42", i) for i in range(3)]


def _setup(critic: Any, **kwargs: Any) -> WarmUp:
    return WarmUp(
        collector_for=lambda policy, problem: _collector(policy),
        problems=PROBLEMS,
        policy=_scripted(*[_submit()] * 400),
        critic=critic,
        **kwargs,
    )


async def test_warm_up_occupies_the_steps_before_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def collect(self: Collector, prompt: Any, *, workspace: Any = None) -> Any:
        if prompt == "p1":
            raise RuntimeError("lean server down")
        return _batch()

    monkeypatch.setattr(Collector, "collect", collect)
    critic = StepRecorder()
    sunk: list[Any] = []
    reports = await warm_up(_setup(critic, critic_sink=sunk.extend), rounds=2, trees=4)
    # problems cycle p0 p1 p2 p0 | p1 p2 p0 p1: p1 fails once, then twice
    assert critic.calls == [
        ("begin", -2, 0),
        ("end", -2, 3),
        ("begin", -1, 0),
        ("end", -1, 2),
    ]
    assert [r["failed"] for r in reports] == [1, 2]
    assert {r["metadata"]["training"]["warmup_step"] for r in sunk} == {-2, -1}


async def test_a_round_in_which_every_tree_fails_stops_the_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def collect(self: Collector, prompt: Any, *, workspace: Any = None) -> Any:
        raise RuntimeError("router down")

    monkeypatch.setattr(Collector, "collect", collect)
    with pytest.raises(RuntimeError, match="every tree failed"):
        await warm_up(_setup(StepRecorder()), rounds=1, trees=2)


async def test_the_trainer_s_first_step_follows_a_real_warm_up(tmp_path: Path) -> None:
    pytest.importorskip("accelerate")
    pytest.importorskip("fastapi")
    from focus.services.critic.service import CriticService
    from tests.services.test_critic_service import served, tiny_learner

    learner = tiny_learner(max_length=1024, max_tokens_per_microbatch=4096)
    service = CriticService(learner, run_dir=tmp_path)
    service.start()
    critic = served(service)

    setup = WarmUp(
        collector_for=searching(lambda: critic),
        problems=PROBLEMS,
        policy=_scripted(*[_submit()] * 400),
        critic=critic,
    )
    try:
        reports = await warm_up(setup, rounds=2, trees=2)
        assert [r["version"] for r in reports] == ["v0", "v1"]
        assert await critic.begin_step(0) == "v2"  # trained through step -1
    finally:
        await critic.aclose()
        service.stop()
