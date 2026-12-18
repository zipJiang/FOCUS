"""Warm up a served critic before the actor trains: collect, train the critic, repeat.

A trainer updates the actor after every step, so critic-only rounds cannot run
inside it (Slime would take an actor step even on zero advantages, and its weight
decay alone moves the weights). :func:`warm_up` runs them beforehand, with the same
:data:`~focus.integrations.common.CollectorFor` and a frozen actor served anywhere --
the inference server the run starts from.

Round ``r`` of ``K`` is critic step ``r - K``: the warm-up occupies steps ``-K`` to
``-1``, so the trainer's step 0 follows the critic's last warm-up step with no gap,
as the critic server requires.

    python -m focus.integrations.warmup my_task:warmup --rounds 10 --trees 64

``my_task.warmup`` is a :class:`WarmUp`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import itertools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from focus.generation.policy import Policy
from focus.harness.workspace import Workspace
from focus.integrations.common import (
    CollectorFor,
    CriticSink,
    Problem,
    StepCritic,
    collect_records,
    hand_off,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WarmUp:
    """What critic warm-up needs: the task, a frozen actor, and the served critic."""

    collector_for: CollectorFor
    problems: Sequence[Problem]
    policy: Policy
    critic: StepCritic
    critic_sink: CriticSink | None = None
    workspace_for: Callable[[Problem], Workspace] | None = None


async def warm_up(
    setup: WarmUp, *, rounds: int, trees: int, max_concurrent_trees: int | None = None
) -> list[dict[str, Any]]:
    """Run ``rounds`` critic-only steps of ``trees`` trees each; return per-round stats.

    Problems are taken in order, cycling. A tree whose collection fails is skipped
    and counted -- warm-up has no step size to keep -- but a round in which every
    tree fails raises.
    """
    if rounds < 1 or trees < 1 or not setup.problems:
        raise ValueError("Use positive rounds and trees, and at least one problem")
    problems = itertools.cycle(setup.problems)
    limit = asyncio.Semaphore(max_concurrent_trees or trees)

    async def grow(problem: Problem, slot: int, step: int) -> list[dict[str, Any]]:
        async with limit:
            _, critic = await collect_records(
                setup.collector_for(setup.policy, problem),
                problem,
                group_index=slot,
                workspace_for=setup.workspace_for,
                provenance={
                    "warmup_step": step,
                    "tree": slot,
                    "problem_id": problem.id,
                },
            )
        return critic

    reports = []
    for r in range(rounds):
        step = r - rounds
        version = await setup.critic.begin_step(step)
        batch = [next(problems) for _ in range(trees)]
        results = await asyncio.gather(
            *(grow(p, slot, step) for slot, p in enumerate(batch)),
            return_exceptions=True,
        )
        failed = [
            (p.id, repr(x))
            for p, x in zip(batch, results, strict=True)
            if isinstance(x, BaseException)
        ]
        if len(failed) == trees:
            raise RuntimeError(f"warm-up step {step}: every tree failed: {failed[:3]}")
        records = [
            record
            for result in results
            if not isinstance(result, BaseException)
            for record in result
        ]
        await hand_off(
            step, records, critic=setup.critic, critic_sink=setup.critic_sink
        )
        report = {
            "step": step,
            "version": version,
            "trees": trees - len(failed),
            "failed": len(failed),
            "critic_records": len(records),
        }
        logger.info("critic warm-up %s", report)
        for problem_id, error in failed:
            logger.warning(
                "warm-up step %d: problem %r failed: %s", step, problem_id, error
            )
        reports.append(report)
    return reports


def _load(path: str) -> Any:
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr or "warmup")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m focus.integrations.warmup")
    parser.add_argument("setup", help="module:attribute of a WarmUp")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--trees", type=int, required=True, help="trees per round")
    parser.add_argument("--max-concurrent-trees", type=int)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    setup = _load(args.setup)
    if not isinstance(setup, WarmUp):
        raise SystemExit(f"{args.setup} is not a focus.integrations.warmup.WarmUp")
    asyncio.run(
        warm_up(
            setup,
            rounds=args.rounds,
            trees=args.trees,
            max_concurrent_trees=args.max_concurrent_trees,
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["WarmUp", "main", "warm_up"]
