"""Slime's rollout step, run by FOCUS: one search tree per prompt.

:func:`make_rollout` builds the function Slime calls once per step
(``--rollout-function-path``). It draws ``--rollout-batch-size`` prompts, grows one
tree for each with the user's :data:`~focus.integrations.common.CollectorFor`, and
returns every tree's actor spans as Slime samples whose ``reward`` is the span's
FOCUS weight. :mod:`focus.integrations.slime.hooks` makes Slime train on exactly
those weights.

A step must hold exactly ``--rollout-batch-size`` trees: Slime silently drops
trailing trees that do not fill an optimizer step. A tree whose collection fails is
therefore replaced by a fresh prompt, within a per-step budget, and the step fails
loudly once the budget is spent.

Evaluation stays per sample: :func:`make_evaluate` builds the hook Slime's own eval
rollout calls for every eval prompt (``--custom-generate-function-path``).
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from focus.harness.packing import regions
from focus.harness.workspace import Workspace
from focus.integrations.common import (
    CollectorFor,
    CriticSink,
    Problem,
    StepCritic,
    collect_records,
    hand_off,
)
from focus.integrations.slime._contract import (
    check_rollout_args,
    samples_per_step_multiple,
)
from focus.integrations.slime.samples import (
    padding_sample,
    policy_for,
    problem_of,
    respond,
    to_sample,
)

logger = logging.getLogger(__name__)


class RolloutFn(Protocol):
    """Slime's ``generate_rollout(args, rollout_id, data_source, evaluation)``."""

    def __call__(
        self, args: Any, rollout_id: int, data_source: Any, evaluation: bool = False
    ) -> Any: ...


class GenerateHook(Protocol):
    """Slime's per-sample ``generate(args, sample, sampling_params)``."""

    async def __call__(
        self, args: Any, sample: Any, sampling_params: Any = None
    ) -> Any: ...


@dataclass(frozen=True)
class _Tree:
    """One prompt's collection: its Slime samples and its critic records."""

    slot: int
    samples: list[Any]
    critic: list[dict[str, Any]]
    seconds: float


def pad_steps(groups: list[list[Any]], trees_per_step: int, multiple: int) -> int:
    """Pad each optimizer step's samples to a multiple of ``multiple``; count the pads.

    Slime cuts a rollout step into optimizer steps of ``trees_per_step`` trees, in
    order (``dp_schedule.py:147``). Each step's shortfall is made up with
    :func:`~focus.integrations.slime.samples.padding_sample` copies in that step's
    last tree, which train nothing and leave the step's tree count unchanged.
    """
    added = 0
    for start in range(0, len(groups), trees_per_step):
        step = groups[start : start + trees_per_step]
        short = -sum(len(group) for group in step) % multiple
        step[-1].extend(padding_sample(step[-1][0]) for _ in range(short))
        added += short
    return added


def _step_metrics(trees: list[_Tree], replaced: int) -> dict[str, float]:
    """What the step trained on, for Slime's rollout log (padding aside)."""
    spans = [s for tree in trees for s in tree.samples]
    counts = [s.loss_mask.count(1) for s in spans]
    tokens = float(sum(counts))
    weighted = sum(n * s.reward for n, s in zip(counts, spans, strict=True))
    magnitude = sum(n * abs(s.reward) for n, s in zip(counts, spans, strict=True))
    return {
        "focus/trees": float(len(trees)),
        "focus/replaced_trees": float(replaced),
        "focus/actor_spans": float(len(spans)),
        "focus/critic_records": float(sum(len(tree.critic) for tree in trees)),
        "focus/trainable_tokens": tokens,
        "focus/advantage_token_mean": weighted / tokens if tokens else 0.0,
        "focus/advantage_abs_token_mean": magnitude / tokens if tokens else 0.0,
        "focus/tree_seconds_median": statistics.median(t.seconds for t in trees),
        "focus/tree_seconds_max": max(t.seconds for t in trees),
    }


def make_rollout(
    collector_for: CollectorFor,
    *,
    profile: str | None = None,
    critic: StepCritic | None = None,
    critic_sink: CriticSink | None = None,
    workspace_for: Callable[[Problem], Workspace] | None = None,
    allow_partial: bool = False,
    max_concurrent_trees: int | None = None,
    max_replacements: int | None = None,
    tree_timeout: float | None = None,
    extra_trees: int = 0,
) -> RolloutFn:
    """Slime's rollout function: one FOCUS search tree per prompt.

    ``max_concurrent_trees`` bounds the trees growing at once (default: the whole
    step); requests to SGLang are further bounded by Slime's HTTP client
    (``--sglang-server-concurrency`` per engine). Slime's router, cache-aware by
    default, sends a token-id request to the engine holding its prefix, so a tree's
    branches reuse their shared prefix's KV cache (measured with sglang-router 0.3.2;
    under heavy imbalance it balances load instead). ``max_replacements`` bounds the
    failed trees replaced per step (default: ``--rollout-batch-size``); a tree that
    takes longer than ``tree_timeout`` seconds counts as failed.

    ``extra_trees`` starts that many trees beyond the step, keeps the first
    ``--rollout-batch-size`` to finish, and cancels the rest, so the slowest trees no
    longer hold up the step. It changes which problems train -- slow ones are dropped
    more often -- but not how any kept tree's advantages train.

    ``critic`` is a served critic: each step begins with ``critic.begin_step(step)``,
    so the step is scored by the critic trained on the step before, and ends with
    ``critic.end_step(step, records)``, which queues training on this step's critic
    records while Slime trains the actor. Collectors may score through any client of
    the same server. Each step's critic records also go to ``critic_sink`` in one
    call. Every record carries ``metadata["training"]``: the step, the tree, and the
    problem. ``profile`` resolves the served model's format. Collectors are used
    once, inside ``async with``.

    Every actor span is kept: dropping near-zero advantages would change the
    gradient, however slightly.
    """
    if max_concurrent_trees is not None and max_concurrent_trees < 1:
        raise ValueError("max_concurrent_trees must be positive")
    if max_replacements is not None and max_replacements < 0:
        raise ValueError("max_replacements must be nonnegative")
    if extra_trees < 0 or (tree_timeout is not None and tree_timeout <= 0):
        raise ValueError("extra_trees must be nonnegative and tree_timeout positive")

    async def collect_step(args: Any, step: int, data_source: Any) -> Any:
        from slime.rollout.base_types import RolloutFnTrainOutput

        started = time.monotonic()
        multiple = samples_per_step_multiple(check_rollout_args(args))
        target = int(args.rollout_batch_size)
        budget = target if max_replacements is None else max_replacements
        policy = policy_for(args, profile=profile)
        tokenizer = policy.format.codec.tokenizer
        limit = asyncio.Semaphore(max_concurrent_trees or target + extra_trees)
        replaced = 0
        waited = 0.0
        if critic is not None:
            waited = time.monotonic()
            await critic.begin_step(step)
            waited = time.monotonic() - waited

        def draw() -> Any:
            (group,) = data_source.get_samples(1)
            (source,) = group
            return source

        async def grow(slot: int) -> _Tree:
            nonlocal replaced
            source = draw()
            while True:
                problem = problem_of(source)
                try:
                    async with limit:
                        began = time.monotonic()
                        actor, targets = await asyncio.wait_for(
                            collect_records(
                                collector_for(policy, problem),
                                problem,
                                group_index=slot,
                                workspace_for=workspace_for,
                                allow_partial=allow_partial,
                                provenance={
                                    "rollout_step": step,
                                    "tree": slot,
                                    "problem_id": problem.id,
                                },
                            ),
                            tree_timeout,
                        )
                    if not actor:
                        raise ValueError("the tree produced no actor segments")
                    # Converted here, while other trees are still growing.
                    samples = [
                        to_sample(record, source, tokenizer, rollout_id=slot)
                        for record in actor
                    ]
                    return _Tree(slot, samples, targets, time.monotonic() - began)
                except Exception as exc:
                    if replaced >= budget:
                        raise RuntimeError(
                            f"rollout step {step}: {replaced} trees already replaced; "
                            + f"problem {problem.id!r} failed too"
                        ) from exc
                    replaced += 1
                    logger.warning(
                        "rollout step %d: replacing problem %r: %r",
                        step,
                        problem.id,
                        exc,
                    )
                    source = draw()

        # Slots are rollout ids: unique within the step, whichever trees are kept.
        tasks = [
            asyncio.create_task(grow(slot)) for slot in range(target + extra_trees)
        ]
        trees: list[_Tree] = []
        try:
            for finished in asyncio.as_completed(tasks):
                trees.append(await finished)
                if len(trees) == target:
                    break
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        trees.sort(key=lambda tree: tree.slot)
        groups = [list(tree.samples) for tree in trees]
        padding = pad_steps(groups, int(args.global_batch_size), multiple)
        handed = time.monotonic()
        await hand_off(
            step,
            [record for tree in trees for record in tree.critic],
            critic=critic,
            critic_sink=critic_sink,
        )
        done = time.monotonic()
        metrics = {
            **_step_metrics(trees, replaced),
            "focus/padding_samples": float(padding),
            "focus/critic_begin_seconds": waited,
            "focus/critic_handoff_seconds": done - handed,
            "focus/step_seconds": done - started,
        }
        return RolloutFnTrainOutput(samples=groups, metrics=metrics)

    def generate_rollout(
        args: Any, rollout_id: int, data_source: Any, evaluation: bool = False
    ) -> Any:
        if evaluation:
            raise ValueError(
                "FOCUS evaluation runs through Slime's per-sample eval rollout: "
                + "pass --evaluate to `python -m focus.integrations.slime flags`"
            )
        # Slime's HTTP client lives on its background loop; run there.
        from slime.utils.async_utils import run

        return run(collect_step(args, rollout_id, data_source))

    return generate_rollout


def make_evaluate(
    collector_for: CollectorFor,
    *,
    profile: str | None = None,
    workspace_for: Callable[[Problem], Workspace] | None = None,
) -> GenerateHook:
    """Slime's per-sample eval hook: one unbranched rollout, scored.

    Runs the collector's agent once from the prompt and returns a ``Sample`` whose
    reward is the outcome -- for a correctness reward, 0 or 1 -- rather than an
    advantage.
    """

    async def evaluate(args: Any, sample: Any, sampling_params: Any = None) -> Any:
        del sampling_params
        policy = policy_for(args, profile=profile)
        problem = problem_of(sample)
        collector = collector_for(policy, problem)
        workspace = None if workspace_for is None else workspace_for(problem)
        async with collector:
            endpoint = await collector.agent.run_from(
                problem.prompt, workspace=workspace
            )
        packed = regions(endpoint.turns)
        if not packed:
            raise ValueError(f"evaluation generated nothing for {problem.id!r}")
        last = packed[-1]
        mask = list(last.trainable)
        start = mask.index(True) if True in mask else len(mask)
        logprobs = last.logprobs or (0.0,) * len(mask)
        result = respond(
            sample, last.tokens, mask, logprobs, start, policy.format.codec.tokenizer
        )
        result.reward = float(endpoint.reward_outcome)
        if endpoint.truncated:
            result.status = result.Status.TRUNCATED
        return result

    return evaluate


__all__ = [
    "GenerateHook",
    "RolloutFn",
    "make_evaluate",
    "make_rollout",
    "pad_steps",
]
