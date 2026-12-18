"""FOCUS advantages through Slime's real step scheduler and PPO loss.

Runs when a Slime checkout is importable -- point ``SLIME_ROOT`` at one. A rollout
step of FOCUS samples goes through the integration's hooks, Slime's own
``build_dp_schedule`` (steps, DP ranks, dynamic micro-batches) and
``compute_policy_loss``, and the loss scaling of Slime's ``loss_function`` and
Megatron's ``forward_step`` and DDP. Those last two need Megatron to import, so their
three scale factors are applied here as written at the verified revisions (Slime
``loss.py:1355``, Megatron ``schedules.py:264``, ``distributed_data_parallel.py:175``).

Every token's gradient must be ``1/G`` times the derivative of its own span's PPO
term, whatever the DP and micro-batch layout.
"""

from __future__ import annotations

import os
import random
import sys
from types import SimpleNamespace
from typing import Any

import pytest

if (root := os.environ.get("SLIME_ROOT")) and root not in sys.path:
    sys.path.insert(0, root)

torch = pytest.importorskip("torch")
dp_schedule = pytest.importorskip("slime.utils.dp_schedule")
ppo_utils = pytest.importorskip("slime.utils.ppo_utils")
slime_types = pytest.importorskip("slime.utils.types")

from focus.integrations.slime import (  # noqa: E402
    advantages,
    preserve_advantages,
    sum_policy_tokens,
    to_sample,
)
from focus.integrations.slime.rollout import pad_steps  # noqa: E402
from tests.helpers import FakeChatTokenizer  # noqa: E402
from tests.integrations.test_slime import slime_args  # noqa: E402

EPS = 0.2  # --eps-clip; --eps-clip-high defaults to it (arguments.py:1882)
G = 2  # --global-batch-size: trees per optimizer step
TREES = 6  # --rollout-batch-size: three optimizer steps


def _step(seed: int, dp: int) -> list[Any]:
    """A rollout step's samples: each tree several spans of random shape and weight,
    padded for ``dp`` ranks as the FOCUS rollout pads them."""
    rng = random.Random(seed)
    groups: list[list[Any]] = []
    for tree in range(TREES):
        groups.append([])
        for _ in range(rng.randint(2, 4)):
            prompt, response = rng.randint(2, 5), rng.randint(1, 6)
            mask = (
                [False] * prompt
                + [True]
                + [rng.random() < 0.7 for _ in range(response - 1)]
            )
            record = {
                "tokens": [rng.randint(65, 90) for _ in mask],
                "loss_mask": mask,
                "logprobs": [-rng.uniform(0.05, 3.0) for _ in mask],
                "reward": rng.uniform(-2.0, 2.0),
                "metadata": {"lane": "actor"},
            }
            source = slime_types.Sample(index=tree, prompt="p")
            groups[-1].append(
                to_sample(
                    record,
                    source,
                    FakeChatTokenizer(),
                    rollout_id=tree,
                )
            )
    pad_steps(groups, G, dp)
    return [sample for group in groups for sample in group]


def _expected(old: Any, new: Any, mask: Any, weight: float) -> Any:
    """d/d(new log prob) of (1/G) * sum_t mask_t * -min(r A, clip(r) A), by hand."""
    ratio = (new - old).exp()
    # The clipped branch is active (and flat) only outside [1-EPS, 1+EPS] on the side
    # the sign of A makes binding; everywhere else the derivative is -A r.
    flat = (weight > 0) & (ratio > 1 + EPS) | (weight < 0) & (ratio < 1 - EPS)
    grad = torch.where(flat, torch.zeros_like(ratio), -weight * ratio)
    return grad * mask / G


def _layout_gradients(
    samples: list[Any], new: list[Any], *, dp: int, max_tokens: int, reducer: Any
) -> list[Any]:
    """Each sample's gradient after Slime's schedule, loss scaling, and DP averaging."""
    for leaf in new:
        leaf.grad = None
    _, rewards = preserve_advantages(None, samples)
    rollout_ids = [s.rollout_id for s in samples]
    lengths = [len(s.tokens) for s in samples]
    args = SimpleNamespace(
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=max_tokens,
        balance_by_flops=False,
        balance_data=False,
        micro_batch_size=None,
    )
    config = {
        "dp_size": dp,
        "cp_size": 1,
        "vpp_size": 1,
        "microbatch_group_size_per_vp_stage": 1,
    }
    partitions, micro_batches, num_microbatches, step_sizes = (
        dp_schedule.build_dp_schedule(
            args, config, lengths, global_batch_size=G, rollout_indices=rollout_ids
        )
    )
    assert sorted(i for part in partitions for i in part) == list(range(len(samples)))
    assert step_sizes == [G] * (TREES // G)

    masks = [torch.tensor(s.loss_mask, dtype=torch.int) for s in samples]
    olds = [torch.tensor(s.rollout_log_probs) for s in samples]
    for rank in range(dp):
        mine = partitions[rank]
        data: dict[str, Any] = {
            "loss_masks": [masks[i] for i in mine],
            "rewards": [rewards[i] for i in mine],
        }
        advantages(slime_args(), data)  # once per rank, before training
        cursor = 0
        for step, count in enumerate(num_microbatches):
            for local in micro_batches[rank][cursor : cursor + count]:
                rows = [mine[j] for j in local]
                new_lp = torch.cat([new[i] for i in rows])
                old_lp = torch.cat([olds[i] for i in rows])
                adv = torch.cat([data["advantages"][j] for j in local])
                pg, _ = ppo_utils.compute_policy_loss(old_lp - new_lp, adv, EPS, EPS)
                loss = reducer(
                    [lengths[i] for i in rows],
                    [samples[i].response_length for i in rows],
                    [masks[i] for i in rows],
                    rows,
                )(pg)
                loss = loss * count / step_sizes[step] * dp  # Slime loss_function
                loss = loss / count  # Megatron forward_step
                (loss / dp).backward()  # DDP averages over dp
            cursor += count
    return [leaf.grad.clone() for leaf in new]


def _focus_reducer(total: Any, response: Any, masks: Any, rows: Any) -> Any:
    return sum_policy_tokens(total, response, masks)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("dp", "max_tokens"), [(1, 10_000), (2, 12), (3, 8), (4, 1)])
def test_every_token_trains_on_its_own_span_s_advantage(
    seed: int, dp: int, max_tokens: int
) -> None:
    samples = _step(seed, dp)
    rng = random.Random(100 + seed)
    new = [
        torch.tensor(
            [lp + rng.uniform(-0.5, 0.5) for lp in s.rollout_log_probs],
            requires_grad=True,
        )
        for s in samples
    ]
    expected = [
        _expected(
            torch.tensor(s.rollout_log_probs),
            leaf.detach(),
            torch.tensor(s.loss_mask, dtype=torch.float32),
            torch.tensor(s.reward, dtype=torch.float32).item(),
        )
        for s, leaf in zip(samples, new, strict=True)
    ]
    got = _layout_gradients(
        samples, new, dp=dp, max_tokens=max_tokens, reducer=_focus_reducer
    )
    for s, g, e in zip(samples, got, expected, strict=True):
        torch.testing.assert_close(g, e)
        if s.metadata["focus"].get("padding"):
            assert not g.any()  # padding trains nothing


def test_slime_s_default_reducer_would_shrink_weights_by_tree_size() -> None:
    """The control: Slime's per-rollout mean (cp_utils.py:73 with rollout_mask_sums)
    divides each token by its tree's trainable-token total, so the check above
    distinguishes the FOCUS reducer from it."""
    samples = _step(0, 2)
    totals: dict[int, int] = {}
    for s in samples:
        totals[s.rollout_id] = totals.get(s.rollout_id, 0) + sum(s.loss_mask)

    def slime_default(total: Any, response: Any, masks: Any, rows: Any) -> Any:
        denoms = [totals[samples[i].rollout_id] for i in rows]

        def reduce(x: Any) -> Any:
            parts = x.split(list(response))
            return sum(
                (p * m).sum() / max(d, 1)
                for p, m, d in zip(parts, masks, denoms, strict=True)
            )

        return reduce

    new = [torch.tensor(s.rollout_log_probs, requires_grad=True) for s in samples]
    ours = _layout_gradients(samples, new, dp=2, max_tokens=12, reducer=_focus_reducer)
    default = _layout_gradients(
        samples, new, dp=2, max_tokens=12, reducer=slime_default
    )
    for s, a, b in zip(samples, ours, default, strict=True):
        torch.testing.assert_close(b, a / totals[s.rollout_id])
