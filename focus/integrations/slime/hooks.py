"""The three Slime hooks that carry a FOCUS advantage to the gradient unchanged.

Each actor sample's ``reward`` is the FOCUS weight of the edge its tokens belong to.
Between the rollout and the optimizer, Slime would otherwise:

1. center rewards within each prompt group -- :func:`preserve_advantages` returns
   them as given;
2. compute its own advantages -- :func:`advantages` broadcasts each sample's weight
   over its response tokens instead;
3. average each rollout's token losses, so a segment's weight shrinks with its
   tree's size -- :func:`sum_policy_tokens` sums them instead.

What remains is a constant. Slime scales each micro-batch loss by
``num_microbatches / G * dp_cp_size`` (``loss.py:1355``); Megatron divides it by
``num_microbatches`` (``schedules.py:264``) and averages gradients over ``dp_cp``
(``distributed_data_parallel.py:175``). The step's gradient is therefore that of

    L = (1/G) * sum over every span in the step, over every token with mask 1, of
        -min(r_t * A, clip(r_t, 1 - eps_clip, 1 + eps_clip_high) * A)

with ``A`` the span's FOCUS weight, ``r_t`` the token's probability ratio against the
old log probabilities, and ``G`` = ``--global-batch-size``, the number of trees per
optimizer step. Every step holds exactly ``G`` trees (``dp_schedule.py:135, 150``), so
``1/G`` is the same in every step: a learning-rate scale, not a renormalization.
Gradient clipping (``--clip-grad``) and the optimizer act on that gradient as on any
other. :mod:`focus.integrations.slime._contract` refuses the settings that would
change ``L``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from focus.integrations.slime._contract import check_train_args


def _weight(value: Any) -> float:
    """One sample's FOCUS weight as a finite float."""
    if isinstance(value, dict):
        raise ValueError("FOCUS samples carry a scalar reward; unset --reward-key")
    weight = float(value)
    if not math.isfinite(weight):
        raise ValueError(f"Non-finite FOCUS advantage {weight!r}")
    return weight


def preserve_advantages(args: Any, samples: list[Any]) -> tuple[list[float], ...]:
    """Reward post-process hook: return the FOCUS weights unchanged.

    Replaces Slime's group centering (``RolloutManager._post_process_rewards``), which
    would subtract each prompt group's mean reward.
    """
    del args
    values = [_weight(sample.reward) for sample in samples]
    return values, values


def advantages(args: Any, rollout_data: dict[str, Any]) -> None:
    """Advantage hook: each sample's FOCUS weight on every one of its response tokens.

    The tensors follow the loss masks, which every training step has. (Slime fills
    ``log_probs`` only when it cannot reuse the training forward's, so they cannot
    serve as the template.) Returns are zero: the critic is trained by FOCUS, not by
    Slime. Every call re-checks the actor's own args, which Megatron role overrides
    may have changed.
    """
    import torch

    check_train_args(args)
    masks = rollout_data["loss_masks"]
    rewards = rollout_data["rewards"]
    if len(masks) != len(rewards):
        raise ValueError(f"{len(rewards)} rewards for {len(masks)} loss masks")
    reference = rollout_data.get("log_probs") or rollout_data.get("rollout_log_probs")
    if reference and any(
        len(lp) != len(mask) for lp, mask in zip(reference, masks, strict=True)
    ):
        raise ValueError("Log probabilities and loss masks disagree on response length")
    weights = [_weight(reward) for reward in rewards]
    rollout_data["advantages"] = [
        torch.full(mask.shape, weight, dtype=torch.float32, device=mask.device)
        for mask, weight in zip(masks, weights, strict=True)
    ]
    rollout_data["returns"] = [
        torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
        for mask in masks
    ]


def sum_policy_tokens(
    total_lengths: Any,
    response_lengths: Any,
    loss_masks: list[Any],
    calculate_per_token_loss: bool = False,
) -> Callable[[Any], Any]:
    """Policy-loss reducer hook: sum the masked token losses.

    Slime's default divides each rollout's token losses by that rollout's total
    trainable tokens; summing instead gives every token its span's full weight,
    whatever else its tree produced.
    """
    import torch

    if calculate_per_token_loss:
        raise ValueError("FOCUS advantages need --calculate-per-token-loss off")
    lengths = list(response_lengths)
    if [int(m.numel()) for m in loss_masks] != [int(n) for n in lengths]:
        raise ValueError("Expected unsplit response tokens; use context parallel 1")
    del total_lengths
    mask = torch.cat(list(loss_masks))

    def reduce(loss: Any) -> Any:
        if loss.numel() != mask.numel():
            raise ValueError("Expected unsplit response tokens; use context parallel 1")
        return (loss * mask).sum()

    return reduce


__all__ = ["advantages", "preserve_advantages", "sum_policy_tokens"]
