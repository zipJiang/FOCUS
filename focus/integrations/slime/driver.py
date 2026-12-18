"""Train with Slime and the FOCUS critic: Slime's training loop, with the critic's part.

    python -m focus.integrations.slime train <Slime's args> \\
        --focus-critic dedicated --focus-critic-model Qwen/Qwen3.5-4B \\
        --focus-critic-run-dir RUN/critic [--focus-async]

Two loops, reimplementing Slime's ``train.py`` and ``train_async.py`` (at
``3edd3682``; check them against a newer Slime before upgrading):

synchronous (default)
    Generate rollout ``r``, train the actor on it, update the engines' weights, then
    generate ``r + 1``. Works with ``--colocate``.
1-step async (``--focus-async``)
    Generate rollout ``r + 1`` while the actor trains on ``r``: each rollout is
    sampled from the policy one update behind the one it trains. Needs separate
    actor and rollout GPUs, as in Slime.

The critic (:mod:`focus.integrations.slime.critic`) adds at most three things:

* it starts before the rollout manager, whose rollout function connects to it;
* a colocated critic trains in a turn of its own, after the actor (synchronous only);
* it checkpoints with the actor, under the same rollout id.

The rollout steps the critic itself (``make_rollout(..., critic=SlimeCritic())``):
``begin_step(r)`` waits for the critic's training on ``r - 1``, so every rollout is
scored by a critic trained on all rollouts before it -- in 1-step-async training too,
where the actor alone runs one update behind.
"""

from __future__ import annotations

import argparse
from typing import Any

from focus.integrations.slime.critic import (
    CriticHost,
    add_critic_arguments,
    check_critic_args,
    host_critic,
)


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The FOCUS flags, added to Slime's own parser."""
    parser.add_argument(
        "--focus-async",
        action="store_true",
        help="1-step async: generate the next rollout while the actor trains",
    )
    return add_critic_arguments(parser)


class _Run:
    """What one loop iteration needs: Slime's actor and rollout manager, the critic."""

    def __init__(
        self,
        args: Any,
        actor: Any,
        rollout_manager: Any,
        critic: CriticHost | None,
        rollouts_per_epoch: int,
        get: Any,
    ) -> None:
        from slime.utils.misc import should_run_periodic_action

        self.args, self.actor, self.rollouts = args, actor, rollout_manager
        self.critic, self.per_epoch, self.get = critic, rollouts_per_epoch, get
        self._periodic = should_run_periodic_action

    def due(self, rollout_id: int, interval: int | None, *, last: bool) -> bool:
        if last:
            return bool(
                self._periodic(
                    rollout_id, interval, self.per_epoch, self.args.num_rollout
                )
            )
        return bool(self._periodic(rollout_id, interval, self.per_epoch))

    def evaluate(self, rollout_id: int) -> None:
        self.get(self.rollouts.eval.remote(rollout_id))

    def saving(self, rollout_id: int) -> bool:
        return self.due(rollout_id, self.args.save_interval, last=True)

    def save_actor(self, rollout_id: int) -> None:
        force_sync = rollout_id == self.args.num_rollout - 1
        self.actor.save_model(rollout_id, force_sync=force_sync)
        if self.args.rollout_global_dataset:
            self.get(self.rollouts.save.remote(rollout_id))

    def save_critic(self) -> None:
        """Checkpoint the critic once its queued training has run -- through the
        rollout whose step closed last, which the caller times to be the actor's."""
        if self.critic is not None:
            self.critic.save()


def train_sync(run: _Run) -> None:
    """Slime's ``train.py`` loop, with the critic's turn after the actor's."""
    args, get = run.args, run.get
    if args.offload_rollout:
        get(run.rollouts.onload_weights.remote())
    run.actor.update_weights()
    if args.check_weight_update_equal:
        get(run.rollouts.check_weights.remote(action="compare"))
    if args.offload_rollout:
        get(run.rollouts.onload_kv.remote())
    if args.num_rollout == 0 and args.eval_interval is not None:
        run.evaluate(0)

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if (
            args.eval_interval is not None
            and rollout_id == 0
            and not args.skip_eval_before_train
        ):
            run.evaluate(rollout_id)
        data = get(run.rollouts.generate.remote(rollout_id))
        if args.offload_rollout:
            get(run.rollouts.offload.remote())
        get(run.actor.async_train(rollout_id, data))
        if not args.offload_train:  # otherwise the actor offloaded after training
            run.actor.clear_memory()
        if run.critic is not None:
            run.critic.train()  # a colocated critic's turn; a no-op otherwise
        if run.saving(rollout_id):
            run.save_actor(rollout_id)
            run.save_critic()  # trained through this rollout; the next has not begun

        if args.offload_rollout:
            get(run.rollouts.onload_weights.remote())
        run.actor.update_weights()
        if args.offload_rollout:
            get(run.rollouts.onload_kv.remote())
        if run.due(rollout_id, args.eval_interval, last=False):
            run.evaluate(rollout_id)


def train_async(run: _Run) -> None:
    """Slime's ``train_async.py`` loop, weights updated every rollout: rollout
    ``r + 1`` is generated, on the weights trained through ``r - 1``, while the actor
    trains on ``r``."""
    args, get = run.args, run.get
    run.actor.update_weights()
    if args.check_weight_update_equal:
        get(run.rollouts.check_weights.remote(action="compare"))

    data = get(run.rollouts.generate.remote(args.start_rollout_id))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if run.saving(rollout_id):
            # Before rollout r + 1 begins: the critic's checkpoint is then trained
            # through r, as the actor's will be. (begin_step(r + 1) would wait for
            # that training anyway.)
            run.save_critic()
        upcoming = None
        if rollout_id + 1 < args.num_rollout:
            upcoming = run.rollouts.generate.remote(rollout_id + 1)
        get(run.actor.async_train(rollout_id, data))
        if run.saving(rollout_id):
            run.save_actor(rollout_id)
        # The next rollout finishes on the weights it began with; then update them.
        data = get(upcoming) if upcoming is not None else None
        run.actor.update_weights()
        if run.due(rollout_id, args.eval_interval, last=False):
            run.evaluate(rollout_id)


def check_args(args: Any) -> None:
    """Refuse a run the FOCUS driver does not support."""
    if args.release_train:
        raise ValueError("--release-train is not supported by the FOCUS driver")
    if getattr(args, "use_critic", False):
        raise ValueError("Slime's own critic is enabled; FOCUS trains the critic")
    if args.focus_async and args.colocate:
        raise ValueError("--focus-async needs separate actor and rollout GPUs")
    if args.focus_async and getattr(args, "update_weights_interval", 1) != 1:
        raise ValueError(
            "--focus-async updates the weights after every rollout (1-step async); "
            + "leave --update-weights-interval at 1"
        )
    check_critic_args(args)


def train(args: Any) -> None:
    """Run Slime's training with the FOCUS critic hosted as ``args`` asks."""
    import ray
    from slime.observability.logging_utils import (
        configure_logger,
        finish_tracking,
        init_tracking,
    )
    from slime.ray.placement_group import (
        create_placement_groups,
        create_rollout_manager,
        create_training_models,
    )

    configure_logger()
    check_args(args)
    placements = create_placement_groups(args)
    init_tracking(args)
    critic = host_critic(args, placements["actor"])  # before the rollout manager
    rollout_manager, rollouts_per_epoch = create_rollout_manager(
        args, placements["rollout"]
    )
    actor, _ = create_training_models(args, placements, rollout_manager)
    run = _Run(args, actor, rollout_manager, critic, rollouts_per_epoch, ray.get)
    try:
        (train_async if args.focus_async else train_sync)(run)
    finally:
        if critic is not None:
            critic.stop()
    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


def main(argv: list[str] | None = None) -> None:
    import sys

    from slime.utils.arguments import parse_args

    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    train(parse_args(add_custom_arguments=add_arguments))


__all__ = ["add_arguments", "check_args", "main", "train", "train_async", "train_sync"]
