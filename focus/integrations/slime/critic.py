"""Where the FOCUS critic runs during a Slime run, and how the rollout reaches it.

``--focus-critic`` picks one of three placements:

``dedicated``
    GPUs of the critic's own: a Ray placement group of
    ``--focus-critic-num-nodes`` x ``--focus-critic-num-gpus-per-node`` GPUs, one or
    many nodes, sharded with ``--focus-critic-fsdp``. It trains as each step closes,
    alongside the actor. Synchronous and 1-step-async training.
``colocated``
    The actor's GPUs: one rank per actor GPU, beside the actor (and the rollout
    engines, under ``--colocate``). It trains in a turn of its own after the actor's
    update, when the actor's GPUs are free (under ``--colocate`` the engines are
    offloaded too); its optimizer state lives in CPU memory between turns. Each rank
    holds the whole critic unless ``--focus-critic-fsdp`` shards it. Synchronous
    training only.
``external``
    A server started on its own (``python -m focus.services.critic serve``, under
    ``accelerate launch`` for many GPUs or nodes) at ``--focus-critic-url``. It trains
    as each step closes.

In every placement the driver publishes the critic's address under the Ray actor
name :data:`CRITIC_ACTOR`, and :class:`SlimeCritic`, built in the task module, finds
it there on first use. Everything that keeps FOCUS's advantages exact is unaffected
by the placement.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from typing import Any, Protocol

from focus.services.critic.client import ServedCritic
from focus.services.critic.config import (
    LearnerConfig,
    add_learner_arguments,
    learner_config,
)

#: The Ray actor name under which the driver publishes the critic's address.
CRITIC_ACTOR = "focus_critic"

#: The prefix of the critic's flags on Slime's command line.
PREFIX = "focus-critic-"

#: A colocated rank's share of its GPU bundle; Slime's colocated train actors take
#: 0.4 (``placement_group.py:155``) and rollout engines 0.2 (``engine_group.py:111``).
COLOCATED_GPU_SHARE = 0.2

PLACEMENTS = ("dedicated", "colocated", "external")


def critic_url() -> str:
    """The driver's critic's URL, from the Ray actor that publishes it."""
    import ray

    url = ray.get(ray.get_actor(CRITIC_ACTOR).address.remote())
    if url is None:
        raise RuntimeError("the FOCUS critic has not started")
    return str(url)


class SlimeCritic(ServedCritic):
    """The client a task module scores and steps with under the FOCUS driver,
    whatever the critic's placement. It finds the critic through Ray on first use,
    so it can be built at import."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("http://focus-critic", **kwargs)

    def _http(self) -> Any:
        if self._client is None:
            self._base_url = critic_url().rstrip("/")
        return super()._http()


class CriticHost(Protocol):
    """The driver's handle on the critic."""

    url: str

    def train(self) -> dict[str, Any]:
        """A critic sharing the actor's GPUs: train on the closed step now. A no-op
        (``{}``) for one that trains as each step closes."""
        ...

    def save(self) -> str:
        """Checkpoint after everything queued, as ``step_<trained step>``."""
        ...

    def stop(self) -> None: ...


class _Address:
    """A Ray actor publishing an external critic's URL under :data:`CRITIC_ACTOR`."""

    def __init__(self, url: str) -> None:
        self.url = url

    def address(self) -> str:
        return self.url


class ExternalCritic:
    """A critic server started on its own; the driver only publishes and saves it."""

    def __init__(self, url: str) -> None:
        import ray

        self.url = url.rstrip("/")
        self._actor = (
            ray.remote(_Address).options(name=CRITIC_ACTOR, num_cpus=0).remote(self.url)
        )
        ray.get(self._actor.address.remote())

    def train(self) -> dict[str, Any]:
        return {}

    def save(self) -> str:
        import httpx

        reply = httpx.post(f"{self.url}/save", json={"path": None}, timeout=None)
        reply.raise_for_status()
        return str(reply.json()["path"])

    def stop(self) -> None:
        import ray

        ray.kill(self._actor)


def add_critic_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The ``--focus-critic*`` flags, added to Slime's own parser."""
    group = parser.add_argument_group("FOCUS critic")
    group.add_argument(
        "--focus-critic",
        choices=PLACEMENTS,
        help="where the critic runs (default: no critic)",
    )
    group.add_argument(f"--{PREFIX}url", help="external: the critic server's URL")
    group.add_argument(f"--{PREFIX}num-nodes", type=int, help="dedicated (default 1)")
    group.add_argument(
        f"--{PREFIX}num-gpus-per-node", type=int, help="dedicated (default 1)"
    )
    group.add_argument(f"--{PREFIX}run-dir", help="checkpoints (hosted critics)")
    group.add_argument(f"--{PREFIX}port", type=int, help="hosted (default: any free)")
    group.add_argument(f"--{PREFIX}resume", help="checkpoint directory, or 'latest'")
    # A hosted critic needs a model; an external one has its own (checked below).
    return add_learner_arguments(parser, prefix=PREFIX, model_required=False)


def critic_config(args: Any) -> LearnerConfig:
    """A hosted critic's settings from ``--focus-critic-*``. A colocated critic
    always offloads between its turns."""
    colocated = args.focus_critic == "colocated"
    return learner_config(
        args, prefix=PREFIX, **({"offload": True} if colocated else {})
    )


#: Flags each placement takes beyond ``--focus-critic``; any other ``--focus-critic-*``
#: flag given is refused rather than silently ignored.
_PLACEMENT_FLAGS = {
    "external": {"url"},
    "dedicated": {"num_nodes", "num_gpus_per_node", "run_dir", "port", "resume"},
    "colocated": {"run_dir", "port", "resume"},
}


def _given(args: Any) -> set[str]:
    """The ``--focus-critic-*`` settings given on the command line, by name."""
    dest = PREFIX.replace("-", "_")
    return {
        name[len(dest) :]
        for name, value in vars(args).items()
        if name.startswith(dest) and value is not None
    }


def check_critic_args(args: Any) -> None:
    """Refuse a critic placement the run cannot host, and flags it would ignore."""
    placement = getattr(args, "focus_critic", None)
    given = _given(args)
    if placement is None:
        if given:
            raise ValueError("--focus-critic-* flags need --focus-critic PLACEMENT")
        return
    learner = {f.name for f in fields(LearnerConfig)}
    allowed = _PLACEMENT_FLAGS[placement] | (
        learner if placement != "external" else set()
    )
    if unused := sorted(given - allowed):
        flags = ", ".join(f"--{PREFIX}{name.replace('_', '-')}" for name in unused)
        raise ValueError(f"--focus-critic {placement} does not use {flags}")
    if placement == "external":
        if not args.focus_critic_url:
            raise ValueError("--focus-critic external needs --focus-critic-url")
        return
    if args.focus_critic_model is None or args.focus_critic_run_dir is None:
        raise ValueError(
            f"--focus-critic {placement} needs --focus-critic-model and "
            + "--focus-critic-run-dir"
        )
    if placement == "colocated" and getattr(args, "focus_async", False):
        raise ValueError(
            "a colocated critic trains in a turn after the actor's, which "
            + "1-step-async training does not have; use --focus-critic dedicated "
            + "or external"
        )
    if placement == "dedicated" and min(_dedicated_shape(args)) < 1:
        raise ValueError("a dedicated critic needs at least one node and one GPU")


def _dedicated_shape(args: Any) -> tuple[int, int]:
    nodes, gpus = args.focus_critic_num_nodes, args.focus_critic_num_gpus_per_node
    return (1 if nodes is None else nodes), (1 if gpus is None else gpus)


def _dedicated_placement(nodes: int, gpus_per_node: int) -> tuple[Any, list[int]]:
    """A placement group of ``nodes`` bundles of ``gpus_per_node`` GPUs, one bundle
    per node; and each rank's bundle, ranks filling node after node."""
    import ray
    from ray.util.placement_group import placement_group

    bundle = {"GPU": gpus_per_node, "CPU": gpus_per_node}
    group = placement_group(
        [dict(bundle) for _ in range(nodes)],
        strategy="STRICT_SPREAD" if nodes > 1 else "PACK",
    )
    ray.get(group.ready())
    return group, [b for b in range(nodes) for _ in range(gpus_per_node)]


def host_critic(args: Any, actor_placement: Any) -> CriticHost | None:
    """Start the critic ``--focus-critic`` asks for; ``None`` without one.

    ``actor_placement`` is Slime's ``(placement group, bundle indices, GPU ids)`` for
    the actor, which a colocated critic shares.
    """
    check_critic_args(args)
    placement = getattr(args, "focus_critic", None)
    if placement is None:
        return None
    if placement == "external":
        return ExternalCritic(args.focus_critic_url)

    from slime.ray.utils import add_default_ray_env_vars

    from focus.services.critic.ray_host import CriticGroup

    if placement == "colocated":
        group, bundles, _ = actor_placement
        world = args.actor_num_nodes * args.actor_num_gpus_per_node
        bundles, share, deferred = list(bundles[:world]), COLOCATED_GPU_SHARE, True
    else:
        group, bundles = _dedicated_placement(*_dedicated_shape(args))
        share, deferred = 1.0, False
    return CriticGroup(
        group,
        bundles,
        critic_config(args),
        run_dir=args.focus_critic_run_dir,
        gpus_per_rank=share,
        deferred=deferred,
        port=args.focus_critic_port or 0,
        resume=args.focus_critic_resume,
        name=CRITIC_ACTOR,
        env=add_default_ray_env_vars(),
    )


__all__ = [
    "CRITIC_ACTOR",
    "CriticHost",
    "ExternalCritic",
    "SlimeCritic",
    "add_critic_arguments",
    "check_critic_args",
    "critic_config",
    "host_critic",
]
