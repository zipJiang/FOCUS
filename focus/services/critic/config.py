"""The critic learner's settings, and their command-line flags (no torch needed)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from typing import Any, Literal


@dataclass(frozen=True)
class LearnerConfig:
    """How the critic is built and trained."""

    model: str
    loss: Literal["bce", "mse"] = "bce"
    max_length: int = 32768
    max_tokens_per_microbatch: int = 32768
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    max_grad_norm: float | None = 1.0
    optimizer_steps_per_step: int = 1
    seed: int = 0
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False
    #: Keep the optimizer's state in CPU memory between training steps, and return
    #: cached GPU memory after each step -- for a critic sharing its GPUs.
    offload: bool = False
    #: Shard the critic with FSDP2 across its ranks. ``False`` leaves the layout to
    #: the launcher: ``accelerate launch --config_file``, or, for ranks a host starts
    #: itself (Ray), data-parallel replicas -- each rank holding the whole model.
    fsdp: bool = False
    #: ``"bf16"`` computes in bfloat16 over float32 master weights; ``None`` leaves it
    #: to the launcher.
    mixed_precision: Literal["no", "bf16"] | None = None

    def __post_init__(self) -> None:
        if self.loss not in ("bce", "mse"):
            raise ValueError(f"loss must be 'bce' or 'mse', not {self.loss!r}")
        if self.max_length < 1 or self.max_tokens_per_microbatch < self.max_length:
            raise ValueError(
                "max_tokens_per_microbatch must hold one max_length context"
            )
        if self.optimizer_steps_per_step < 1:
            raise ValueError("optimizer_steps_per_step must be positive")
        if self.mixed_precision not in (None, "no", "bf16"):
            raise ValueError("mixed_precision must be 'no' or 'bf16'")


def add_learner_arguments(
    parser: argparse.ArgumentParser, *, prefix: str = "", model_required: bool = True
) -> argparse.ArgumentParser:
    """:class:`LearnerConfig`'s settings as ``--{prefix}<setting>`` flags; read them
    back with :func:`learner_config`. Unset flags keep the config's defaults.
    ``model_required=False`` leaves checking ``--{prefix}model`` to the caller."""
    flag = f"--{prefix}"
    group = parser.add_argument_group(
        "critic learner (unset: LearnerConfig's defaults)"
    )
    group.add_argument(
        f"{flag}model", required=model_required, help="backbone checkpoint"
    )
    group.add_argument(f"{flag}loss", choices=["bce", "mse"])
    group.add_argument(f"{flag}learning-rate", type=float)
    group.add_argument(f"{flag}weight-decay", type=float)
    group.add_argument(f"{flag}max-grad-norm", type=float, help="0 disables clipping")
    group.add_argument(
        f"{flag}optimizer-steps-per-step",
        type=int,
        help="optimizer steps the critic takes on each training step's records",
    )
    group.add_argument(f"{flag}max-length", type=int)
    group.add_argument(f"{flag}max-tokens-per-microbatch", type=int)
    group.add_argument(f"{flag}seed", type=int)
    group.add_argument(
        f"{flag}no-gradient-checkpointing",
        dest=f"{_dest(prefix)}gradient_checkpointing",
        action="store_const",
        const=False,
    )
    group.add_argument(f"{flag}trust-remote-code", action="store_const", const=True)
    group.add_argument(
        f"{flag}fsdp",
        action="store_const",
        const=True,
        help="shard with FSDP2 (otherwise the launcher's configuration decides)",
    )
    group.add_argument(f"{flag}mixed-precision", choices=["no", "bf16"])
    return parser


def learner_config(
    args: argparse.Namespace, *, prefix: str = "", **overrides: Any
) -> LearnerConfig:
    """The :class:`LearnerConfig` of :func:`add_learner_arguments`' flags."""
    settings = {
        f.name: value
        for f in fields(LearnerConfig)
        if (value := getattr(args, _dest(prefix) + f.name, None)) is not None
    }
    if settings.get("max_grad_norm") == 0:
        settings["max_grad_norm"] = None
    return LearnerConfig(**{**settings, **overrides})


def _dest(prefix: str) -> str:
    return prefix.replace("-", "_")


__all__ = ["LearnerConfig", "add_learner_arguments", "learner_config"]
