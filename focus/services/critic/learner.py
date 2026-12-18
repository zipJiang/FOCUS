"""The critic learner: a scalar value head on a text backbone, trained with Accelerate.

:class:`ValueModel` reads a checkpoint context and scores its last token. With the
default ``bce`` loss the score is a logit and the prediction its sigmoid -- a success
probability, trained toward branch-mean returns in ``[0, 1]``; ``mse`` regresses the
raw score instead.

:class:`CriticLearner` runs on every rank of an ``accelerate launch`` (FSDP2, DDP, or
one process) and works on token ids, which rank 0 encodes once (:meth:`encode`) and
hands to every rank. Each rank takes its share of the inputs; since every rank sees
every length, each computes how many micro-batches the busiest rank has and pads its
own to match with inputs that contribute nothing, so all ranks enter the same
collectives without a round trip.

Training loss, exactly: one optimizer step on a minibatch ``B`` minimizes the mean
``sum_{i in B} loss_i / |B|``. Each rank scales its share by the world size because
data-parallel gradient reduction averages over ranks.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from focus.services.critic.config import LearnerConfig


def _hidden_size(config: Any) -> int:
    size = getattr(config, "hidden_size", None)
    if size is None and hasattr(config, "text_config"):
        size = config.text_config.hidden_size
    if size is None:
        raise ValueError("Cannot find the backbone's hidden size")
    return int(size)


class ValueModel(nn.Module):
    """A text backbone with a scalar head on the last context token.

    The head is zero-initialized, so an untrained critic predicts ``sigmoid(0) = 0.5``
    (``bce``) or ``0`` (``mse``) everywhere. It runs in float32 under any precision
    policy.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(_hidden_size(backbone.config), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # FSDP2 auto-wrap reads the transformer layer classes from here.
        self._no_split_modules = getattr(backbone, "_no_split_modules", None)

    @classmethod
    def from_pretrained(
        cls, name: str, *, trust_remote_code: bool = False
    ) -> ValueModel:
        """The backbone of ``name`` in float32, without its language-model head."""
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(
            name, dtype=torch.float32, trust_remote_code=trust_remote_code
        )
        # Multimodal checkpoints wrap the text model; the critic reads text only.
        backbone = getattr(backbone, "language_model", backbone)
        return cls(backbone)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        last = attention_mask.sum(dim=-1) - 1  # right padding
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        # In float32 whatever the precision policy: FSDP2's mixed precision hands the
        # head bfloat16 parameters, which are upcast here rather than rounding the
        # value to bfloat16.
        weight, bias = self.head.weight.float(), self.head.bias.float()
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            scores = F.linear(hidden[rows, last].float(), weight, bias)
        # A copy, not a view: FSDP2 skips its backward hook on views modified in place.
        return scores.squeeze(-1).clone()


type TokenIds = Any  # one context's ids: a 1-D int32 numpy array


def _accelerator_settings(config: LearnerConfig) -> dict[str, Any]:
    """Accelerate's settings that ``config`` fixes; the launcher sets the rest."""
    settings: dict[str, Any] = {}
    if config.mixed_precision is not None:
        settings["mixed_precision"] = config.mixed_precision
    if config.fsdp:
        from accelerate.utils import FullyShardedDataParallelPlugin

        # Wraps the backbone's transformer layers (ValueModel._no_split_modules).
        settings["fsdp_plugin"] = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            auto_wrap_policy="transformer_based_wrap",
            reshard_after_forward=True,
            state_dict_type="SHARDED_STATE_DICT",
            cpu_ram_efficient_loading=False,
        )
    return settings


class CriticLearner:
    """Predict and train a :class:`ValueModel` on every rank of one launch."""

    def __init__(
        self,
        config: LearnerConfig,
        *,
        accelerator: Any = None,
        model: ValueModel | None = None,
        tokenizer: Any = None,
    ) -> None:
        from accelerate import Accelerator

        self.config = config
        self.accelerator = accelerator or Accelerator(**_accelerator_settings(config))
        torch.manual_seed(config.seed)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                config.model, trust_remote_code=config.trust_remote_code
            )
        self.tokenizer = tokenizer
        if model is None:
            model = ValueModel.from_pretrained(
                config.model, trust_remote_code=config.trust_remote_code
            )
        enable = getattr(model.backbone, "gradient_checkpointing_enable", None)
        if config.gradient_checkpointing and callable(enable):
            enable()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        self.model, self.optimizer = self.accelerator.prepare(model, optimizer)
        #: The CPU channel rank 0 sends operations on, keeping idle followers off
        #: their GPUs (``None`` in one process).
        self.control: Any = None
        if self.world > 1:
            import torch.distributed as dist

            self.control = dist.new_group(backend="gloo")
        #: Optimizer steps taken, over the learner's whole life (restored on load).
        self.updates = 0
        self._pad_id = getattr(tokenizer, "pad_token_id", None) or 0

    @property
    def rank(self) -> int:
        return int(self.accelerator.process_index)

    @property
    def world(self) -> int:
        return int(self.accelerator.num_processes)

    # -- inputs --------------------------------------------------------------------

    def encode(self, contexts: Sequence[str]) -> list[TokenIds]:
        """Token ids of each context; refuses an empty one or one over max_length."""
        import numpy as np

        rows = self.tokenizer(list(contexts), add_special_tokens=False)["input_ids"]
        ids = [np.asarray(row, dtype=np.int32) for row in rows]
        for i, row in enumerate(ids):
            if not len(row):
                raise ValueError(f"context {i} is empty")
            if len(row) > self.config.max_length:
                raise ValueError(
                    f"context {i} has {len(row)} tokens; the critic accepts "
                    + f"{self.config.max_length}"
                )
        return ids

    def _microbatches(
        self, indices: Sequence[int], lengths: list[int]
    ) -> list[list[int]]:
        """Pack ``indices`` into micro-batches within the padded-token budget."""
        budget = self.config.max_tokens_per_microbatch
        batches: list[list[int]] = []
        current: list[int] = []
        longest = 0
        for i in sorted(indices, key=lambda j: -lengths[j]):
            grown = max(longest, lengths[i])
            if current and grown * (len(current) + 1) > budget:
                batches.append(current)
                current, grown = [], lengths[i]
            current.append(i)
            longest = grown
        if current:
            batches.append(current)
        return batches

    def _share(self, indices: list[int], lengths: list[int]) -> list[list[int] | None]:
        """This rank's micro-batches of ``indices``, padded with ``None`` to as many as
        the busiest rank has -- computed locally, since every rank sees every length."""
        plans = [
            self._microbatches(indices[r :: self.world], lengths)
            for r in range(self.world)
        ]
        mine = plans[self.rank]
        return [*mine, *([None] * (max(map(len, plans)) - len(mine)))]

    def _tensors(
        self, ids: list[TokenIds], batch: list[int] | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [ids[i] for i in batch] if batch is not None else None
        width = max(len(r) for r in rows) if rows else 1
        count = len(rows) if rows else 1
        input_ids = torch.full((count, width), self._pad_id, dtype=torch.long)
        mask = torch.zeros((count, width), dtype=torch.long)
        if rows is None:
            mask[0, 0] = 1  # a one-token pad input
        else:
            for j, row in enumerate(rows):
                input_ids[j, : len(row)] = torch.from_numpy(row)
                mask[j, : len(row)] = 1
        device = self.accelerator.device
        return input_ids.to(device), mask.to(device)

    def _value(self, scores: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(scores) if self.config.loss == "bce" else scores

    # -- prediction ----------------------------------------------------------------

    @torch.no_grad()
    def predict(self, ids: list[TokenIds]) -> list[float]:
        """One value per context, in order; every rank returns the full list."""
        lengths = [len(row) for row in ids]
        self.model.eval()
        found: list[tuple[int, float]] = []
        for batch in self._share(list(range(len(ids))), lengths):
            input_ids, mask = self._tensors(ids, batch)
            with self.accelerator.autocast():
                values = self._value(self.model(input_ids, mask)).float().tolist()
            if batch is not None:
                found.extend(zip(batch, values, strict=True))
        if self.world > 1:
            from accelerate.utils import gather_object

            found = gather_object(found)
        result = dict(found)
        return [float(result[i]) for i in range(len(ids))]

    # -- training ------------------------------------------------------------------

    def _optimizer_to(self, device: torch.device) -> None:
        """Move the optimizer's state tensors; a no-op before its first step."""
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device, non_blocking=True)

    def bind_thread(self) -> None:
        """Make this rank's GPU the current device of the calling thread.

        The current CUDA device is per thread, and Accelerate selects it only on the
        thread that built the learner; a thread that runs the learner's collectives
        must select it too, or they run on GPU 0.
        """
        device = self.accelerator.device
        if device.type == "cuda" and device.index is not None:  # one process: no index
            torch.cuda.set_device(device)

    def release(self) -> None:
        """Return cached GPU memory to the device when the critic shares its GPUs."""
        if self.config.offload and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def check_targets(self, targets: Sequence[float]) -> None:
        """Refuse a target the loss cannot train toward."""
        for target in targets:
            if not math.isfinite(target):
                raise ValueError(f"invalid critic target {target}")
            if self.config.loss == "bce" and not 0.0 <= target <= 1.0:
                raise ValueError(f"bce targets lie in [0, 1]; got {target}")

    def _losses(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.config.loss == "bce":
            return nn.functional.binary_cross_entropy_with_logits(
                scores, targets, reduction="none"
            )
        return (scores - targets) ** 2

    def train(
        self, ids: list[TokenIds], targets: Sequence[float], *, step: int
    ) -> dict[str, float]:
        """Take ``optimizer_steps_per_step`` optimizer steps on ``(ids, targets)``.

        The records are shuffled by ``(seed, step)`` -- identically on every rank --
        and split into that many minibatches. Returns the loss and absolute error
        measured on the forward passes, before each minibatch's update.
        """
        if not ids or len(ids) != len(targets):
            raise ValueError(f"{len(ids)} contexts for {len(targets)} critic targets")
        self.check_targets(targets)
        lengths = [len(row) for row in ids]
        order = list(range(len(ids)))
        random.Random(f"{self.config.seed}:{step}").shuffle(order)
        steps = min(self.config.optimizer_steps_per_step, len(order))
        minibatches = [order[k::steps] for k in range(steps)]

        device = self.accelerator.device
        totals = torch.zeros(3, dtype=torch.float64, device=device)  # loss, |err|, n
        grad_norms: list[float] = []
        self.model.train()
        self._optimizer_to(device)
        for minibatch in minibatches:
            for batch in self._share(minibatch, lengths):
                input_ids, mask = self._tensors(ids, batch)
                with self.accelerator.autocast():
                    scores = self.model(input_ids, mask).float()
                if batch is None:
                    loss = scores.sum() * 0.0  # keeps every rank in the collectives
                else:
                    wanted = torch.tensor([targets[i] for i in batch], device=device)
                    losses = self._losses(scores, wanted)
                    # Gradient reduction averages over ranks; scaling by the world
                    # size makes the step's gradient that of the minibatch mean.
                    loss = losses.sum() / len(minibatch) * self.world
                    with torch.no_grad():
                        errors = (self._value(scores) - wanted).abs()
                        totals += torch.stack(
                            [losses.sum(), errors.sum(), losses.new_tensor(len(batch))]
                        ).double()
                self.accelerator.backward(loss)
            if self.config.max_grad_norm is not None:
                norm = self.accelerator.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                grad_norms.append(float(norm))
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.updates += 1
        if self.config.offload:
            self._optimizer_to(torch.device("cpu"))
        loss_sum, error_sum, n = self.accelerator.reduce(
            totals, reduction="sum"
        ).tolist()
        metrics = {
            "loss": loss_sum / n,
            "abs_error": error_sum / n,
            "records": n,
            "optimizer_steps": float(len(minibatches)),
        }
        if grad_norms:
            metrics["grad_norm"] = sum(grad_norms) / len(grad_norms)
        return metrics

    # -- checkpoints ---------------------------------------------------------------

    def save(self, directory: str | Path, meta: dict[str, Any]) -> None:
        """Save model, optimizer, and RNG state (all ranks) plus ``meta`` (rank 0)."""
        directory = Path(directory)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(directory / "state"))
        if self.accelerator.is_main_process:
            record = {
                **meta,
                "updates": self.updates,
                "config": {**asdict(self.config), "betas": list(self.config.betas)},
            }
            (directory / "meta.json").write_text(json.dumps(record, indent=2) + "\n")
            if hasattr(self.tokenizer, "save_pretrained"):
                self.tokenizer.save_pretrained(str(directory / "tokenizer"))
        self.accelerator.wait_for_everyone()

    def load(self, directory: str | Path) -> dict[str, Any]:
        """Restore a :meth:`save`; return its ``meta``."""
        directory = Path(directory)
        self.accelerator.load_state(str(directory / "state"))
        meta: dict[str, Any] = json.loads((directory / "meta.json").read_text())
        self.updates = int(meta["updates"])
        return meta


__all__ = ["CriticLearner", "LearnerConfig", "TokenIds", "ValueModel"]
