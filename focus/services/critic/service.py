"""The critic server's step protocol and its coordination of ranks.

A training run talks to the critic in steps:

1. ``begin_step(s)`` opens step ``s`` and returns the critic version that scores it.
   It waits for any training still queued, so step ``s`` is scored by the critic
   trained on step ``s - 1``.
2. ``predict(contexts)`` scores checkpoints. Training is queued only when a step
   closes, so every prediction made while ``s`` is open is scored by the same critic.
   Once the protocol has begun, a prediction while no step is open is refused.
3. ``end_step(s, contexts, targets)`` closes step ``s`` and holds its critic
   targets for ``train()``, which it calls at once -- so the actor's own update
   overlaps the critic's -- unless the service is *deferred*: one sharing its GPUs
   with the trainer, which calls ``train()`` once they are free. The next step cannot
   begin before.

Once the critic has trained, steps must be consecutive: a run resumed at a step the
critic's checkpoint does not precede is refused rather than silently continued.
Repeating ``begin_step(s)`` or ``end_step(s)`` -- a retried request -- is harmless.

Rank 0 tokenizes each request as it arrives, off the worker, and keeps the open
step's token ids so its training reuses them. One worker executes operations in
order; each operation that needs the model is broadcast first, so every rank runs the
same collectives in the same order. Queued predictions are merged into one pass.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from focus.services.critic.learner import CriticLearner, TokenIds

logger = logging.getLogger(__name__)


class StepConflict(RuntimeError):
    """A request out of step with the critic: no step open, or steps out of order."""


@dataclass
class _Op:
    kind: str
    payload: Any = None
    future: Future[Any] = field(default_factory=Future)


def _execute(learner: CriticLearner, kind: str, payload: Any) -> Any:
    """Run one model operation on this rank; every rank runs it with the same input.
    Cached GPU memory is returned once per step -- after training, a save, or a
    deferred step's close -- not after each prediction."""
    if kind == "predict":
        return learner.predict(payload)
    try:
        if kind == "train":
            step, ids, targets = payload
            return learner.train(ids, targets, step=step)
        if kind == "save":
            directory, meta = payload
            learner.save(directory, meta)
        elif kind != "release":
            raise ValueError(f"unknown critic operation {kind!r}")
        return None
    finally:
        learner.release()


def _broadcast(learner: CriticLearner, message: Any) -> Any:
    if learner.world == 1:
        return message
    import torch.distributed as dist

    box = [message]
    dist.broadcast_object_list(box, src=0, group=learner.control)
    return box[0]


def load_checkpoint(
    learner: CriticLearner, run_dir: str | Path, resume: str
) -> dict[str, Any]:
    """Restore ``resume`` -- a checkpoint directory, or ``latest``: the last one
    :class:`CriticService` saved in ``run_dir`` -- and return its meta."""
    path = Path(resume)
    if resume == "latest":
        path = Path((Path(run_dir) / "latest").read_text().strip())
    return learner.load(path)


def follow(learner: CriticLearner) -> None:
    """Ranks other than 0: execute rank 0's operations until it stops."""
    learner.bind_thread()
    while True:
        kind, payload = _broadcast(learner, None)
        if kind == "stop":
            return
        try:
            _execute(learner, kind, payload)
        except Exception:  # rank 0 reports the same failure
            logger.exception(
                "critic operation %s failed on rank %d", kind, learner.rank
            )


class CriticService:
    """Rank 0's front for the critic: the step protocol and one ordered worker."""

    def __init__(
        self,
        learner: CriticLearner,
        *,
        run_dir: str | Path,
        save_interval: int | None = None,
        meta: dict[str, Any] | None = None,
        deferred: bool = False,
    ) -> None:
        if learner.rank != 0:
            raise ValueError("CriticService runs on rank 0; other ranks call follow()")
        if save_interval is not None and save_interval < 1:
            raise ValueError("save_interval must be positive")
        self.learner = learner
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval = save_interval
        self.deferred = deferred
        #: The closed step whose critic training waits for ``train()``.
        self._pending: tuple[int, list[TokenIds], list[float]] | None = None
        trained = (meta or {}).get("trained_step")
        self._lock = threading.Lock()
        self._ready = threading.Condition(self._lock)
        self._tokenizing = threading.Lock()  # one tokenizer, used from many threads
        self._queue: deque[_Op] = deque()
        #: The last step begun, the last step ended, and the last one trained.
        self._begun: int | None = trained
        self._ended: int | None = trained
        self._trained: int | None = trained
        self._steps_trained = int((meta or {}).get("steps_trained", 0))
        self._version = f"v{learner.updates}"
        self._error: str | None = None
        self._metrics: dict[str, float] = {}
        #: The open step's token ids by context, filled by predictions.
        self._ids: dict[str, TokenIds] = {}
        #: Why the worker thread ended, if it ended other than by ``stop()``.
        self._stopped: str | None = None
        self._worker = threading.Thread(target=self._run, name="critic", daemon=True)

    # -- the protocol --------------------------------------------------------------
    # Rank 0's HTTP handlers call these from worker threads: they tokenize.

    def begin_step(self, step: int) -> Future[str]:
        """Open step ``step``; the future holds its version once queued training ran."""
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"critic training failed: {self._error}")
            if self._pending is not None:
                raise StepConflict(
                    f"step {self._pending[0]}'s critic training is pending; "
                    + "call train() first"
                )
            if step != self._begun:
                if self._ended is not None and step != self._ended + 1:
                    raise StepConflict(
                        f"step {step} does not follow the critic's step "
                        + f"{self._ended}; resume the critic from the checkpoint "
                        + "before this step"
                    )
                self._ids.clear()
            self._begun = step
        return self._submit(_Op("barrier"))

    def predict(self, contexts: Sequence[str]) -> Future[Any]:
        """``(version, values)`` for ``contexts``."""
        with self._lock:
            if self._begun is not None and self._begun == self._ended:
                raise StepConflict(
                    f"no step is open (step {self._ended} has ended); call begin_step"
                )
        ids = self._encode(contexts)
        if not ids:
            done: Future[Any] = Future()
            done.set_result((self._current_version(), []))
            return done
        return self._submit(_Op("predict", ids))

    def end_step(
        self, step: int, contexts: Sequence[str], targets: Sequence[float]
    ) -> dict[str, Any]:
        """Close step ``step`` and hold its targets for :meth:`train`, which runs at
        once unless the service is deferred; return without waiting for it."""
        with self._lock:
            if step == self._ended:
                return {"step": step, "accepted": 0, "duplicate": True}
            if step != self._begun:
                raise StepConflict(f"end_step({step}) without begin_step({step})")
        if len(contexts) != len(targets):
            raise ValueError(f"{len(contexts)} contexts for {len(targets)} targets")
        self.learner.check_targets(targets)
        ids = self._encode(contexts)  # mostly the step's own predictions, cached
        with self._lock:
            self._ended = step
            self._ids.clear()
            if contexts:
                self._pending = (step, ids, list(targets))
            else:
                self._trained = step
        if self.deferred:
            self._submit(_Op("release"))  # the trainer takes the GPUs next
        else:
            self.train()
        return {"step": step, "accepted": len(contexts), "duplicate": False}

    def train(self) -> Future[Any]:
        """Train on the closed step's targets. The future holds the training
        metrics, or ``{}`` when nothing is pending."""
        with self._lock:
            work, self._pending = self._pending, None
        if work is None:
            done: Future[Any] = Future()
            done.set_result({})
            return done
        return self._submit(_Op("train", work))

    def save(self, directory: str | Path | None = None) -> Future[str]:
        """Checkpoint the critic once everything queued before has run."""
        return self._submit(_Op("save", Path(directory) if directory else None))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": self._version,
                "begun_step": self._begun,
                "ended_step": self._ended,
                "trained_step": self._trained,
                "pending_step": None if self._pending is None else self._pending[0],
                "steps_trained": self._steps_trained,
                "queued": len(self._queue),
                "error": self._error or self._stopped,
                "metrics": dict(self._metrics),
                "world_size": self.learner.world,
            }

    def _encode(self, contexts: Sequence[str]) -> list[TokenIds]:
        with self._lock:
            known = {c: self._ids[c] for c in contexts if c in self._ids}
        missing = list(dict.fromkeys(c for c in contexts if c not in known))
        if missing:
            with self._tokenizing:
                fresh = dict(zip(missing, self.learner.encode(missing), strict=True))
            known.update(fresh)
            with self._lock:
                self._ids.update(fresh)
        return [known[c] for c in contexts]

    # -- the worker ----------------------------------------------------------------

    def start(self) -> None:
        self._worker.start()

    def stop(self) -> None:
        """Finish what is queued, then release the other ranks."""
        if self._stopped is None:
            self._submit(_Op("stop")).result()
        self._worker.join()

    def _current_version(self) -> str:
        with self._lock:
            return self._version

    def _submit(self, op: _Op) -> Future[Any]:
        with self._ready:
            if self._stopped is not None:
                raise RuntimeError(f"the critic worker has stopped: {self._stopped}")
            self._queue.append(op)
            self._ready.notify()
        return op.future

    def _next(self) -> list[_Op]:
        """The next operation, or the run of predictions queued behind it."""
        with self._ready:
            while not self._queue:
                self._ready.wait()
            ops = [self._queue.popleft()]
            while (
                ops[0].kind == "predict"
                and self._queue
                and self._queue[0].kind == "predict"
            ):
                ops.append(self._queue.popleft())
            return ops

    def _everywhere(self, kind: str, payload: Any) -> Any:
        _broadcast(self.learner, (kind, payload))
        return _execute(self.learner, kind, payload)

    def _run(self) -> None:
        try:
            self.learner.bind_thread()
            self._serve()
        except BaseException as exc:
            # Fail what is queued and refuse new work rather than leave it waiting.
            logger.exception("the critic worker stopped")
            with self._ready:
                self._stopped = repr(exc)
                queued, self._queue = list(self._queue), deque()
            for op in queued:
                if not op.future.done():
                    op.future.set_exception(RuntimeError(self._stopped))

    def _serve(self) -> None:
        while True:
            ops = self._next()
            op = ops[0]
            try:
                if op.kind == "stop":
                    _broadcast(self.learner, ("stop", None))
                    op.future.set_result(None)
                    return
                if op.kind == "barrier":
                    op.future.set_result(self._current_version())
                elif op.kind == "predict":
                    self._predict(ops)
                elif op.kind == "train":
                    op.future.set_result(self._train(*op.payload))
                elif op.kind == "release":
                    op.future.set_result(self._everywhere("release", None))
                else:
                    op.future.set_result(self._save(op.payload))
            except Exception as exc:
                logger.exception("critic operation %s failed", op.kind)
                for each in ops:
                    if not each.future.done():
                        each.future.set_exception(exc)

    def _predict(self, ops: list[_Op]) -> None:
        version = self._current_version()
        values = self._everywhere("predict", [row for op in ops for row in op.payload])
        start = 0
        for op in ops:
            op.future.set_result((version, values[start : start + len(op.payload)]))
            start += len(op.payload)

    def _train(self, step: int, ids: list[TokenIds], targets: list[float]) -> Any:
        try:
            metrics = self._everywhere("train", (step, ids, targets))
        except Exception as exc:
            with self._lock:
                self._error = f"step {step}: {exc!r}"
            raise
        with self._lock:
            self._trained = step
            self._steps_trained += 1
            self._version = f"v{self.learner.updates}"
            self._metrics = {**metrics, "step": float(step)}
            interval = self.save_interval
            due = interval is not None and self._steps_trained % interval == 0
        logger.info("critic trained on step %d: %s", step, metrics)
        if due:
            self._save(None)
        return metrics

    def _save(self, directory: Path | None) -> str:
        with self._lock:
            step = self._trained
            meta = {"trained_step": step, "steps_trained": self._steps_trained}
        if directory is None:
            directory = self.run_dir / ("init" if step is None else f"step_{step:06d}")
        self._everywhere("save", (directory, meta))
        (self.run_dir / "latest").write_text(f"{directory}\n")
        return str(directory)


__all__ = ["CriticService", "StepConflict", "follow", "load_checkpoint"]
