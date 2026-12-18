"""The critic hosted on Ray: one rank per GPU bundle, on any placement group.

``accelerate launch`` starts the critic as its own processes. A trainer that runs on
Ray instead places the ranks itself: :class:`CriticGroup` starts one
:class:`CriticWorker` (a Ray actor) per bundle of a placement group -- a whole GPU on
a group of the critic's own, which may span nodes, or a fraction of each GPU of the
trainer's group when the critic shares its GPUs. Rank 0 serves the critic's HTTP API
from a thread; the other ranks follow it, as under ``accelerate launch``.

The process-group environment mirrors a ``torchrun`` launch: rank 0 picks the master
address, every rank sets ``MASTER_ADDR``/``MASTER_PORT``/``WORLD_SIZE``/``RANK``, and
``LOCAL_RANK`` is the index of the GPU Ray assigned among those the process sees.
Workers see every GPU of their node (``RAY_EXPERIMENTAL_NOSET_*``) so ranks sharing
a node with other trainers address GPUs as those do.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from focus.services.critic.config import LearnerConfig

#: Ray leaves device visibility alone for actors given these (as Slime's are).
NOSET_VISIBLE_DEVICES = (
    "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
)


def free_port() -> int:
    """A TCP port free on this host."""
    with socket.socket() as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def _node_ip() -> str:
    try:
        import ray

        return str(ray.util.get_node_ip_address())
    except Exception:
        return socket.gethostbyname(socket.gethostname())


def _local_device() -> int:
    """The index, among the devices this process sees, of the GPU Ray assigned."""
    try:
        import ray

        gpu = str(ray.get_gpu_ids()[0])
    except Exception:  # outside Ray, or no GPU assigned
        return 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return int(gpu)
    devices = [d.strip() for d in visible.split(",")]
    return devices.index(gpu) if gpu in devices else 0


class CriticWorker:
    """One rank of the critic: a learner, plus the HTTP service on rank 0."""

    def __init__(
        self,
        world: int,
        rank: int,
        master_addr: str | None = None,
        master_port: int | None = None,
    ) -> None:
        if (master_addr is None) != (rank == 0):
            raise ValueError("rank 0 picks the master address; other ranks receive it")
        self.rank = rank
        self.master_addr = master_addr or _node_ip()
        self.master_port = master_port or free_port()
        os.environ.update(
            MASTER_ADDR=self.master_addr,
            MASTER_PORT=str(self.master_port),
            WORLD_SIZE=str(world),
            RANK=str(rank),
            LOCAL_RANK=str(_local_device()),
        )
        self.url: str | None = None
        self._service: Any = None
        self._server: Any = None
        self._thread: threading.Thread | None = None

    def master_address(self) -> tuple[str, int]:
        return self.master_addr, self.master_port

    def address(self) -> str | None:
        """Rank 0's URL once it serves; ``None`` before, and on other ranks."""
        return self.url

    def start(
        self,
        config: LearnerConfig,
        *,
        run_dir: str,
        port: int,
        deferred: bool,
        resume: str | None = None,
        save_interval: int | None = None,
    ) -> str | None:
        """Build the learner (a collective: call on every rank at once) and serve.

        A ``deferred`` service holds each closed step's targets until :meth:`train`
        (a critic sharing its GPUs); otherwise it trains as each step closes. Returns
        rank 0's URL once it answers, ``None`` on other ranks. ``port`` 0 picks a
        free one on rank 0's node.
        """
        from focus.services.critic.learner import CriticLearner
        from focus.services.critic.service import (
            CriticService,
            follow,
            load_checkpoint,
        )

        learner = CriticLearner(config)
        meta = None if resume is None else load_checkpoint(learner, run_dir, resume)
        if self.rank != 0:
            self._thread = threading.Thread(
                target=follow, args=(learner,), name="critic-follow", daemon=True
            )
            self._thread.start()
            return None

        import uvicorn

        from focus.services.critic.server import create_app

        port = port or free_port()
        self._service = CriticService(
            learner,
            run_dir=run_dir,
            save_interval=save_interval,
            meta=meta,
            deferred=deferred,
        )
        self._service.start()
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_app(self._service),
                host="0.0.0.0",
                port=port,
                log_level="warning",
            )
        )
        self._thread = threading.Thread(
            target=self._server.run, name="critic-http", daemon=True
        )
        self._thread.start()
        while not self._server.started:
            if not self._thread.is_alive():
                raise RuntimeError(f"the critic server could not start on port {port}")
            time.sleep(0.05)
        self.url = f"http://{_node_ip()}:{port}"
        return self.url

    def train(self) -> dict[str, Any]:
        """Rank 0 of a deferred critic: train on the closed step's targets."""
        return dict(self._service.train().result())

    def save(self) -> str:
        """Rank 0: checkpoint as ``step_<trained step>`` once queued work has run."""
        return str(self._service.save().result())

    def stop(self) -> None:
        """Rank 0: stop serving, finish queued work, and release the other ranks."""
        if self._server is not None:
            self._server.should_exit = True
            if self._thread is not None:
                self._thread.join()
            self._service.stop()


class CriticGroup:
    """The critic's ranks as Ray actors, one per bundle of ``placement_group``.

    ``bundles`` lists the bundle indices in rank order (Slime orders its groups by
    node, then GPU). ``gpus_per_rank`` is each rank's share of its bundle's GPU: 1 on
    a group of the critic's own, a fraction beside a trainer sharing the GPUs.
    ``name`` registers rank 0 under that Ray actor name, which rollout processes look
    up for the critic's address.
    """

    def __init__(
        self,
        placement_group: Any,
        bundles: Sequence[int],
        config: LearnerConfig,
        *,
        run_dir: str,
        gpus_per_rank: float = 1.0,
        deferred: bool = False,
        port: int = 0,
        resume: str | None = None,
        save_interval: int | None = None,
        name: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        if not bundles:
            raise ValueError("the critic needs at least one GPU bundle")
        self.deferred = deferred
        env_vars = {**dict.fromkeys(NOSET_VISIBLE_DEVICES, "1"), **(env or {})}
        remote = ray.remote(CriticWorker)
        self.workers: list[Any] = []
        master: tuple[Any, Any] = (None, None)
        for rank, bundle in enumerate(bundles):
            options: dict[str, Any] = {
                "num_cpus": gpus_per_rank,
                "num_gpus": gpus_per_rank,
                "scheduling_strategy": PlacementGroupSchedulingStrategy(
                    placement_group=placement_group,
                    placement_group_bundle_index=bundle,
                ),
                "runtime_env": {"env_vars": env_vars},
            }
            if rank == 0 and name is not None:
                options["name"] = name
            worker = remote.options(**options).remote(len(bundles), rank, *master)
            if rank == 0:
                master = tuple(ray.get(worker.master_address.remote()))
            self.workers.append(worker)
        urls = ray.get(
            [
                worker.start.remote(
                    config,
                    run_dir=run_dir,
                    port=port,
                    deferred=deferred,
                    resume=resume,
                    save_interval=save_interval,
                )
                for worker in self.workers
            ]
        )
        self.url: str = urls[0]

    def _rank0(self, method: str) -> Any:
        import ray

        return ray.get(getattr(self.workers[0], method).remote())

    def train(self) -> dict[str, Any]:
        """Train a deferred critic on the closed step; ``{}`` when not deferred."""
        return dict(self._rank0("train")) if self.deferred else {}

    def save(self) -> str:
        return str(self._rank0("save"))

    def stop(self) -> None:
        self._rank0("stop")


__all__ = ["CriticGroup", "CriticWorker", "free_port"]
