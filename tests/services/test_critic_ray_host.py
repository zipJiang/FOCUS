"""The critic hosted on Ray: deferred training, offload, and the worker that hosts a
rank. Ray is a stand-in; the worker, service, and HTTP API are real."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("fastapi")

from focus.services.critic import ServedCritic, ray_host  # noqa: E402
from focus.services.critic.ray_host import CriticWorker  # noqa: E402
from focus.services.critic.service import CriticService, StepConflict  # noqa: E402
from tests.services.test_critic_service import (  # noqa: E402
    CONTEXTS,
    TARGETS,
    _predict,
    _train,
    tiny_learner,
)


def test_a_deferred_service_trains_only_when_told(tmp_path: Path) -> None:
    service = CriticService(tiny_learner(), run_dir=tmp_path, deferred=True)
    service.start()
    try:
        service.begin_step(0).result()
        service.end_step(0, CONTEXTS, TARGETS)
        assert service.status()["pending_step"] == 0
        with pytest.raises(StepConflict, match="pending"):
            service.begin_step(1)
        metrics = service.train().result()
        assert metrics["records"] == 4.0
        assert service.status()["pending_step"] is None
        assert service.begin_step(1).result() == "v1"
        assert service.train().result() == {}  # nothing pending
    finally:
        service.stop()


def test_offloading_the_optimizer_changes_nothing_it_trains() -> None:
    kept, offloaded = tiny_learner(), tiny_learner(offload=True)
    for step in range(3):
        _train(kept, CONTEXTS, TARGETS)
        _train(offloaded, CONTEXTS, TARGETS)
        del step
    state = next(iter(offloaded.optimizer.state.values()))
    assert all(v.device.type == "cpu" for v in state.values() if torch.is_tensor(v))
    assert _predict(offloaded, CONTEXTS) == pytest.approx(_predict(kept, CONTEXTS))


@pytest.mark.parametrize("deferred", [True, False])
def test_a_worker_serves_the_critic_over_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    from focus.services.critic import learner

    monkeypatch.setattr(learner, "CriticLearner", lambda config: tiny_learner())
    worker = CriticWorker(world=1, rank=0)
    assert worker.address() is None
    url = worker.start(
        tiny_learner().config, run_dir=str(tmp_path), port=0, deferred=deferred
    )
    assert url is not None
    assert worker.address() == url

    async def call(method: str, *args: object) -> object:
        critic = ServedCritic(url)
        try:
            return await getattr(critic, method)(*args)
        finally:
            await critic.aclose()

    records = [
        {"context": c, "target": t} for c, t in zip(CONTEXTS, TARGETS, strict=True)
    ]
    try:
        assert asyncio.run(call("begin_step", 0)) == "v0"
        assert asyncio.run(call("predict", ["alpha"])) == [0.5]
        asyncio.run(call("end_step", 0, records))
        if deferred:  # held until the host's turn, through Ray
            status = asyncio.run(call("status"))
            assert isinstance(status, dict)
            assert status["pending_step"] == 0
            assert worker.train()["records"] == 4.0
        else:  # trained as the step closed
            assert worker.train() == {}
        assert asyncio.run(call("begin_step", 1)) == "v1"
        assert Path(worker.save()).name == "step_000000"
    finally:
        worker.stop()


def test_ranks_other_than_0_receive_the_master_address() -> None:
    with pytest.raises(ValueError, match="rank 0 picks"):
        CriticWorker(world=2, rank=1)
    with pytest.raises(ValueError, match="rank 0 picks"):
        CriticWorker(world=2, rank=0, master_addr="10.0.0.1", master_port=1)


@pytest.mark.parametrize(
    ("assigned", "visible", "device"),
    [
        ("3", "0,1,2,3", 3),  # a node's GPUs all visible: the physical index
        ("6", "4,5,6,7", 2),  # Ray started on GPUs 4-7
        ("3", None, 3),
        ("3", "3", 0),  # Ray narrowed visibility to the assigned GPU
    ],
)
def test_each_rank_uses_the_gpu_ray_assigned(
    monkeypatch: pytest.MonkeyPatch, assigned: str, visible: str | None, device: int
) -> None:
    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(get_gpu_ids=lambda: [assigned])
    )
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert ray_host._local_device() == device
