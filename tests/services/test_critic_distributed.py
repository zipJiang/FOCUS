"""The critic learner on two data-parallel ranks equals the learner on one.

Two CPU processes (gloo) run the same predictions and training step as one process.
Records are sharded across ranks, ranks with fewer micro-batches run padding ones,
and each rank's loss is scaled by the world size because gradient reduction averages
over ranks -- so predictions, the step's gradient, and the updated critic must all
match the single process.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from focus.services.critic.ray_host import free_port  # noqa: E402
from tests.services.test_critic_service import (  # noqa: E402
    CONTEXTS,
    TARGETS,
    _bias_grad,
    tiny_learner,
)

PROBES = ["alpha", "beta beta", "gamma", "a longer context here", "e"]


def _run(learner: Any, n: int) -> dict[str, Any]:
    probes = learner.encode(PROBES)
    before = learner.predict(probes)
    learner.train(learner.encode(CONTEXTS[:n]), TARGETS[:n], step=0)
    return {
        "before": before,
        "grad": _bias_grad(learner),
        "after": learner.predict(probes),
    }


def _worker(rank: int, world: int, port: int, out: str, budget: int, n: int) -> None:
    import os

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
    )
    learner = tiny_learner(max_tokens_per_microbatch=budget)
    assert learner.world == world
    result = _run(learner, n)
    Path(out, f"rank{rank}.json").write_text(json.dumps(result))
    learner.accelerator.wait_for_everyone()
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize(("budget", "n"), [(128, 4), (32, 3)])
def test_two_ranks_train_exactly_as_one(tmp_path: Path, budget: int, n: int) -> None:
    from torch.multiprocessing.spawn import spawn

    single = _run(tiny_learner(max_tokens_per_microbatch=budget), n)
    spawn(
        _worker,
        args=(2, free_port(), str(tmp_path), budget, n),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        got = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert got["before"] == pytest.approx(single["before"], abs=1e-6)
        assert got["grad"] == pytest.approx(single["grad"], rel=1e-5)
        assert got["after"] == pytest.approx(single["after"], abs=1e-5)
