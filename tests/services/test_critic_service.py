"""The critic service: learner, step protocol, HTTP API, client, and checkpoints.

Everything runs on CPU with a two-layer Qwen2 backbone built from a config, and a
character tokenizer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("fastapi")

from focus.services.critic import CriticServiceError, ServedCritic  # noqa: E402
from focus.services.critic.learner import (  # noqa: E402
    CriticLearner,
    LearnerConfig,
    ValueModel,
)
from focus.services.critic.server import create_app  # noqa: E402
from focus.services.critic.service import CriticService, StepConflict  # noqa: E402

BETA1 = 0.9


class CharTokenizer:
    """Characters as token ids; 0 pads."""

    pad_token_id = 0

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> Any:
        return {"input_ids": [[ord(c) % 60 + 2 for c in text] for text in texts]}


def tiny_learner(**overrides: Any) -> CriticLearner:
    from accelerate import Accelerator
    from transformers import AutoModel, Qwen2Config

    torch.manual_seed(0)
    backbone = AutoModel.from_config(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
        )
    )
    settings: dict[str, Any] = {
        "model": "tiny",
        "max_length": 32,
        "max_tokens_per_microbatch": 128,
        "learning_rate": 1e-2,
        "max_grad_norm": None,
        "gradient_checkpointing": False,
    }
    settings.update(overrides)
    return CriticLearner(
        LearnerConfig(**settings),
        accelerator=Accelerator(cpu=True),
        model=ValueModel(backbone),
        tokenizer=CharTokenizer(),
    )


def _bias_grad(learner: CriticLearner) -> float:
    """The head bias's first-step gradient, read back from AdamW's first moment."""
    model = learner.accelerator.unwrap_model(learner.model)
    state = learner.optimizer.state[model.head.bias]
    return float(state["exp_avg"].item()) / (1 - BETA1)


CONTEXTS = ["alpha", "beta beta", "gamma gamma gamma", "d"]
TARGETS = [1.0, 0.0, 0.25, 0.75]


def _predict(learner: CriticLearner, contexts: list[str]) -> list[float]:
    return learner.predict(learner.encode(contexts))


def _train(learner: CriticLearner, contexts: list[str], targets: list[float]) -> Any:
    return learner.train(learner.encode(contexts), targets, step=0)


# -- the learner -----------------------------------------------------------------------


def test_an_untrained_critic_predicts_one_half() -> None:
    assert _predict(tiny_learner(), ["alpha", "beta", "a longer context"]) == [0.5] * 3


def test_one_step_minimizes_the_mean_loss_exactly() -> None:
    """With a zero head every logit is 0, so d(loss)/d(bias) per record is
    sigmoid(0) - target, and the step's gradient is their mean."""
    expected = sum(0.5 - t for t in TARGETS) / len(TARGETS)
    for budget in (128, 32):  # one micro-batch, then one record per micro-batch
        learner = tiny_learner(max_tokens_per_microbatch=budget)
        metrics = _train(learner, CONTEXTS, TARGETS)
        assert _bias_grad(learner) == pytest.approx(expected, rel=1e-6)
        assert metrics["optimizer_steps"] == 1.0
        assert metrics["records"] == 4.0
        assert learner.updates == 1


def test_training_moves_predictions_toward_targets() -> None:
    learner = tiny_learner(optimizer_steps_per_step=2)
    ids = learner.encode(["yes yes", "no no"] * 4)
    for step in range(15):
        learner.train(ids, [1.0, 0.0] * 4, step=step)
    high, low = _predict(learner, ["yes yes", "no no"])
    assert high > 0.8
    assert low < 0.2
    assert learner.updates == 30


def test_the_learner_refuses_bad_inputs() -> None:
    learner = tiny_learner()
    with pytest.raises(ValueError, match="33 tokens"):
        learner.encode(["x" * 33])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _train(learner, ["a"], [1.5])
    with pytest.raises(ValueError, match="invalid"):
        _train(learner, ["a"], [float("nan")])
    with pytest.raises(ValueError, match="0 contexts"):
        learner.train([], [], step=0)
    _train(tiny_learner(loss="mse"), ["a"], [3.0])  # mse takes any finite target


# -- the step protocol -----------------------------------------------------------------


@pytest.fixture
def service(tmp_path: Path) -> Any:
    service = CriticService(tiny_learner(), run_dir=tmp_path)
    service.start()
    yield service
    service.stop()


def test_a_step_is_scored_by_one_critic_trained_before_the_next(
    service: CriticService,
) -> None:
    assert service.predict(["alpha"]).result() == ("v0", [0.5])  # no protocol yet
    assert service.begin_step(0).result() == "v0"
    assert service.predict(["alpha"]).result() == ("v0", [0.5])
    reply = service.end_step(0, CONTEXTS, TARGETS)
    assert reply == {"step": 0, "accepted": 4, "duplicate": False}
    with pytest.raises(StepConflict, match="no step is open"):
        service.predict(["alpha"])
    assert service.begin_step(1).result() == "v1"  # waits for step 0's training
    assert service.status()["trained_step"] == 0
    version, values = service.predict(["alpha"]).result()
    assert version == "v1"
    assert values != [0.5]


def test_out_of_order_steps_are_refused_and_retries_are_harmless(
    service: CriticService,
) -> None:
    service.begin_step(4).result()
    assert service.begin_step(4).result() == "v0"  # a retried begin
    with pytest.raises(StepConflict, match="without begin_step"):
        service.end_step(5, CONTEXTS, TARGETS)
    service.end_step(4, CONTEXTS, TARGETS)
    assert service.end_step(4, CONTEXTS, TARGETS)["duplicate"] is True
    with pytest.raises(StepConflict, match="does not follow"):
        service.begin_step(7)
    assert service.begin_step(5).result() == "v1"


def test_bad_records_are_refused_before_the_step_closes(
    service: CriticService,
) -> None:
    service.begin_step(0).result()
    with pytest.raises(ValueError, match="tokens"):
        service.end_step(0, ["x" * 40], [1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        service.end_step(0, ["a"], [2.0])
    assert service.status()["ended_step"] is None  # still open: a fix can retry
    service.end_step(0, ["a"], [1.0])


def test_a_step_without_critic_records_keeps_the_version(
    service: CriticService,
) -> None:
    service.begin_step(0).result()
    service.end_step(0, [], [])
    assert service.begin_step(1).result() == "v0"


def test_concurrent_predictions_are_merged_and_returned_in_order(
    service: CriticService,
) -> None:
    service.begin_step(0).result()
    service.end_step(0, CONTEXTS, TARGETS)
    service.begin_step(1).result()
    futures = [service.predict([context]) for context in CONTEXTS]
    singles = [f.result()[1][0] for f in futures]
    assert singles == pytest.approx(service.predict(CONTEXTS).result()[1])


def test_the_threads_running_collectives_select_the_rank_s_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The current CUDA device is per thread: the service's worker and a follower's
    loop each select the rank's GPU before running a collective."""
    import threading

    from focus.services.critic import service as module

    learner = tiny_learner()
    bound: list[str] = []
    monkeypatch.setattr(
        learner, "bind_thread", lambda: bound.append(threading.current_thread().name)
    )
    service = CriticService(learner, run_dir=tmp_path)
    service.start()
    service.stop()
    assert bound == ["critic"]

    monkeypatch.setattr(module, "_broadcast", lambda learner, message: ("stop", None))
    follower = threading.Thread(
        target=module.follow, args=(learner,), name="critic-follow"
    )
    follower.start()
    follower.join(timeout=10)
    assert bound == ["critic", "critic-follow"]


def test_a_worker_that_dies_fails_requests_instead_of_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner = tiny_learner()

    def broken() -> None:
        raise ValueError("no such device")

    monkeypatch.setattr(learner, "bind_thread", broken)
    service = CriticService(learner, run_dir=tmp_path)
    service.start()
    service._worker.join(timeout=10)
    with pytest.raises(RuntimeError, match="no such device"):
        service.predict(CONTEXTS)
    assert "no such device" in service.status()["error"]
    service.stop()  # returns: nothing left to stop


def test_a_training_failure_stops_the_next_step(
    service: CriticService, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(service.learner, "train", fail)
    service.begin_step(0).result()
    service.end_step(0, CONTEXTS, TARGETS)
    service.save().result()  # queued behind the failed training
    with pytest.raises(RuntimeError, match="critic training failed"):
        service.begin_step(1)
    assert "out of memory" in service.status()["error"]


def test_a_checkpoint_resumes_the_same_critic_and_step(tmp_path: Path) -> None:
    first = CriticService(tiny_learner(), run_dir=tmp_path, save_interval=1)
    first.start()
    first.begin_step(0).result()
    first.end_step(0, CONTEXTS, TARGETS)
    version = first.begin_step(1).result()
    before = first.predict(["alpha", "d"]).result()[1]
    first.stop()
    saved = Path((tmp_path / "latest").read_text().strip())
    assert saved == tmp_path / "step_000000"

    learner = tiny_learner()
    resumed = CriticService(learner, run_dir=tmp_path, meta=learner.load(saved))
    resumed.start()
    try:
        assert resumed.status()["trained_step"] == 0
        with pytest.raises(StepConflict, match="no step is open"):
            resumed.predict(["alpha"])
        with pytest.raises(StepConflict, match="does not follow"):
            resumed.begin_step(3)
        assert resumed.begin_step(1).result() == version
        assert resumed.predict(["alpha", "d"]).result()[1] == pytest.approx(before)
    finally:
        resumed.stop()


# -- HTTP and the client ---------------------------------------------------------------


def served(service: CriticService, app: Any = None) -> ServedCritic:
    """A client of ``service``'s HTTP API, in process."""
    import httpx

    transport = httpx.ASGITransport(app=app or create_app(service))
    client = httpx.AsyncClient(transport=transport, base_url="http://critic")
    return ServedCritic("http://critic", client=client)


async def test_the_served_critic_drives_the_protocol_over_http(
    service: CriticService,
) -> None:
    critic = served(service)
    try:
        assert await critic.begin_step(0) == "v0"
        assert await critic.predict(["alpha", "beta"]) == [0.5, 0.5]
        # FOCUS's exported critic lane: context, target, and more the server ignores
        records = [
            {"context": c, "target": t, "metadata": {"lane": "critic"}}
            for c, t in zip(CONTEXTS, TARGETS, strict=True)
        ]
        assert (await critic.end_step(0, records))["accepted"] == 4
        with pytest.raises(CriticServiceError) as closed:
            await critic.predict(["alpha"])
        assert closed.value.status == 409
        assert await critic.begin_step(1) == "v1"
        assert (await critic.status())["trained_step"] == 0
        with pytest.raises(CriticServiceError) as invalid:
            await critic.predict(["x" * 40])
        assert invalid.value.status == 400
        assert Path(await critic.save()).name == "step_000000"
    finally:
        await critic.aclose()


def test_the_served_critic_builds_its_client_lazily() -> None:
    critic = ServedCritic("http://nowhere:1/")
    assert critic._client is None
    assert critic._base_url == "http://nowhere:1"
