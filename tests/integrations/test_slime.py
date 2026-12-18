"""The Slime integration: a FOCUS rollout step and the hooks that keep its advantages.

Slime itself is not installed here; the modules the integration imports are stand-ins
with the shape Slime's interfaces define. ``test_slime_exactness.py`` runs the same
hooks through Slime's real loss and step scheduler when a checkout is available.
"""

from __future__ import annotations

import asyncio
import copy
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from focus import Agent, Collector, Fifo, Phase, Search
from focus.backends import HermesDialect
from focus.extend import PackedSequence
from focus.integrations import Problem
from focus.integrations.slime import (
    advantages,
    check_rollout_args,
    check_train_args,
    make_evaluate,
    make_rollout,
    preserve_advantages,
    required_flags,
    sum_policy_tokens,
    to_sample,
)
from focus.integrations.slime import rollout as rollout_module
from focus.integrations.slime import samples as samples_module
from focus.integrations.slime.__main__ import main as flags_main
from focus.integrations.slime._contract import (
    ADVANTAGE_FUNCTION,
    PG_LOSS_REDUCER,
    REWARD_POST_PROCESS,
)
from focus.preparation.records import ActorSample, Batch, CriticSample
from tests.helpers import (
    DemoValue,
    FakeChatTokenizer,
    ScriptedGenerator,
    SubmitEnv,
    tool_call,
    toy_policy,
)


@dataclass
class Sample:
    """Slime's ``Sample``, reduced to the fields the integration reads and writes."""

    index: int | None = 9
    prompt: str = "solve it"
    label: str | None = "42"
    metadata: dict[str, Any] = field(default_factory=dict)
    rollout_id: int | None = None

    class Status:
        COMPLETED = "completed"
        TRUNCATED = "truncated"


@dataclass
class RolloutFnTrainOutput:
    samples: list[list[Any]]
    metrics: dict[str, Any] | None = None


def slime_args(**overrides: Any) -> SimpleNamespace:
    """Slime args configured as FOCUS requires, with ``overrides`` applied."""
    values: dict[str, Any] = {
        # training side
        "advantage_estimator": "grpo",
        "normalize_advantages": False,
        "use_opd": False,
        "kl_coef": 0.0,
        "use_kl_loss": False,
        "entropy_coef": 0.0,
        "use_tis": False,
        "get_mismatch_metrics": False,
        "custom_tis_function_path": None,
        "use_opsm": False,
        "eps_clip_c": None,
        "calculate_per_token_loss": False,
        "context_parallel_size": 1,
        "loss_type": "policy_loss",
        "custom_pg_loss_reducer_function_path": PG_LOSS_REDUCER,
        "custom_advantage_function_path": ADVANTAGE_FUNCTION,
        "rollout_data_postprocess_path": None,
        "megatron_config_path": None,
        # rollout side
        "n_samples_per_prompt": 1,
        "rollout_global_dataset": True,
        "use_dynamic_batch_size": True,
        "rollout_batch_size": 3,
        "global_batch_size": 3,
        "custom_reward_post_process_path": REWARD_POST_PROCESS,
        "custom_convert_samples_to_train_data_path": None,
        "reward_key": None,
        "partial_rollout": False,
        "dynamic_sampling_filter_path": None,
        "over_sampling_batch_size": None,
        # actor parallelism: one data-parallel rank unless overridden
        "actor_num_nodes": 1,
        "actor_num_gpus_per_node": 1,
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "virtual_pipeline_model_parallel_size": None,
        # serving
        "hf_checkpoint": "org/model",
        "sglang_router_ip": "router",
        "sglang_router_port": 9000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class Prompts:
    """Slime's data source: hands out fresh prompts, one group of one at a time."""

    def __init__(self) -> None:
        self.drawn: list[int] = []

    def get_samples(self, n: int) -> list[list[Sample]]:
        groups = []
        for _ in range(n):
            k = len(self.drawn)
            self.drawn.append(k)
            groups.append([Sample(index=k, prompt=f"p{k}", label=str(k))])
        return groups


def _scripted(*replies: str) -> Any:
    gen = ScriptedGenerator(list(replies), logprobs=-0.1)
    return toy_policy(gen, dialect=HermesDialect)


def _submit() -> str:
    return "r</think>" + tool_call("submit", answer="42")


def _collector(policy: Any, **kwargs: Any) -> Collector:
    agent = Agent(policy=policy, env=SubmitEnv([]), system_prompt="sys")
    return Collector(
        agent,
        critic=DemoValue(),
        search=Search([Phase(Fifo(), 2, max_children=3)], max_concurrency=1),
        **kwargs,
    )


def _batch(weight: float = 2.0, failures: float = 0.0) -> Batch:
    span = PackedSequence(tokens=(0, 1), trainable=(False, True), logprobs=(0.0, -0.1))
    return Batch(
        actor=(
            ActorSample(
                node_id=1, spans=(span,), group_id=0, estimator="x", weight=weight
            ),
        ),
        critic=(CriticSample(node_id=1, context="checkpoint", target=1.0),),
        stats={"failures": failures},
    )


@dataclass
class Stub:
    """What the ``stub`` fixture installed: Slime's stand-ins and a scripted policy."""

    monkeypatch: pytest.MonkeyPatch
    policy: Any
    role_overrides: dict[str, Any] = field(default_factory=dict)

    def collect(self, batch_for: Callable[[str], Batch]) -> None:
        """Replace every collection with ``batch_for(prompt)``."""

        async def collect(
            self: Collector, prompt: Any, *, workspace: Any = None
        ) -> Batch:
            return batch_for(prompt)

        self.monkeypatch.setattr(Collector, "collect", collect)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Stub:
    """Install Slime's modules as stand-ins and serve a scripted policy."""
    state = Stub(monkeypatch, _scripted(*[_submit()] * 200))

    async def post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("tests serve a scripted policy")

    def role_args(args: Any, path: str, role: str) -> Any:
        assert role == "actor"
        return SimpleNamespace(**{**vars(copy.deepcopy(args)), **state.role_overrides})

    modules = {
        "slime": SimpleNamespace(),
        "slime.utils": SimpleNamespace(),
        "slime.utils.http_utils": SimpleNamespace(post=post),
        "slime.utils.async_utils": SimpleNamespace(run=asyncio.run),
        "slime.utils.arguments": SimpleNamespace(parse_megatron_role_args=role_args),
        "slime.rollout": SimpleNamespace(),
        "slime.rollout.base_types": SimpleNamespace(
            RolloutFnTrainOutput=RolloutFnTrainOutput
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(rollout_module, "policy_for", lambda args, **_: state.policy)
    return state


def _simple(policy: Any, problem: Problem) -> Collector:
    return _collector(policy)


# -- the rollout step ------------------------------------------------------------------


def test_a_rollout_step_returns_one_group_per_tree(stub: Stub) -> None:
    problems: list[Problem] = []
    critic: list[Sequence[dict[str, Any]]] = []

    def collector_for(given: Any, problem: Problem) -> Collector:
        assert given is stub.policy
        problems.append(problem)
        return _collector(given)

    output = make_rollout(collector_for, critic_sink=critic.append)(
        slime_args(), 7, Prompts()
    )

    groups = output.samples
    assert len(groups) == 3
    assert sorted(p.label for p in problems) == ["0", "1", "2"]
    for slot, group in enumerate(groups):
        assert group, "every tree contributes samples"
        assert {s.rollout_id for s in group} == {slot}
        assert all(s.metadata["focus"]["lane"] == "actor" for s in group)
        assert {s.metadata["focus"]["training"]["tree"] for s in group} == {slot}
    assert len(critic) == 1  # one call per step
    assert {r["metadata"]["training"]["rollout_step"] for r in critic[0]} == {7}
    assert output.metrics["focus/trees"] == 3.0
    assert output.metrics["focus/replaced_trees"] == 0.0


def test_the_sample_reward_is_the_focus_weight_exactly(stub: Stub) -> None:
    weights = iter([0.123456789, -7.25, 1e-9])
    stub.collect(lambda prompt: _batch(next(weights)))
    rollout = make_rollout(_simple, max_concurrent_trees=1)
    groups = rollout(slime_args(), 0, Prompts()).samples
    assert [g[0].reward for g in groups] == [0.123456789, -7.25, 1e-9]


def test_failed_trees_are_replaced_until_the_budget_is_spent(stub: Stub) -> None:
    def batch_for(prompt: str) -> Batch:
        if prompt in {"p1", "p3"}:
            raise RuntimeError("lean server down")
        return _batch()

    stub.collect(batch_for)
    prompts = Prompts()
    output = make_rollout(_simple, max_concurrent_trees=1)(slime_args(), 0, prompts)
    assert len(output.samples) == 3
    assert output.metrics["focus/replaced_trees"] == 2.0
    assert prompts.drawn == [0, 1, 2, 3, 4]
    assert sorted(g[0].index for g in output.samples) == [0, 2, 4]

    with pytest.raises(RuntimeError, match="already replaced"):
        make_rollout(_simple, max_replacements=1, max_concurrent_trees=1)(
            slime_args(), 0, Prompts()
        )


def test_extra_trees_drop_the_slowest_and_keep_the_step_size(stub: Stub) -> None:
    """With two extra trees, the two slowest are cancelled; the step still holds
    exactly --rollout-batch-size trees with unique rollout ids."""
    delay = {"p0": 0.3, "p3": 0.3}

    async def collect(self: Collector, prompt: Any, *, workspace: Any = None) -> Batch:
        await asyncio.sleep(delay.get(prompt, 0.0))
        return _batch()

    stub.monkeypatch.setattr(Collector, "collect", collect)
    output = make_rollout(_simple, extra_trees=2)(slime_args(), 0, Prompts())
    assert sorted(g[0].index for g in output.samples) == [1, 2, 4]
    ids = [g[0].rollout_id for g in output.samples]
    assert len(set(ids)) == 3
    assert output.metrics["focus/tree_seconds_max"] < 0.3


def test_a_tree_over_its_time_limit_is_replaced(stub: Stub) -> None:
    async def collect(self: Collector, prompt: Any, *, workspace: Any = None) -> Batch:
        if prompt == "p1":
            await asyncio.sleep(5)
        return _batch()

    stub.monkeypatch.setattr(Collector, "collect", collect)
    output = make_rollout(_simple, tree_timeout=0.2)(slime_args(), 0, Prompts())
    assert output.metrics["focus/replaced_trees"] == 1.0
    assert sorted(g[0].index for g in output.samples) == [0, 2, 3]


def test_each_optimizer_step_is_padded_to_the_data_parallel_size(stub: Stub) -> None:
    """Slime asserts on a step whose samples it cannot split evenly across DP ranks;
    padding samples fix the count and train nothing."""
    stub.collect(lambda prompt: _batch(1.5))  # one span per tree
    args = slime_args(
        rollout_batch_size=6,
        global_batch_size=3,
        actor_num_gpus_per_node=8,
        tensor_model_parallel_size=2,  # 4 data-parallel ranks
    )
    output = make_rollout(_simple)(args, 0, Prompts())
    groups = output.samples
    for start in (0, 3):
        step = groups[start : start + 3]
        assert sum(len(g) for g in step) == 4
        pads = [s for s in step[-1] if s.metadata["focus"].get("padding")]
        assert len(pads) == 1
        assert pads[0].loss_mask == [0]
        assert pads[0].reward == 0.0
        assert pads[0].rollout_id == step[-1][0].rollout_id
        assert len(pads[0].tokens) == 2
        assert pads[0].response_length == 1
    assert output.metrics["focus/padding_samples"] == 2.0
    assert output.metrics["focus/actor_spans"] == 6.0


def test_the_actor_s_role_overrides_decide_padding_and_checks(stub: Stub) -> None:
    """With --megatron-config-path, Slime trains with role-overridden args: their
    parallel sizes set the padding, and their settings are the ones checked."""
    stub.collect(lambda prompt: _batch(1.5))
    args = slime_args(
        megatron_config_path="megatron.yaml",
        rollout_batch_size=6,
        global_batch_size=3,
        actor_num_gpus_per_node=8,
    )
    stub.role_overrides = {"tensor_model_parallel_size": 2}  # 4 ranks, not 8
    output = make_rollout(_simple)(args, 0, Prompts())
    assert output.metrics["focus/padding_samples"] == 2.0

    stub.role_overrides = {"custom_advantage_function_path": None}
    with pytest.raises(ValueError, match="custom_advantage_function_path"):
        make_rollout(_simple)(args, 0, Prompts())


def test_virtual_pipeline_parallelism_is_refused(stub: Stub) -> None:
    stub.collect(lambda prompt: _batch())
    with pytest.raises(ValueError, match="virtual pipeline"):
        make_rollout(_simple)(
            slime_args(virtual_pipeline_model_parallel_size=2), 0, Prompts()
        )


def test_a_partial_collection_is_a_failure_unless_allowed(stub: Stub) -> None:
    stub.collect(lambda prompt: _batch(failures=1.0))
    with pytest.raises(RuntimeError, match="already replaced"):
        make_rollout(_simple, max_replacements=0)(slime_args(), 0, Prompts())
    kept = make_rollout(_simple, allow_partial=True)(slime_args(), 0, Prompts())
    assert len(kept.samples) == 3


def test_the_rollout_refuses_slime_settings_before_collecting(stub: Stub) -> None:
    built: list[Any] = []

    def collector_for(policy: Any, problem: Problem) -> Collector:
        built.append(problem)
        return _collector(policy)

    rollout = make_rollout(collector_for)
    with pytest.raises(ValueError, match="normalize_advantages"):
        rollout(slime_args(normalize_advantages=True), 0, Prompts())
    assert built == []


def test_evaluation_is_routed_by_the_flags_not_the_rollout(stub: Stub) -> None:
    with pytest.raises(ValueError, match="--evaluate"):
        make_rollout(_simple)(slime_args(), 3, Prompts(), evaluation=True)


# -- the settings contract -------------------------------------------------------------


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ({"advantage_estimator": "gspo"}, "advantage_estimator"),
        ({"advantage_estimator": "ppo"}, "advantage_estimator"),
        ({"custom_advantage_function_path": "slime.x"}, "advantage_function"),
        ({"custom_pg_loss_reducer_function_path": None}, "reducer"),
        ({"normalize_advantages": True}, "normalize_advantages"),
        ({"use_opd": True}, "use_opd"),
        ({"kl_coef": 0.01}, "kl_coef"),
        ({"use_kl_loss": True}, "use_kl_loss"),
        ({"entropy_coef": 0.001}, "entropy_coef"),
        ({"use_tis": True}, "use_tis"),
        ({"get_mismatch_metrics": True}, "get_mismatch_metrics"),
        ({"custom_tis_function_path": "x.y"}, "custom_tis_function_path"),
        ({"use_opsm": True}, "use_opsm"),
        ({"eps_clip_c": 3.0}, "eps_clip_c"),
        ({"calculate_per_token_loss": True}, "calculate_per_token_loss"),
        ({"context_parallel_size": 2}, "context_parallel_size"),
        ({"loss_type": "custom_loss"}, "loss_type"),
        ({"rollout_data_postprocess_path": "x.y"}, "rollout_data_postprocess_path"),
    ],
)
def test_training_settings_that_change_the_advantage_are_refused(
    override: dict[str, Any], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        check_train_args(slime_args(**override))


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ({"n_samples_per_prompt": 4}, "n-samples-per-prompt"),
        ({"rollout_global_dataset": False}, "global dataset"),
        ({"use_dynamic_batch_size": False}, "use-dynamic-batch-size"),
        ({"rollout_batch_size": 5, "global_batch_size": 2}, "multiple"),
        ({"custom_reward_post_process_path": None}, "reward-post-process"),
        ({"custom_convert_samples_to_train_data_path": "x.y"}, "conversion"),
        ({"reward_key": "score"}, "reward_key"),
        ({"partial_rollout": True}, "partial-rollout"),
        ({"dynamic_sampling_filter_path": "x.y"}, "filters"),
        ({"over_sampling_batch_size": 64}, "over-sampling"),
        ({"entropy_coef": 0.01}, "entropy_coef"),  # training rules too
    ],
)
def test_rollout_settings_that_drop_trees_or_rewrite_rewards_are_refused(
    override: dict[str, Any], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        check_rollout_args(slime_args(**override))


def test_every_problem_is_reported_at_once() -> None:
    with pytest.raises(ValueError, match=r"(?s)entropy_coef.*use_tis"):
        check_train_args(slime_args(use_tis=True, entropy_coef=0.1))


def test_a_slime_without_a_checked_setting_is_refused() -> None:
    args = slime_args()
    del args.use_opsm
    with pytest.raises(ValueError, match=r"use_opsm.*3edd3682"):
        check_train_args(args)


def test_the_printed_flags_satisfy_the_checks() -> None:
    flags = required_flags("my_task.generate_rollout", "my_task.evaluate")
    line = " ".join(flags)
    for flag, value in [
        ("--custom-reward-post-process-path", REWARD_POST_PROCESS),
        ("--custom-advantage-function-path", ADVANTAGE_FUNCTION),
        ("--custom-pg-loss-reducer-function-path", PG_LOSS_REDUCER),
        ("--custom-generate-function-path", "my_task.evaluate"),
        ("--n-samples-per-prompt", "1"),
        ("--advantage-estimator", "grpo"),
    ]:
        assert f"{flag} {value}" in line
    assert "--use-dynamic-batch-size" in flags
    check_rollout_args(slime_args())  # the configuration those flags describe


def test_the_flags_command_prints_one_command_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    flags_main(["flags", "--rollout", "my_task.generate_rollout"])
    line = capsys.readouterr().out.strip()
    assert line.startswith("--rollout-function-path my_task.generate_rollout")
    assert "--custom-generate-function-path" not in line


# -- the hooks -------------------------------------------------------------------------


def test_reward_post_processing_returns_the_weights_unchanged() -> None:
    samples = [SimpleNamespace(reward=0.3), SimpleNamespace(reward=-0.2)]
    assert preserve_advantages(None, samples) == ([0.3, -0.2], [0.3, -0.2])
    with pytest.raises(ValueError, match="reward-key"):
        preserve_advantages(None, [SimpleNamespace(reward={"score": 1.0})])
    with pytest.raises(ValueError, match="Non-finite"):
        preserve_advantages(None, [SimpleNamespace(reward=float("nan"))])


def test_the_advantage_hook_needs_only_loss_masks() -> None:
    """Slime leaves ``log_probs`` unset when it reuses the training forward's."""
    torch = pytest.importorskip("torch")
    data: dict[str, Any] = {
        "loss_masks": [torch.tensor([1, 0, 1], dtype=torch.int), torch.tensor([1])],
        "rewards": [0.3, -0.2],
    }
    advantages(slime_args(), data)
    assert [a.tolist() for a in data["advantages"]] == [
        [torch.tensor(0.3).item()] * 3,
        [torch.tensor(-0.2).item()],
    ]
    assert all(a.dtype == torch.float32 for a in data["advantages"])
    assert all(r.abs().sum() == 0 for r in data["returns"])


def test_the_advantage_hook_rechecks_the_actor_s_args() -> None:
    torch = pytest.importorskip("torch")
    data = {"loss_masks": [torch.tensor([1])], "rewards": [1.0]}
    with pytest.raises(ValueError, match="normalize_advantages"):
        advantages(slime_args(normalize_advantages=True), data)
    with pytest.raises(ValueError, match="response length"):
        advantages(slime_args(), {**data, "log_probs": [torch.tensor([0.0, 0.0])]})


def test_the_reducer_sums_masked_tokens_and_refuses_split_responses() -> None:
    torch = pytest.importorskip("torch")
    masks = [torch.tensor([1, 0]), torch.tensor([1])]
    loss = torch.tensor([2.0, 5.0, 3.0])
    assert sum_policy_tokens([4, 3], [2, 1], masks)(loss).item() == 5.0
    with pytest.raises(ValueError, match="calculate-per-token-loss"):
        sum_policy_tokens([4], [2], masks, calculate_per_token_loss=True)
    with pytest.raises(ValueError, match="context parallel"):
        sum_policy_tokens([4, 3], [3, 1], masks)


# -- conversions -----------------------------------------------------------------------


def test_to_sample_aligns_the_response_and_keeps_tool_output_masked() -> None:
    record = {
        "tokens": [1, 2, 3, 4, 5],
        "loss_mask": [False, True, False, True, True],
        "logprobs": [0.0, -0.1, 0.0, -0.2, -0.3],
        "reward": 0.4,
        "metadata": {"lane": "actor"},
    }
    source = Sample(index=None, metadata={"task": "t"})
    sample = to_sample(record, source, FakeChatTokenizer(), rollout_id=3)

    assert sample.tokens == [1, 2, 3, 4, 5]
    assert sample.response_length == 4
    assert sample.loss_mask == [1, 0, 1, 1]
    assert sample.rollout_log_probs == [-0.1, 0.0, -0.2, -0.3]
    assert sample.reward == 0.4
    assert sample.rollout_id == 3
    assert sample.status == Sample.Status.COMPLETED
    assert source.metadata == {"task": "t"}  # the prompt's sample is not mutated

    for bad, reason in (
        ({**record, "metadata": {"lane": "critic"}}, "actor records"),
        ({**record, "loss_mask": [True] * 5}, "conditioning context"),
        ({**record, "loss_mask": [False] * 5}, "trainable segment"),
        ({**record, "logprobs": [0.0]}, "Misaligned"),
    ):
        with pytest.raises(ValueError, match=reason):
            to_sample(bad, Sample(), FakeChatTokenizer(), rollout_id=0)


async def test_evaluate_scores_one_unbranched_rollout(stub: Stub) -> None:
    built: list[Problem] = []

    def collector_for(policy: Any, problem: Problem) -> Collector:
        built.append(problem)
        return _collector(policy)

    result = await make_evaluate(collector_for)(None, Sample())

    assert [problem.label for problem in built] == ["42"]
    assert result.reward == 1.0
    assert result.status == Sample.Status.COMPLETED
    assert result.response_length == len(result.loss_mask) > 0
    assert len(result.rollout_log_probs) == result.response_length
    assert "submit" in result.response


def test_policy_for_serves_slime_s_router(
    stub: Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    from focus.generation.policy import PolicyFormat

    tokenizer = FakeChatTokenizer()
    samples_module._format.cache_clear()
    monkeypatch.setattr(
        samples_module,
        "_format",
        lambda checkpoint, profile: PolicyFormat.resolve(
            checkpoint, tokenizer=tokenizer, profile=profile
        ),
    )
    policy = samples_module.policy_for(slime_args(), profile="hermes")
    assert policy.model == "org/model"
    assert policy._url == "http://router:9000/generate"
    assert isinstance(policy.format.dialect, HermesDialect)


def test_problem_of_reads_slime_s_sample() -> None:
    problem = samples_module.problem_of(Sample(index=4, metadata={"k": "v"}))
    assert problem == Problem("solve it", "42", 4, {"k": "v"})


# -- the served critic's step protocol -------------------------------------------------


class StepRecorder:
    """A step critic that records the protocol calls it receives."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    async def begin_step(self, step: int) -> str:
        self.calls.append(("begin", step, 0))
        return f"v{step}"

    async def end_step(self, step: int, records: Any) -> None:
        self.calls.append(("end", step, len(records)))


def test_each_rollout_step_begins_and_ends_a_critic_step(stub: Stub) -> None:
    stub.collect(lambda prompt: _batch())  # one critic record per tree
    critic = StepRecorder()
    rollout = make_rollout(_simple, critic=critic)
    rollout(slime_args(), 4, Prompts())
    rollout(slime_args(), 5, Prompts())
    assert critic.calls == [
        ("begin", 4, 0),
        ("end", 4, 3),
        ("begin", 5, 0),
        ("end", 5, 3),
    ]


def searching(critic: Any) -> Any:
    """A collector factory whose search scores with ``critic()``, a fresh client."""

    def collector_for(policy: Any, problem: Problem) -> Collector:
        agent = Agent(policy=policy, env=SubmitEnv([]), system_prompt="sys")
        search = Search([Phase(Fifo(), 2, max_children=3)], max_concurrency=1)
        return Collector(agent, critic=critic(), search=search)

    return collector_for


def test_search_scores_with_the_critic_trained_on_the_previous_step(
    stub: Stub, tmp_path: Any
) -> None:
    """Two Slime rollout steps against a real critic server, scored through a client
    the collectors build themselves: step 1 is scored by the critic trained on
    step 0's targets, and no prediction of step 0 by it."""
    pytest.importorskip("accelerate")
    pytest.importorskip("fastapi")
    from focus.services.critic.server import create_app
    from focus.services.critic.service import CriticService
    from tests.services.test_critic_service import served, tiny_learner

    learner = tiny_learner(max_length=1024, max_tokens_per_microbatch=4096)
    service = CriticService(learner, run_dir=tmp_path)
    service.start()
    app = create_app(service)

    def client() -> Any:
        return served(service, app)

    scored: list[str] = []
    predict = service._predict

    def recording(ops: Any) -> None:
        scored.append(service._current_version())
        predict(ops)

    stub.monkeypatch.setattr(service, "_predict", recording)

    rollout = make_rollout(searching(client), critic=client())
    try:
        first = rollout(slime_args(), 0, Prompts())
        second = rollout(slime_args(), 1, Prompts())
    finally:
        service.stop()
    assert first.metrics["focus/critic_records"] > 0
    assert len(second.samples) == 3
    assert set(scored) == {"v0", "v1"}
    assert scored == sorted(scored)  # step 0 scored with v0 throughout, step 1 with v1
    assert service.status()["trained_step"] == 1
