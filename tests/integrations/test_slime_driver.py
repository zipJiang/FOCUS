"""The FOCUS Slime driver: where the critic runs, and the loops around it. Slime's
actor, rollout manager, and Ray are stand-ins that record what is called, in order."""

from __future__ import annotations

import argparse
import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from focus.integrations.slime import critic as critic_module
from focus.integrations.slime import driver


def _periodic(rollout_id, interval, per_epoch=None, num_rollout=None):  # Slime's
    if interval is None:
        return False
    if num_rollout is not None and rollout_id == num_rollout - 1:
        return True
    step = rollout_id + 1
    return step % interval == 0 or (per_epoch is not None and step % per_epoch == 0)


@pytest.fixture(autouse=True)
def slime_misc(monkeypatch: pytest.MonkeyPatch) -> None:
    misc = ModuleType("slime.utils.misc")
    misc.should_run_periodic_action = _periodic  # type: ignore[attr-defined]
    for name, module in {
        "slime": ModuleType("slime"),
        "slime.utils": ModuleType("slime.utils"),
        "slime.utils.misc": misc,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


class Ref:
    def __init__(self, log: list[str], name: str, value: Any = None) -> None:
        self.log, self.name, self.value = log, name, value


class Remote:
    def __init__(self, log: list[str], name: str) -> None:
        self.log, self.name = log, name

    def remote(self, *args: Any, **kwargs: Any) -> Ref:
        label = f"{self.name}({args[0]})" if args else self.name
        self.log.append(f"start {label}")
        return Ref(self.log, label, f"data{args[0]}" if args else None)


class Rollouts:
    def __init__(self, log: list[str]) -> None:
        for name in (
            "generate",
            "eval",
            "save",
            "offload",
            "onload_weights",
            "onload_kv",
            "check_weights",
            "dispose",
        ):
            setattr(self, name, Remote(log, name))


class Actor:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def async_train(self, rollout_id: int, data: Any) -> Ref:
        self.log.append(f"train {rollout_id} on {data}")
        return Ref(self.log, f"train({rollout_id})")

    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        self.log.append(f"save actor {rollout_id}")

    def update_weights(self) -> None:
        self.log.append("update weights")

    def clear_memory(self) -> None:
        self.log.append("clear memory")


class Critic:
    def __init__(self, log: list[str], deferred: bool) -> None:
        self.log, self.deferred = log, deferred

    def train(self) -> dict[str, Any]:
        if self.deferred:
            self.log.append("train critic")
        return {}

    def save(self) -> str:
        self.log.append("save critic")
        return "step"

    def stop(self) -> None:
        self.log.append("stop critic")


def _args(**overrides: Any) -> SimpleNamespace:
    args = {
        "start_rollout_id": 0,
        "num_rollout": 3,
        "save_interval": 2,
        "eval_interval": None,
        "skip_eval_before_train": True,
        "offload_rollout": False,
        "offload_train": True,
        "check_weight_update_equal": False,
        "rollout_global_dataset": False,
        "release_train": False,
        "colocate": False,
        "use_critic": False,
        "focus_async": False,
        "focus_critic": None,
    }
    return SimpleNamespace(**{**args, **overrides})


def _run(args: Any, critic: Any, log: list[str]) -> Any:
    def get(ref: Any) -> Any:
        log.append(f"wait {ref.name}")
        return ref.value

    return driver._Run(args, Actor(log), Rollouts(log), critic, 100, get)


def _events(log: list[str]) -> list[str]:
    return [e for e in log if not e.startswith("wait train")]


def test_the_synchronous_loop_gives_a_colocated_critic_its_turn() -> None:
    log: list[str] = []
    driver.train_sync(_run(_args(), Critic(log, deferred=True), log))
    assert _events(log)[:9] == [
        "update weights",
        "start generate(0)",
        "wait generate(0)",
        "train 0 on data0",
        "train critic",  # after the actor, before the weights go to the engines
        "update weights",
        "start generate(1)",
        "wait generate(1)",
        "train 1 on data1",
    ]
    # saved at rollouts 1 and 2 (the last), the critic after its own training
    assert [e for e in log if "save" in e or e == "train critic"] == [
        "train critic",
        "train critic",
        "save actor 1",
        "save critic",
        "train critic",
        "save actor 2",
        "save critic",
    ]


def test_a_critic_training_as_steps_close_takes_no_turn() -> None:
    log: list[str] = []
    driver.train_sync(_run(_args(), Critic(log, deferred=False), log))
    assert "train critic" not in log
    assert log.count("save critic") == 2


def test_one_step_async_generates_the_next_rollout_while_the_actor_trains() -> None:
    log: list[str] = []
    run = _run(_args(focus_async=True), Critic(log, deferred=False), log)
    driver.train_async(run)
    events = _events(log)
    assert events == [
        "update weights",
        "start generate(0)",
        "wait generate(0)",
        "start generate(1)",  # rollout 1 begins on the weights rollout 0 used...
        "train 0 on data0",  # ...while the actor trains on rollout 0
        "wait generate(1)",  # it finishes on those weights
        "update weights",
        "save critic",  # trained through rollout 1: before rollout 2 begins
        "start generate(2)",
        "train 1 on data1",
        "save actor 1",
        "wait generate(2)",
        "update weights",
        "save critic",
        "train 2 on data2",
        "save actor 2",
        "update weights",
    ]
    # Every rollout trains exactly once, one update behind the weights it trains.
    assert [e for e in events if e.startswith("train")] == [
        "train 0 on data0",
        "train 1 on data1",
        "train 2 on data2",
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"release_train": True}, "release-train"),
        ({"use_critic": True}, "Slime's own critic"),
        ({"focus_async": True, "colocate": True}, "separate actor and rollout"),
        ({"focus_async": True, "update_weights_interval": 2}, "1-step async"),
        ({"focus_critic_url": "http://c"}, "need --focus-critic PLACEMENT"),
    ],
)
def test_runs_the_driver_cannot_take_are_refused(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        driver.check_args(_args(**overrides))


# -- the critic's placement ------------------------------------------------------------


def _parse(*argv: str) -> argparse.Namespace:
    parser = driver.add_arguments(argparse.ArgumentParser())
    return parser.parse_args(list(argv))


def test_the_critic_flags_ride_on_slime_s_command_line() -> None:
    args = _parse(
        "--focus-critic",
        "dedicated",
        "--focus-critic-model",
        "Qwen/Qwen3.5-4B",
        "--focus-critic-run-dir",
        "RUN/critic",
        "--focus-critic-num-nodes",
        "2",
        "--focus-critic-num-gpus-per-node",
        "4",
        "--focus-critic-fsdp",
        "--focus-critic-mixed-precision",
        "bf16",
        "--focus-critic-learning-rate",
        "3e-6",
        "--focus-critic-max-grad-norm",
        "0",
        "--focus-async",
    )
    critic_module.check_critic_args(args)
    config = critic_module.critic_config(args)
    assert (config.model, config.learning_rate) == ("Qwen/Qwen3.5-4B", 3e-6)
    assert config.fsdp
    assert config.mixed_precision == "bf16"
    assert config.max_grad_norm is None
    assert not config.offload
    assert (args.focus_critic_num_nodes, args.focus_critic_num_gpus_per_node) == (2, 4)
    assert args.focus_async


def test_a_colocated_critic_offloads_between_its_turns() -> None:
    args = _parse(
        "--focus-critic",
        "colocated",
        "--focus-critic-model",
        "m",
        "--focus-critic-run-dir",
        "d",
    )
    assert critic_module.critic_config(args).offload


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--focus-critic", "external"], "needs --focus-critic-url"),
        (["--focus-critic", "dedicated"], "needs --focus-critic-model"),
        (
            [
                "--focus-critic",
                "colocated",
                "--focus-critic-model",
                "m",
                "--focus-critic-run-dir",
                "d",
                "--focus-async",
            ],
            "1-step-async",
        ),
        (
            [
                "--focus-critic",
                "dedicated",
                "--focus-critic-model",
                "m",
                "--focus-critic-run-dir",
                "d",
                "--focus-critic-num-gpus-per-node",
                "0",
            ],
            "at least one",
        ),
    ],
)
def test_placements_the_run_cannot_host_are_refused(
    argv: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        critic_module.check_critic_args(_parse(*argv))


@pytest.mark.parametrize(
    ("argv", "unused"),
    [
        (
            [
                "--focus-critic",
                "external",
                "--focus-critic-url",
                "http://c",
                "--focus-critic-model",
                "m",
                "--focus-critic-run-dir",
                "d",
            ],
            "does not use --focus-critic-model, --focus-critic-run-dir",
        ),
        (
            [
                "--focus-critic",
                "colocated",
                "--focus-critic-model",
                "m",
                "--focus-critic-run-dir",
                "d",
                "--focus-critic-num-nodes",
                "2",
            ],
            "does not use --focus-critic-num-nodes",
        ),
        (
            [
                "--focus-critic",
                "dedicated",
                "--focus-critic-model",
                "m",
                "--focus-critic-run-dir",
                "d",
                "--focus-critic-url",
                "http://c",
            ],
            "does not use --focus-critic-url",
        ),
    ],
)
def test_flags_a_placement_would_ignore_are_refused(
    argv: list[str], unused: str
) -> None:
    with pytest.raises(ValueError, match=unused):
        critic_module.check_critic_args(_parse(*argv))


def test_no_critic_without_a_placement() -> None:
    assert critic_module.host_critic(_parse(), actor_placement=None) is None


def test_the_rollout_finds_the_driver_s_critic_through_ray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Handle:
        class address:  # mirrors a Ray actor method
            @staticmethod
            def remote() -> str:
                return "http://node7:8200/"

    names: list[str] = []

    def get_actor(name: str) -> Any:
        names.append(name)
        return Handle()

    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(get_actor=get_actor, get=lambda ref: ref)
    )
    critic = critic_module.SlimeCritic()  # at import time: no Ray call yet
    assert names == []
    critic._http()
    assert names == [critic_module.CRITIC_ACTOR]
    assert critic._base_url == "http://node7:8200"
    asyncio.run(critic.aclose())


def test_an_external_critic_is_published_under_the_same_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published: dict[str, Any] = {}

    class Remote:
        def __init__(self, cls: Any) -> None:
            self.cls = cls

        def options(self, **options: Any) -> Any:
            def remote(*args: Any) -> Any:
                instance = self.cls(*args)
                published[options["name"]] = instance
                return SimpleNamespace(
                    address=SimpleNamespace(remote=lambda: instance.address())
                )

            return SimpleNamespace(remote=remote)

    monkeypatch.setitem(
        sys.modules,
        "ray",
        SimpleNamespace(remote=Remote, get=lambda ref: ref, kill=lambda actor: None),
    )
    host = critic_module.host_critic(
        _parse("--focus-critic", "external", "--focus-critic-url", "http://c:8200/"),
        actor_placement=None,
    )
    assert host is not None
    assert host.url == "http://c:8200"
    assert published[critic_module.CRITIC_ACTOR].address() == "http://c:8200"
    assert host.train() == {}  # it trains as each step closes


HOSTED = ("--focus-critic-model", "m", "--focus-critic-run-dir", "d")


@pytest.fixture
def hosting(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stand-ins for Ray's placement groups and the critic's Ray group."""
    seen: dict[str, Any] = {}

    def placement_group(bundles: list[dict[str, int]], strategy: str) -> Any:
        seen["placement"] = (bundles, strategy)
        return SimpleNamespace(ready=lambda: None)

    class Group:
        def __init__(self, group: Any, bundles: list[int], config: Any, **kw: Any):
            seen["group"] = {"bundles": bundles, "config": config, **kw}

    utils = ModuleType("slime.ray.utils")
    utils.add_default_ray_env_vars = lambda: {"K": "V"}  # type: ignore[attr-defined]
    ray_host = ModuleType("focus.services.critic.ray_host")
    ray_host.CriticGroup = Group  # type: ignore[attr-defined]
    pg = ModuleType("ray.util.placement_group")
    pg.placement_group = placement_group  # type: ignore[attr-defined]
    for name, module in {
        "slime.ray": ModuleType("slime.ray"),
        "slime.ray.utils": utils,
        "focus.services.critic.ray_host": ray_host,
        "ray": SimpleNamespace(get=lambda ref: ref),
        "ray.util": ModuleType("ray.util"),
        "ray.util.placement_group": pg,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_a_colocated_critic_takes_a_share_of_every_actor_gpu(
    hosting: dict[str, Any],
) -> None:
    args = _parse("--focus-critic", "colocated", *HOSTED)
    args.actor_num_nodes, args.actor_num_gpus_per_node = 2, 4
    actor_placement = ("actor group", [7, 6, 5, 4, 3, 2, 1, 0, 8, 9], ["ids"])
    critic_module.host_critic(args, actor_placement)
    group = hosting["group"]
    assert group["bundles"] == [7, 6, 5, 4, 3, 2, 1, 0]  # the actor's, in its order
    assert group["gpus_per_rank"] == critic_module.COLOCATED_GPU_SHARE
    assert group["deferred"] is True  # trains in its own turn
    assert group["config"].offload is True
    assert group["name"] == critic_module.CRITIC_ACTOR
    assert "placement" not in hosting  # no GPUs of its own


@pytest.mark.parametrize(
    ("nodes", "gpus", "strategy", "bundles"),
    [
        (1, 1, "PACK", [0]),
        (1, 4, "PACK", [0, 0, 0, 0]),
        (2, 2, "STRICT_SPREAD", [0, 0, 1, 1]),  # one bundle per node
    ],
)
def test_a_dedicated_critic_gets_a_group_of_its_own(
    hosting: dict[str, Any], nodes: int, gpus: int, strategy: str, bundles: list[int]
) -> None:
    args = _parse(
        "--focus-critic",
        "dedicated",
        *HOSTED,
        *("--focus-critic-num-nodes", str(nodes)),
        *("--focus-critic-num-gpus-per-node", str(gpus)),
    )
    critic_module.host_critic(args, actor_placement=None)
    assert hosting["placement"] == ([{"GPU": gpus, "CPU": gpus}] * nodes, strategy)
    group = hosting["group"]
    assert group["bundles"] == bundles
    assert group["gpus_per_rank"] == 1.0
    assert group["deferred"] is False  # trains as each step closes
    assert group["config"].offload is False
