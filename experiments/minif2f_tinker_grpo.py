"""Asynchronous GRPO on miniF2F through Tinker, with held-out evaluation.

Train on one split (default ``valid``) for one epoch and evaluate on another (``test``).
Each problem is one GRPO group: ``--group-size`` independent rollouts from the root
(FOCUS's root-only branching: ``Search([Phase(Fifo(), G, max_children=G)])`` with the
``Grpo`` estimator; the append-only context makes the root the only branch point).

Asynchrony: collection never stops. Up to ``--groups-ahead`` problems are being
collected or waiting at any time; the learner takes ``--batch-groups`` finished groups
per step (FOCUS's ``update_actor``: PPO, ratio clip 0.8/1.2), publishes new weights, and
collections launched afterwards are tagged with the new learner step. On a SkyRL server
with ``colocate_all: false`` sample requests bypass the training engine, so generation
continues while the learner updates; vLLM's per-token logprobs are the behavior policy
for the PPO ratio. Every turn of a trajectory is routed to one vLLM engine (stable
Tinker ``seq_id``), so multi-turn prompts hit that engine's prefix cache.

    python experiments/minif2f_tinker_grpo.py train --run-dir RUN \\
        --base-url http://HEAD:8000 --lean-url http://NODE:8100 ... --group-size 8
    python experiments/minif2f_tinker_grpo.py eval-base --run-dir RUN ...

Writes ``RUN/steps.jsonl`` (one line per learner step), ``RUN/rollouts.jsonl`` (every
training rollout), ``RUN/eval_<label>.jsonl`` (test rollouts) and ``RUN/summary.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tinker
from tinker import types as ttypes
from tinker.lib.api_future_impl import _APIFuture
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType

from focus.collector import Collector
from focus.environments.minif2f import (
    Problem,
    RunConfig,
    build_world,
    load_problems,
    remote_backend,
)
from focus.estimation.grpo import Grpo
from focus.generation import SamplingParams
from focus.generation.tinker import TinkerPolicy
from focus.integrations.tinker import PPO_CLIP, update_actor
from focus.preparation.records import LANE_KEY
from focus.priority import Fifo
from focus.scheduler.core.tree import SchedulerView
from focus.search import Phase, Search

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("grpo")


# --------------------------------------------------------------------------- policy


class StickyTinkerPolicy(TinkerPolicy):
    """A ``TinkerPolicy`` that pins each trajectory's turns to one inference engine.

    The SDK bumps ``seq_id`` on every ``sample`` call, so consecutive turns of one
    rollout hash to arbitrary vLLM engines and re-prefill the whole context. Here a
    rollout's first turn is routed at random (load balance; the shared prompt is short)
    and every later turn by the prompt plus the first 64 sampled tokens -- stable across
    the trajectory's later turns, distinct between trajectories. Use :meth:`fresh` per
    problem: the root prompt length is learned from the first (shortest) request.
    """

    _ANCHOR = 64

    def __init__(self, sampling_client: Any, *, model: str) -> None:
        super().__init__(sampling_client, model=model)
        self._holder = sampling_client.holder
        self._session = sampling_client._sampling_session_id
        self._root_len: int | None = None

    def fresh(self) -> StickyTinkerPolicy:
        clone = copy.copy(self)
        clone._root_len = None
        return clone

    def _seq_id(self, prefix: Sequence[int]) -> int:
        n = len(prefix)
        if self._root_len is None or n < self._root_len:
            self._root_len = n
        if n <= self._root_len:
            # First turn: spread the group's rollouts over engines (the shared prompt
            # is short; pinning a whole group to one engine idles the others).
            return random.randrange(900_000_000)
        key = prefix[: self._root_len + self._ANCHOR]
        digest = hashlib.blake2b(repr(tuple(key)).encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") % 900_000_000  # stays in the 1B block

    async def agenerate_tokens(self, prefix_tokens, sampling_params=None):  # type: ignore[override]
        params, prefix, kwargs = self._sample_request(prefix_tokens, sampling_params)
        request = ttypes.SampleRequest(
            sampling_session_id=self._session,
            seq_id=self._seq_id(prefix),
            num_samples=1,
            prompt=kwargs["prompt"],
            sampling_params=kwargs["sampling_params"],
            prompt_logprobs=kwargs["include_prompt_logprobs"],
            topk_prompt_logprobs=kwargs["topk_prompt_logprobs"],
        )
        response = None
        for attempt in range(4):
            try:
                future = self._holder.run_coroutine_threadsafe(self._dispatch(request))
                response = await asyncio.wrap_future(future.future())
                break
            except (
                tinker.APIConnectionError,
                tinker.APITimeoutError,
                tinker.InternalServerError,
            ) as exc:
                if attempt == 3:
                    raise
                log.warning("sample retry %d after %r", attempt + 1, exc)
                await asyncio.sleep(2.0 * (attempt + 1))
        return self._parse_response(response, prefix, params)

    async def _dispatch(self, request: Any) -> Any:
        start = time.time()
        with self._holder.aclient(ClientConnectionPoolType.SAMPLE) as client:
            untyped = await client.sampling.asample(request=request, max_retries=0)
        return await _APIFuture(
            ttypes.SampleResponse,
            self._holder,
            untyped,
            request_start_time=start,
            request_type="Sample",
        )


# ------------------------------------------------------------------------- rollouts


def run_config(policy: StickyTinkerPolicy, args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        policy=policy,
        max_steps=args.max_turns,
        call_budget=args.max_turns,  # no compaction: the turn cap is what binds
        sampling_params=SamplingParams(
            max_tokens=args.max_tokens, temperature=args.temperature, logprobs=1
        ),
        context_limit=args.context_limit,
    )


def rollout_summary(rs: Any) -> dict[str, Any]:
    state = rs.state
    last = rs.turns[-1] if rs.turns else None
    tokens = (len(last.prefix) + len(last.tokens)) if last is not None else 0
    return {
        "reward": float(state.solved),
        "turns": len(rs.turns),
        "truncated": bool(rs.truncated),
        "checks": state.checks,
        "submissions": state.submissions,
        "tokens": tokens,
        "verdict": state.verdict,
        "proof": state.proof,
    }


async def collect_group(
    problem: Problem,
    base_policy: StickyTinkerPolicy,
    backend: Any,
    args: argparse.Namespace,
    *,
    index: int,
    behavior_step: int,
) -> dict[str, Any]:
    """Collect one problem's GRPO group of root rollouts and their actor records."""
    t0 = time.monotonic()
    world = build_world(problem, backend, run_config(base_policy.fresh(), args))
    collector = Collector(
        world.agent,
        search=Search(
            [Phase(Fifo(), args.group_size, max_children=args.group_size)],
            max_concurrency=args.group_size,
        ),
        estimator=Grpo(),
    )
    out: dict[str, Any] = {
        "name": problem.name,
        "index": index,
        "behavior_step": behavior_step,
        "records": [],
        "rollouts": [],
        "error": None,
    }
    try:
        async with collector:
            tree = await collector.search(world.prompt, workspace=world.workspace)
        view = SchedulerView(tree)
        out["rollouts"] = [rollout_summary(node.payload) for node in view.terminals()]
        out["failures"] = int(tree.stats.get("failures", 0))
        batch = collector.prepare(tree)
        records = batch.to_records(index, min_abs_advantage=1e-6)
        out["records"] = [r for r in records if r["metadata"][LANE_KEY] == "actor"]
    except Exception as exc:  # recorded; the group is dropped from training
        log.exception("group %s failed", problem.name)
        out["error"] = repr(exc)
    out["seconds"] = round(time.monotonic() - t0, 1)
    return out


async def evaluate(
    label: str,
    policy: StickyTinkerPolicy,
    problems: Sequence[Problem],
    backend: Any,
    args: argparse.Namespace,
    run_dir: Path,
) -> dict[str, Any]:
    """``--eval-samples`` independent rollouts per problem; pass@1 and pass@k."""
    slots = asyncio.Semaphore(args.eval_concurrency)
    rewards: dict[str, list[float]] = defaultdict(list)
    errors = 0
    t0 = time.monotonic()

    async def one(problem: Problem, sample: int) -> dict[str, Any]:
        async with slots:
            world = build_world(problem, backend, run_config(policy.fresh(), args))
            started = time.monotonic()
            try:
                rs = await world.agent.run_from(world.prompt, workspace=world.workspace)
            except Exception as exc:
                log.exception("eval %s/%d failed", problem.name, sample)
                return {"name": problem.name, "sample": sample, "error": repr(exc)}
            row = {"name": problem.name, "sample": sample, **rollout_summary(rs)}
            row["seconds"] = round(time.monotonic() - started, 1)
            row["messages"] = list(rs.messages)
            return row

    path = run_dir / f"eval_{label}.jsonl"
    done: set[tuple[str, int]] = set()
    if args.resume_eval and path.exists():
        for line in path.open():
            row = json.loads(line)
            if "error" not in row:  # failed rollouts are retried
                done.add((row["name"], row["sample"]))
                rewards[row["name"]].append(row["reward"])
        log.info("eval %s: resuming, %d rollouts already done", label, len(done))
    jobs = [
        one(p, s)
        for p in problems
        for s in range(args.eval_samples)
        if (p.name, s) not in done
    ]
    with path.open("a" if args.resume_eval else "w") as fh:
        for done in asyncio.as_completed(jobs):
            row = await done
            if "error" in row:
                errors += 1
            else:
                rewards[row["name"]].append(row["reward"])
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
    scored = [r for r in rewards.values() if r]
    result = {
        "label": label,
        "problems": len(problems),
        "samples": args.eval_samples,
        "scored_problems": len(scored),
        "errors": errors,
        "pass@1": sum(sum(r) / len(r) for r in scored) / max(len(scored), 1),
        f"pass@{args.eval_samples}": sum(max(r) for r in scored) / max(len(scored), 1),
        "seconds": round(time.monotonic() - t0, 1),
    }
    log.info("EVAL %s", result)
    with (run_dir / "evals.jsonl").open("a") as fh:
        fh.write(json.dumps(result) + "\n")
    return result


# --------------------------------------------------------------------------- learner


async def publish(training_client: Any, model: str) -> StickyTinkerPolicy:
    sampler = await asyncio.to_thread(
        training_client.save_weights_and_get_sampling_client
    )
    return await asyncio.to_thread(StickyTinkerPolicy, sampler, model=model)


async def probe_long_sequence(training_client: Any, tokens: int, vocab: int) -> float:
    """One forward/backward on a ``tokens``-long sequence with zero advantages.

    Zero advantages give zero gradients, so nothing is learned; it checks that the
    longest trajectory the context limit allows fits in training memory before any
    real data depends on it.
    """
    rng = random.Random(0)
    data = []
    for _ in range(2):  # one per data-parallel rank: a padded-only rank deadlocks
        ids = [rng.randrange(1000, vocab - 1000) for _ in range(tokens)]
        data.append(
            ttypes.Datum(
                model_input=ttypes.ModelInput.from_ints(ids[:-1]),
                loss_fn_inputs={
                    "target_tokens": ids[1:],
                    "logprobs": [-1.0] * (tokens - 1),
                    "advantages": [0.0] * (tokens - 1),
                },
            )
        )
    t0 = time.monotonic()
    future = await training_client.forward_backward_async(
        data, loss_fn="ppo", loss_fn_config=dict(PPO_CLIP)
    )
    await future.result_async()
    return time.monotonic() - t0


def balance_for_dp(
    records: list[dict[str, Any]], dp_size: int
) -> tuple[list[dict[str, Any]], list[int]]:
    """Order records so each data-parallel rank's contiguous share has similar tokens.

    SkyRL gives each rank an equal count of contiguous records. Long trajectories
    can leave one rank with most of the tokens while the rest wait at the gradient
    all-reduce. Assign the longest records first to the lightest rank with room.
    """
    if dp_size <= 1 or not records:
        return records, [sum(len(r["tokens"]) for r in records)]
    per_rank = len(records) // dp_size
    bins: list[list[dict[str, Any]]] = [[] for _ in range(dp_size)]
    loads = [0] * dp_size
    for record in sorted(records, key=lambda r: len(r["tokens"]), reverse=True):
        open_bins = [i for i in range(dp_size) if len(bins[i]) < per_rank]
        target = min(open_bins, key=lambda i: loads[i])
        bins[target].append(record)
        loads[target] += len(record["tokens"])
    return [r for b in bins for r in b], loads


def describe_groups(groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rollouts = [r for g in groups for r in g["rollouts"]]
    records = [r for g in groups for r in g["records"]]
    lengths = [len(r["tokens"]) for r in records]
    trained_tokens = [sum(r["loss_mask"]) for r in records]
    advs = [abs(r["reward"]) for r in records]
    solved = [
        g for g in groups if g["rollouts"] and all(r["reward"] for r in g["rollouts"])
    ]
    unsolved = [
        g
        for g in groups
        if g["rollouts"] and not any(r["reward"] for r in g["rollouts"])
    ]
    return {
        "groups": len(groups),
        "group_errors": sum(1 for g in groups if g["error"]),
        "rollouts": len(rollouts),
        "rollout_failures": sum(g.get("failures", 0) for g in groups),
        "solve_rate": statistics.fmean(r["reward"] for r in rollouts)
        if rollouts
        else None,
        "groups_all_solved": len(solved),
        "groups_none_solved": len(unsolved),
        "groups_with_signal": sum(1 for g in groups if g["records"]),
        "truncated_rate": statistics.fmean(r["truncated"] for r in rollouts)
        if rollouts
        else None,
        "turns_mean": statistics.fmean(r["turns"] for r in rollouts)
        if rollouts
        else None,
        "turns_max": max((r["turns"] for r in rollouts), default=None),
        "rollout_tokens_mean": statistics.fmean(r["tokens"] for r in rollouts)
        if rollouts
        else None,
        "rollout_tokens_max": max((r["tokens"] for r in rollouts), default=None),
        "records": len(records),
        "record_tokens_sum": sum(lengths),
        "record_tokens_max": max(lengths, default=None),
        "trained_tokens_sum": sum(trained_tokens),
        "abs_advantage_mean": statistics.fmean(advs) if advs else None,
        "group_seconds_mean": statistics.fmean(g["seconds"] for g in groups)
        if groups
        else None,
        "group_seconds_max": max((g["seconds"] for g in groups), default=None),
    }


async def train(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    train_problems = load_problems(args.project, args.train_split)[: args.train_limit]
    random.Random(args.seed).shuffle(train_problems)
    test_problems = load_problems(args.project, args.test_split)[: args.test_limit]
    if args.resume_names:
        done = set(Path(args.resume_names).read_text().split())
        train_problems = [p for p in train_problems if p.name not in done]
        log.info(
            "resuming: %d problems already trained, %d left",
            len(done),
            len(train_problems),
        )

    service = tinker.ServiceClient(base_url=args.base_url)
    training_client = await service.create_lora_training_client_async(
        base_model=args.model, rank=args.lora_rank
    )
    log.info("training client ready (LoRA rank %d)", args.lora_rank)
    if args.resume_state:
        await asyncio.to_thread(
            lambda: training_client.load_state_with_optimizer(
                args.resume_state
            ).result()
        )
        log.info("loaded weights and optimizer state from %s", args.resume_state)
    if args.probe_tokens:
        vocab = len(training_client.get_tokenizer())
        seconds = await probe_long_sequence(training_client, args.probe_tokens, vocab)
        log.info(
            "long-sequence probe: %d tokens forward_backward in %.0fs",
            args.probe_tokens,
            seconds,
        )

    async with remote_backend(args.lean_url) as backend:
        failures = await backend.prepare([*train_problems, *test_problems])
        for name, error in failures.items():
            log.error("statement %s does not elaborate: %s", name, error)
        policy = await publish(training_client, args.model)

        step = args.step_offset
        steps_total = step + math.ceil(len(train_problems) / args.batch_groups)
        next_index = 0
        inflight: set[asyncio.Task[dict[str, Any]]] = set()
        ready: list[dict[str, Any]] = []
        started = time.monotonic()
        rollouts_fh = (run_dir / "rollouts.jsonl").open("a")
        steps_fh = (run_dir / "steps.jsonl").open("a")

        def launch() -> None:
            nonlocal next_index
            # Count only collecting groups. A group holds its slot until its slowest
            # rollout ends, so counting finished groups too starves the engines.
            # ``max_pending`` bounds the backlog (and so the policy lag) on top.
            while (
                next_index < len(train_problems)
                and len(inflight) < args.groups_ahead
                and len(inflight) + len(ready) < args.max_pending
            ):
                task = asyncio.create_task(
                    collect_group(
                        train_problems[next_index], policy, backend, args,
                        index=next_index, behavior_step=step,
                    )
                )  # fmt: skip
                inflight.add(task)
                next_index += 1

        launch()
        while step < steps_total:
            need = min(
                args.batch_groups,
                len(train_problems) - (step - args.step_offset) * args.batch_groups,
            )
            t_wait = time.monotonic()
            while len(ready) < need:
                done, _ = await asyncio.wait(
                    inflight, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    inflight.discard(task)
                    group = task.result()
                    ready.append(group)
                    for i, r in enumerate(group["rollouts"]):
                        rollouts_fh.write(
                            json.dumps(
                                {
                                    "name": group["name"],
                                    "sample": i,
                                    "behavior_step": group["behavior_step"],
                                    "learner_step_at_finish": step,
                                    **r,
                                },
                                default=str,
                            )
                            + "\n"
                        )
                    rollouts_fh.flush()
                launch()
            wait_seconds = time.monotonic() - t_wait
            batch, ready = ready[:need], ready[need:]
            report = {"step": step, "segment": args.segment, **describe_groups(batch)}
            report["problems"] = [g["name"] for g in batch]
            report["policy_lag"] = [step - g["behavior_step"] for g in batch]
            report["wait_seconds"] = round(wait_seconds, 1)
            records = [r for g in batch for r in g["records"]]
            # SkyRL pads batches with loss-masked copies. A rank receiving only
            # padding can deadlock the step (observed with DP=2). Drop the records
            # with the smallest absolute advantage to keep a multiple of --dp-size.
            surplus = len(records) % args.dp_size
            if surplus:
                records.sort(key=lambda r: abs(r["reward"]), reverse=True)
                report["dropped_for_dp_alignment"] = [
                    abs(r["reward"]) for r in records[-surplus:]
                ]
                records = records[:-surplus]
            records, report["dp_token_split"] = balance_for_dp(records, args.dp_size)
            t_train = time.monotonic()
            if records:
                result = await update_actor(
                    training_client, records, learning_rate=args.lr,
                    loss_fn="ppo", loss_fn_config=PPO_CLIP,
                )  # fmt: skip
                report["metrics"] = dict(getattr(result, "metrics", {}) or {})
                report["optimizer_step"] = True
            else:
                report["optimizer_step"] = False
            report["train_seconds"] = round(time.monotonic() - t_train, 1)
            step += 1
            t_pub = time.monotonic()
            policy = await publish(training_client, args.model)
            report["publish_seconds"] = round(time.monotonic() - t_pub, 1)
            report["inflight_after"] = len(inflight)
            report["elapsed_seconds"] = round(time.monotonic() - started, 1)
            launch()
            if args.ckpt_every and (step % args.ckpt_every == 0 or step == steps_total):
                t_ck = time.monotonic()
                saved = await asyncio.to_thread(
                    lambda step=step: training_client.save_state(
                        f"step{step:04d}"
                    ).result()
                )
                report["checkpoint"] = getattr(saved, "path", str(saved))
                report["checkpoint_seconds"] = round(time.monotonic() - t_ck, 1)
            log.info(
                "STEP %s",
                json.dumps(
                    {k: v for k, v in report.items() if k != "metrics"}, default=str
                ),
            )
            steps_fh.write(json.dumps(report, default=str) + "\n")
            steps_fh.flush()

        epoch_seconds = time.monotonic() - started
        summary: dict[str, Any] = {
            "steps": step,
            "epoch_seconds": round(epoch_seconds, 1),
        }
        if not args.skip_eval:
            summary["eval"] = await evaluate(
                f"step{step:04d}", policy, test_problems, backend, args, run_dir
            )
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        log.info("DONE %s", summary)


async def eval_base(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    test_problems = load_problems(args.project, args.test_split)[: args.test_limit]
    service = tinker.ServiceClient(base_url=args.base_url)
    sampler = await service.create_sampling_client_async(base_model=args.model)
    policy = await asyncio.to_thread(StickyTinkerPolicy, sampler, model=args.model)
    async with remote_backend(args.lean_url) as backend:
        await backend.prepare(test_problems)
        await evaluate("base", policy, test_problems, backend, args, run_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=("train", "eval-base"))
    p.add_argument("--run-dir", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--lean-url", action="append", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-27B")
    p.add_argument("--project", type=Path, default=ROOT / "data/minif2f")
    p.add_argument("--train-split", default="valid")
    p.add_argument("--test-split", default="test")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--test-limit", type=int, default=None)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument(
        "--batch-groups", type=int, default=8, help="groups per learner step"
    )
    p.add_argument(
        "--groups-ahead", type=int, default=16, help="groups collecting at once"
    )
    p.add_argument(
        "--max-pending",
        type=int,
        default=32,
        help="collecting + finished-but-untrained groups",
    )
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--max-tokens", type=int, default=16384, help="per turn")
    p.add_argument("--context-limit", type=int, default=122880)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--dp-size", type=int, default=2, help="server's data-parallel size")
    p.add_argument("--probe-tokens", type=int, default=0)
    p.add_argument("--ckpt-every", type=int, default=8)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--eval-concurrency", type=int, default=128)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--resume-state", default=None, help="tinker:// state to load (with optimizer)"
    )
    p.add_argument(
        "--resume-names", default=None, help="file of already-trained problem names"
    )
    p.add_argument("--step-offset", type=int, default=0)
    p.add_argument(
        "--segment", type=int, default=0, help="process restart index (for audit)"
    )
    p.add_argument(
        "--resume-eval",
        action="store_true",
        help="append to an eval file, skipping done rollouts",
    )
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("httpx", "tinker", "focus.search", "focus.scheduler"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = parse_args()
    # The launcher sees setsid's PID. Record our own PID for liveness checks.
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.run_dir) / f"{args.mode}.pid").write_text(f"{os.getpid()}\n")
    asyncio.run(train(args) if args.mode == "train" else eval_base(args))
