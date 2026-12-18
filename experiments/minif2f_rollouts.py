"""Run concurrent miniF2F rollouts against a vLLM server (no compaction).

One shared Lean backend serves every rollout -- a local REPL pool, or Lean servers
given by ``--lean-url`` (``python -m focus.services.lean serve``); each problem gets
``--samples``
independent rollouts. Writes one JSON line per rollout (reward, tool usage, verdict,
and the full message transcript) and prints pass@1 / pass@k at the end.

    uv run python experiments/minif2f_rollouts.py \\
        --base-url http://gh113:8000/v1 --model Qwen/Qwen3.5-27B \\
        --served-model qwen3.5-27b --split valid --limit 16 --samples 2

The machine running this needs Lean workers (several GB of RAM each, mostly shared
Mathlib pages); run it on a compute node, not a login node.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time
from collections import defaultdict
from pathlib import Path

from focus.backends import VLLMPolicy
from focus.environments.minif2f import (
    Problem,
    RunConfig,
    build_world,
    load_problems,
    local_backend,
    remote_backend,
)
from focus.generation import SamplingParams
from focus.services.lean import LeanBackend

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--project", type=Path, default=ROOT / "data/minif2f")
    p.add_argument("--repl", type=Path, default=ROOT / "data/repl/.lake/build/bin/repl")
    p.add_argument("--base-url")
    p.add_argument("--model", help="HF id: tokenizer and dialect")
    p.add_argument("--served-model", default=None)
    p.add_argument("--split", choices=("test", "valid"), default="valid")
    p.add_argument("--names", nargs="*", default=None, help="only these problems")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=16, help="rollouts in flight")
    p.add_argument("--workers", type=int, default=8, help="local Lean REPL processes")
    p.add_argument(
        "--lean-url",
        action="append",
        default=[],
        help="Lean server URL (repeatable); default: a local pool",
    )
    p.add_argument("--lean-timeout", type=float, default=60.0)
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--max-tokens", type=int, default=16384, help="per turn")
    p.add_argument("--context-limit", type=int, default=131072)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--no-informal", action="store_true")
    p.add_argument("--no-retry-submit", action="store_true")
    p.add_argument("--prepare", action="store_true", help="elaborate all statements")
    p.add_argument(
        "--prepare-only", action="store_true", help="check statements, then exit"
    )
    p.add_argument("--out", type=Path, default=ROOT / "runs/minif2f/rollouts.jsonl")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="launch order shuffle; spreads a hard problem's samples over time",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep finished (problem, sample) rows in --out; run only the rest",
    )
    return p.parse_args()


def lean_backend(args: argparse.Namespace) -> LeanBackend:
    if args.lean_url:
        return remote_backend(args.lean_url)
    return local_backend(
        args.project, args.repl, workers=args.workers, timeout=args.lean_timeout
    )


async def prepare_only(args: argparse.Namespace, problems: list[Problem]) -> None:
    """Elaborate every reference statement; exit nonzero if any fails."""
    started = time.monotonic()
    async with lean_backend(args) as backend:
        logging.info("Lean pool ready in %.0fs", time.monotonic() - started)
        failures = await backend.prepare(problems)
    for name, error in failures.items():
        logging.error("%s: %s", name, error)
    print(
        f"{len(problems) - len(failures)}/{len(problems)} statements elaborate "
        f"({time.monotonic() - started:.0f}s)"
    )
    if failures:
        raise SystemExit(1)


async def main(args: argparse.Namespace) -> None:
    problems = load_problems(args.project, args.split)
    if args.names:
        problems = [p for p in problems if p.name in set(args.names)]
    problems = problems[: args.limit]
    if args.prepare_only:
        await prepare_only(args, problems)
        return
    if not (args.base_url and args.model):
        raise SystemExit("--base-url and --model are required for rollouts")
    policy = VLLMPolicy(
        model=args.model,
        served_model=args.served_model,
        base_url=args.base_url,
        api_key="EMPTY",
        timeout=3600,
    )
    config = RunConfig(
        policy=policy,
        max_steps=args.max_steps,
        retry_submit=not args.no_retry_submit,
        show_informal=not args.no_informal,
        sampling_params=SamplingParams(
            max_tokens=args.max_tokens, temperature=args.temperature
        ),
        context_limit=args.context_limit,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    async with lean_backend(args) as backend:
        logging.info("Lean pool ready in %.0fs", time.monotonic() - started)
        if args.prepare:
            failures = await backend.prepare(problems)
            logging.info("prepared %d statements", len(problems) - len(failures))
            for name, error in failures.items():
                logging.error("%s: %s", name, error)
        slots = asyncio.Semaphore(args.concurrency)
        rewards: dict[str, list[float]] = defaultdict(list)

        async def rollout(index: int, sample: int) -> dict[str, object]:
            problem = problems[index]
            async with slots:
                world = build_world(problem, backend, config)
                t0 = time.monotonic()
                try:
                    rs = await world.agent.run_from(
                        world.prompt, workspace=world.workspace
                    )
                except Exception as exc:  # recorded, not fatal to the batch
                    logging.exception("%s/%d failed", problem.name, sample)
                    return {"name": problem.name, "sample": sample, "error": repr(exc)}
            state = rs.state
            reward = float(state.solved)
            rewards[problem.name].append(reward)
            logging.info(
                "%-40s #%d reward=%.0f turns=%d checks=%d submits=%d %.0fs",
                problem.name, sample, reward, len(rs.turns), state.checks,
                state.submissions, time.monotonic() - t0,
            )  # fmt: skip
            return {
                "name": problem.name,
                "sample": sample,
                "reward": reward,
                "truncated": rs.truncated,
                "turns": len(rs.turns),
                "checks": state.checks,
                "submissions": state.submissions,
                "verdict": state.verdict,
                "proof": state.proof,
                "seconds": round(time.monotonic() - t0, 1),
                "messages": list(rs.messages),
            }

        finished: set[tuple[str, int]] = set()
        if args.resume and args.out.exists():
            for line in args.out.read_text().splitlines():
                row = json.loads(line)
                if "reward" in row:  # errored rollouts are retried
                    finished.add((row["name"], row["sample"]))
                    rewards[row["name"]].append(float(row["reward"]))
            kept = [
                line
                for line in args.out.read_text().splitlines()
                if "reward" in json.loads(line)
            ]
            args.out.write_text("".join(f"{line}\n" for line in kept))
            logging.info("resuming: %d rollouts already finished", len(finished))
        # Shuffled launch order: a hard problem's samples all grow to ~100k-token
        # contexts, so starting them together overflows the server's KV cache.
        pending = [
            (i, s)
            for i in range(len(problems))
            for s in range(args.samples)
            if (problems[i].name, s) not in finished
        ]
        random.Random(args.seed).shuffle(pending)
        jobs = [rollout(i, s) for i, s in pending]
        with args.out.open("a" if args.resume else "w") as out:
            for done in asyncio.as_completed(jobs):
                out.write(json.dumps(await done, ensure_ascii=False, default=str))
                out.write("\n")
                out.flush()
    if rewards:
        pass1 = sum(sum(r) / len(r) for r in rewards.values()) / len(rewards)
        passk = sum(max(r) for r in rewards.values()) / len(rewards)
        print(
            f"{len(rewards)} problems x {args.samples}: pass@1={pass1:.3f} "
            f"pass@{args.samples}={passk:.3f}  ({time.monotonic() - started:.0f}s)"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    asyncio.run(main(parse_args()))
