"""miniF2F (google-deepmind/miniF2F, Lean 4) with Mathlib search and a REPL pool.

One-time setup -- the miniF2F checkout and a matching Lean REPL under the
git-ignored ``data/`` -- is in ``focus/services/lean/README.md`` ("Build a project").

Then, on one event loop::

    backend = local_backend(Path("data/minif2f"),
                            Path("data/repl/.lake/build/bin/repl"), workers=16)
    # or, across nodes: remote_backend(["http://cpu-node-1:8100", ...])
    async with backend:
        problems = load_problems(Path("data/minif2f"), "valid")
        assert not await backend.prepare(problems)   # every statement elaborates
        world = build_world(problems[0], backend, RunConfig(policy=...))
        rollout = await world.agent.run_from(world.prompt, workspace=world.workspace)

Serving Lean to Ray rollouts on many nodes: ``focus/services/lean/README.md``.
``experiments/minif2f_rollouts.py`` drives concurrent rollouts against a vLLM server.
"""

from .dataset import HEADER, Problem, load_problems
from .environment import (
    PASSED,
    MiniF2FEnv,
    ProofState,
    RunConfig,
    World,
    build_world,
    local_backend,
    remote_backend,
    render,
    task_prompt,
)

__all__ = [
    "HEADER",
    "PASSED",
    "MiniF2FEnv",
    "Problem",
    "ProofState",
    "RunConfig",
    "World",
    "build_world",
    "load_problems",
    "local_backend",
    "remote_backend",
    "render",
    "task_prompt",
]
