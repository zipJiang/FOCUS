# ruff: noqa: RUF001 -- Lean source is full of math Unicode by design
"""The miniF2F verifier against a real Lean REPL.

Skipped unless a built checkout exists: ``data/minif2f`` (``lake exe cache get`` and
``lake build MiniF2F.ProblemImports``) and ``data/repl/.lake/build/bin/repl`` (the
REPL at the same toolchain tag), or the paths in ``FOCUS_MINIF2F`` and
``FOCUS_LEAN_REPL``.
Slow: each worker imports Mathlib once.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from focus.environments.minif2f import Problem, load_problems, local_backend
from focus.services.lean import LeanTimeout

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(os.environ.get("FOCUS_MINIF2F", ROOT / "data/minif2f"))
REPL = Path(os.environ.get("FOCUS_LEAN_REPL", ROOT / "data/repl/.lake/build/bin/repl"))

pytestmark = pytest.mark.skipif(
    not (
        REPL.exists()
        and (PROJECT / ".lake/build/lib/lean/MiniF2F/ProblemImports.olean").exists()
    ),
    reason="needs a built miniF2F checkout and Lean REPL",
)

HEAD = (
    "theorem mathd_algebra_478 (b h v : ℝ) (h₀ : 0 < b ∧ 0 < h ∧ 0 < v) "
    "(h₁ : v = 1 / 3 * (b * h))\n    (h₂ : b = 30) (h₃ : h = 13 / 2) : v = 65"
)
PROOF = ":= by\n  rw [h₁, h₂, h₃]\n  norm_num"


def problem() -> Problem:
    return next(
        p for p in load_problems(PROJECT, "test") if p.name == "mathd_algebra_478"
    )


async def test_verifier_end_to_end() -> None:
    target = problem()
    async with local_backend(PROJECT, REPL, workers=2, timeout=30.0) as backend:
        verify = backend.verify

        checked = await backend.check(target.sorried)
        assert checked.ok
        assert len(checked.sorries) == 1
        assert "⊢ v = 65" in checked.sorries[0].goal

        passed = await verify(target, f"{HEAD} {PROOF}")
        assert passed.passed, passed.reason
        helper = "lemma aux (x : ℝ) : x = x := rfl\n\n"
        assert (await verify(target, f"{helper}{HEAD} {PROOF}")).passed

        weaker = HEAD.replace("v = 65", "v ≤ 65")
        changed = await verify(target, f"{weaker} := by\n  rw [h₁, h₂, h₃]; norm_num")
        assert "does not state the original theorem" in changed.reason

        renamed_binder = HEAD.replace("h₃ : h = 13 / 2", "hh : h = 13 / 2")
        renamed = await verify(target, f"{renamed_binder} {PROOF.replace('h₃', 'hh')}")
        # Alpha-equivalent: renaming a hypothesis states the same theorem.
        assert renamed.passed, renamed.reason

        cheat = await verify(target, f"{HEAD} := by\n  exact sorryAx _ false")
        assert "sorryAx" in cheat.reason

        missing = await verify(target, f"{HEAD.replace('478', '479')} {PROOF}")
        assert "no top-level declaration" in missing.reason

        as_def = await verify(target, f"{HEAD.replace('theorem', 'def')} {PROOF}")
        assert not as_def.passed

        broken = await verify(target, f"{HEAD} := by\n  simp")
        assert broken.reason == "the code does not compile"
        assert broken.result is not None
        assert broken.result.errors

        assert "sorry" in (await verify(target, target.sorried)).reason


async def test_timeout_replaces_the_worker() -> None:
    async with local_backend(PROJECT, REPL, workers=1, timeout=3.0) as backend:
        async with backend.pool.session() as worker:
            with pytest.raises(LeanTimeout):
                await worker.command("#eval IO.sleep 20000")
        # The pool restarts a worker in the background and keeps serving.
        assert (await backend.check("example : 1 + 1 = 2 := rfl")).ok
