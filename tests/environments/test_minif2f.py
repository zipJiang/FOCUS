# ruff: noqa: RUF001 -- Lean source is full of math Unicode by design
"""Offline tests for the miniF2F environment: no Lean toolchain or Mathlib needed.

The Lean side is a fake :class:`~focus.services.lean.LeanBackend`; what is under test
is parsing, screening, rendering, and the env's submit/retry/reward and failure
protocol. ``tests/services/test_lean_service.py`` covers the backends and HTTP layer;
``test_minif2f_lean.py`` the real REPL pool when a built checkout is available.
"""

from __future__ import annotations

import json

import pytest

from focus.backends import ChatCodec, Policy, PolicyFormat, QwenXMLDialect
from focus.environments.minif2f import (
    MiniF2FEnv,
    Problem,
    RunConfig,
    build_world,
    render,
    task_prompt,
)
from focus.environments.minif2f.dataset import parse
from focus.services.lean import (
    LeanError,
    Message,
    Refused,
    Result,
    SearchError,
    Sorry,
    Theorem,
    Verdict,
    screen,
)
from tests.helpers import FakeChatTokenizer, ScriptedGenerator

SOURCE = """\
import MiniF2F.ProblemImports

open scoped Nat
open scoped Real

/-- What is $1+1$? -/
theorem easy (x : ℕ) (h₀ : x = 1 + 1) : x = answer(2) := by
  sorry

theorem undocumented : (2 : ℤ) ∣ 4 := by
  norm_num

-- A retired variant, kept for reference:
/- theorem easy.variant (x : ℕ) : x = x := by
  rfl -/

/-- Uses polynomials. -/
open scoped Polynomial in
theorem poly (p : ℝ[X]) (h : p = 0) :
    p.eval 1 = 0 := by
  sorry

theorem binds (u : ℕ → ℝ) : let a := answer(2); u 0 = a ∨ u 0 = -a := by
  sorry

theorem binds.variants.letI (a : ℕ) :
    letI P : ℕ → Prop := answer(Nat.Prime)
    P a := by
  sorry
"""


def test_parse_masks_comments_and_keeps_prefixes() -> None:
    problems = {p.name: p for p in parse(SOURCE, "test")}
    assert set(problems) == {
        "easy",
        "undocumented",
        "poly",
        "binds",
        "binds.variants.letI",
    }
    assert problems["easy"].informal == "What is $1+1$?"
    assert problems["easy"].statement.endswith("x = answer(2)")
    assert problems["undocumented"].informal is None
    assert problems["undocumented"].statement == "theorem undocumented : (2 : ℤ) ∣ 4"
    assert problems["poly"].statement.startswith("open scoped Polynomial in\ntheorem")
    assert problems["poly"].informal == "Uses polynomials."
    assert problems["poly"].sorried.endswith(":= by\n  sorry")
    # A `let ... :=` inside the statement is not where the proof starts.
    assert problems["binds"].statement.endswith("u 0 = a ∨ u 0 = -a")
    assert problems["binds.variants.letI"].statement.endswith("    P a")


def test_parse_rejects_a_preamble_the_header_lacks() -> None:
    changed = SOURCE.replace("open scoped Real", "open scoped Real\nopen scoped Matrix")
    with pytest.raises(ValueError, match="open scoped Matrix"):
        parse(changed, "test")


@pytest.mark.parametrize(
    ("code", "allow_sorry", "refused"),
    [
        ("theorem t : True := by\n  trivial", False, None),
        ("theorem t : True := by\n  sorry", True, None),
        ("theorem t : True := by\n  sorry", False, "sorry"),
        ("-- sorry is only mentioned here\ntheorem t : True := trivial", False, None),
        ("import Mathlib\ntheorem t : True := trivial", True, "import"),
        ('#eval IO.println "x"', True, "meta"),
        ("run_cmd pure ()", True, "meta"),
        ('@[simp] local notation "π" => (0 : ℝ)', True, "syntax"),
        ('macro "t" : tactic => `(tactic| trivial)', True, "syntax"),
        ("axiom cheat : False", True, "axioms"),
        (
            "set_option debug.skipKernelTC true in\ntheorem t : True := trivial",
            True,
            "debug",
        ),
        ("theorem t : 2 + 2 = 4 := by native_decide", True, "native_decide"),
        # Names that merely contain a keyword are fine.
        ("theorem t (l : List ℕ) : l <+: l := List.prefix_refl l", False, None),
    ],
)
def test_screen(code: str, allow_sorry: bool, refused: str | None) -> None:
    reason = screen(code, allow_sorry=allow_sorry)
    if refused is None:
        assert reason is None
    else:
        assert reason is not None
        assert refused in reason


def test_render_orders_errors_goals_then_rest() -> None:
    result = Result(
        env=3,
        messages=(
            Message("warning", 1, 8, "declaration uses 'sorry'"),
            Message("info", 4, 2, "Try this: exact foo"),
            Message("error", 2, 4, "unsolved goals\n⊢ False"),
        ),
        sorries=(Sorry(5, 2, "x : ℕ\n⊢ x = 2"),),
    )
    text = render(result)
    assert text.startswith("1 error(s).")
    assert text.index("error at line 2") < text.index("goal at sorry, line 5")
    assert text.index("goal at sorry") < text.index("Try this")
    assert "declaration uses 'sorry'" not in text
    assert render(Result(env=1)).startswith("No errors and no sorry")


# --------------------------------------------------------------------- env protocol

PROBLEM = Problem("easy", "test", "theorem easy (x : ℕ) (h₀ : x = 2) : x = 2", "x=2")
GOOD = "theorem easy (x : ℕ) (h₀ : x = 2) : x = 2 := h₀"
BAD = "theorem easy (x : ℕ) (h₀ : x = 2) : x = 2 := by\n  simp"


class FakeBackend:
    """A LeanBackend with scripted answers; ``broken`` simulates infrastructure loss."""

    def __init__(self, *, broken: bool = False) -> None:
        self.checked: list[str] = []
        self.verified: list[str] = []
        self.broken = broken

    async def start(self) -> FakeBackend:
        return self

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> FakeBackend:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def check(self, code: str) -> Result:
        if self.broken:
            raise LeanError("every Lean worker failed")
        if "#eval" in code:
            raise Refused("meta commands are not allowed")
        self.checked.append(code)
        return Result(env=1, sorries=(Sorry(2, 2, "⊢ x = 2"),))

    async def verify(self, theorem: Theorem, code: str) -> Verdict:
        self.verified.append(code)
        if code == GOOD:
            return Verdict(True)
        return Verdict(
            False,
            "the code does not compile",
            Result(env=1, messages=(Message("error", 2, 2, "simp made no progress"),)),
        )

    async def prepare(self, theorems: object) -> dict[str, str]:
        return {}

    async def grep(self, pattern: str, path: str | None = None) -> str:
        if pattern.startswith("("):
            raise SearchError("regex parse error")
        return "Mathlib/Data/Nat/Basic.lean:1:theorem Nat.two_mul' ..."

    async def read(self, path: str, start: int = 1, lines: int = 80) -> str:
        return f"{path} lines {start}-{start} of 1\n{start}: theorem ..."


def call(name: str, **arguments: object) -> str:
    params = "\n".join(
        f"<parameter={key}>\n{value}\n</parameter>" for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"


def policy(*completions: str) -> tuple[Policy, ScriptedGenerator]:
    generator = ScriptedGenerator(completions, logprobs=-0.1)
    return (
        Policy(
            format=PolicyFormat("test", QwenXMLDialect(ChatCodec(FakeChatTokenizer()))),
            complete=generator.agenerate_tokens,
        ),
        generator,
    )


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


async def test_failed_submit_returns_feedback_then_pass_scores_one(
    backend: FakeBackend,
) -> None:
    pol, generator = policy(
        call("check", code="theorem easy (x : ℕ) (h₀ : x = 2) : x = 2 := by\n  sorry"),
        call("search", pattern=r"Nat\.two_mul"),
        call("search", pattern="(unclosed"),
        call("check", code='#eval IO.println "hi"'),
        call("submit", code=BAD),
        call("submit", code=GOOD),
    )
    world = build_world(PROBLEM, backend, RunConfig(policy=pol, max_steps=8))
    result = await world.agent.run_from(world.prompt, workspace=world.workspace)
    assert result.done
    assert result.reward == 1.0
    assert result.state.solved
    assert result.state.proof == GOOD
    assert result.state.checks == 2  # the refused #eval counts as a check call
    assert result.state.submissions == 2
    assert backend.verified == [BAD, GOOD]
    # Feedback reached the model: goals, search hits, model-facing errors, and the
    # failed submission's reason before its second try.
    last_prompt = "".join(map(chr, generator.prefixes[-1]))
    assert "goal at sorry, line 2" in last_prompt
    assert "Nat.two_mul'" in last_prompt
    assert "regex parse error" in last_prompt
    assert "meta commands are not allowed" in last_prompt
    assert "Verification failed: the code does not compile" in last_prompt
    assert "simp made no progress" in last_prompt


async def test_infrastructure_failure_aborts_instead_of_reaching_the_model() -> None:
    pol, generator = policy(call("check", code="theorem easy : True := trivial"))
    world = build_world(PROBLEM, FakeBackend(broken=True), RunConfig(policy=pol))
    with pytest.raises(RuntimeError, match="requeue"):
        await world.agent.run_from(world.prompt, workspace=world.workspace)
    assert generator.calls == 1  # the model never saw the failure


async def test_without_retry_a_failed_submit_ends_with_zero(
    backend: FakeBackend,
) -> None:
    pol, _ = policy(call("submit", code=BAD), call("submit", code=GOOD))
    world = build_world(
        PROBLEM, backend, RunConfig(policy=pol, max_steps=8, retry_submit=False)
    )
    result = await world.agent.run_from(world.prompt, workspace=world.workspace)
    assert result.done
    assert result.reward == 0.0
    assert result.state.verdict == "the code does not compile"


async def test_forced_final_turn_is_verified(backend: FakeBackend) -> None:
    pol, generator = policy(
        call("check", code="theorem easy : True := trivial"),
        call("check", code="theorem easy : True := trivial"),
        call("submit", code=GOOD),
    )
    world = build_world(PROBLEM, backend, RunConfig(policy=pol, max_steps=2))
    result = await world.agent.run_from(world.prompt, workspace=world.workspace)
    assert result.done
    assert result.reward == 1.0
    assert "step limit" in "".join(map(chr, generator.prefixes[-1]))


def test_task_prompt_shows_statement_and_scope() -> None:
    text = task_prompt(PROBLEM)
    assert "theorem easy (x : ℕ) (h₀ : x = 2) : x = 2 := by\n  sorry" in text
    assert "open scoped Real" in text
    assert "import" not in text.split("```lean")[-1]
    assert "x=2" in text
    assert "x=2" not in task_prompt(PROBLEM, show_informal=False)


def test_tool_schemas_are_plain_json() -> None:
    env = MiniF2FEnv(PROBLEM, FakeBackend())
    names = [s["function"]["name"] for s in env.schemas]
    assert names == ["check", "search", "read", "submit"]
    json.dumps(env.schemas)
