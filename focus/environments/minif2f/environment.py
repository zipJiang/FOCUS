"""miniF2F: prove one competition theorem in Lean 4, with Mathlib search.

Four tools, in the shape of the pb.py / lean-lsp-mcp loop but typed instead of a shell:

* ``check(code)`` -- elaborate code on the benchmark header; errors, and the goal at
  every ``sorry``. Exploration tactics (``exact?``, ``apply?``, ``simp?``, ``#check``)
  run inside it, so they need no tools of their own.
* ``search(pattern, path)`` / ``read(path, start, lines)`` -- ripgrep and line reads
  over Mathlib's sources.
* ``submit(code)`` -- the terminal tool. It is verified *before* the episode ends:
  a pass ends it with reward 1; a failure (by default) returns the reason and lets the
  agent continue, as pb.py's ``completed()`` does. On the final, forced turn a failed
  submission simply scores 0.

All Lean work goes through one :class:`~focus.services.lean.LeanBackend` shared by
every concurrent rollout: :func:`local_backend` (a REPL pool in this process) or
:func:`remote_backend` (HTTP to ``python -m focus.services.lean serve`` on CPU nodes,
for Ray rollouts across nodes). An environment is a cheap per-rollout view of one
problem. The verdict is recorded on the task state (never on the env), so forks and
folds carry it correctly. Infrastructure failures are never shown to the model: the
step raises and the rollout is dropped or requeued.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from focus.context.base import AppendOnly
from focus.generation import Policy, SamplingParams
from focus.generation.dialects import ToolCall, ToolTurn
from focus.harness import (
    Agent,
    BaseTool,
    NullWorkspace,
    RoundBudget,
    StepResult,
    ToolEnv,
    ToolError,
    Workspace,
)
from focus.harness.tools.dispatch import tool_reply
from focus.harness.tools.submission import Submission, SubmitTool
from focus.services.lean import (
    LeanBackend,
    LeanError,
    LeanTimeout,
    LocalBackend,
    Refused,
    RemoteBackend,
    Result,
    SearchError,
)
from focus.services.lean.mathlib import GREP_HITS, READ_LINES

from .dataset import HEADER, Problem

PASSED = "passed"

#: Per-message and total characters of Lean output shown to the model.
MESSAGE_CHARS = 1500
OUTPUT_CHARS = 8000


# --------------------------------------------------------------------------- backend


def local_backend(
    project: Path, repl: Path, *, workers: int = 8, timeout: float = 60.0, **pool: Any
) -> LocalBackend:
    """A REPL pool in this process, on the miniF2F header (one process, one node)."""
    return LocalBackend.create(
        project, repl, header=HEADER, workers=workers, timeout=timeout, **pool
    )


def remote_backend(urls: str | list[str], **client: Any) -> RemoteBackend:
    """HTTP to Lean servers started with ``--header-object
    focus.environments.minif2f:HEADER``; :meth:`~RemoteBackend.start` checks that."""
    return RemoteBackend(urls, header=HEADER, **client)


# --------------------------------------------------------------------------- rendering


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def render(result: Result) -> str:
    """Lean's feedback for the model: errors first, then open goals, then the rest."""
    errors = result.errors
    others = [
        m
        for m in result.messages
        if m.severity != "error" and "declaration uses 'sorry'" not in m.text
    ]
    if errors:
        head = f"{len(errors)} error(s)"
    elif result.sorries:
        head = f"No errors; {len(result.sorries)} sorry placeholder(s) remain"
    else:
        head = "No errors and no sorry: the proof is complete"
    blocks = [head + "."]
    blocks += [
        f"error at line {m.line}, col {m.column}:\n{_clip(m.text, MESSAGE_CHARS)}"
        for m in errors
    ]
    blocks += [
        f"goal at sorry, line {s.line}, col {s.column}:\n{_clip(s.goal, MESSAGE_CHARS)}"
        for s in result.sorries
    ]
    blocks += [
        f"{m.severity} at line {m.line}, col {m.column}:\n"
        + _clip(m.text, MESSAGE_CHARS)
        for m in others
    ]
    text = "\n\n".join(blocks)
    if len(text) > OUTPUT_CHARS:
        text = text[:OUTPUT_CHARS] + "\n…[output truncated; fix the first errors first]"
    return text


# --------------------------------------------------------------------------- tools

_CODE = {
    "type": "string",
    "description": "Lean 4 source without imports (they are already in place)",
}


class _LeanTool(BaseTool):
    """A tool backed by Lean; remembers an infrastructure fault for the env."""

    def __init__(self, backend: LeanBackend) -> None:
        self.backend = backend
        #: Set when the backend failed (not the model): the env aborts the rollout.
        self.failure: BaseException | None = None

    async def _run(self, work: Any) -> str:
        try:
            text: str = await work
        except (Refused, SearchError) as exc:
            raise ToolError(str(exc)) from exc
        except LeanTimeout as exc:
            return f"{exc}. Simplify the slow step (e.g. a large `decide`/`norm_num`)."
        except LeanError as exc:
            self.failure = exc
            raise
        return text


class CheckTool(_LeanTool):
    name = "check"
    description = (
        "Compile Lean 4 code against Mathlib and report errors, warnings, and the goal "
        "at every `sorry`. Imports and `open scoped Nat Real` are already in place; do "
        "not write `import`. Each call starts from a clean environment, so include any "
        "helper lemmas every time. Line numbers refer to your code. Use `sorry` "
        "placeholders to see the goals a proof sketch leaves, and exploration tactics "
        "(`exact?`, `apply?`, `simp?`, `#check name`) to find lemmas."
    )
    parameters = {
        "type": "object",
        "properties": {"code": _CODE},
        "required": ["code"],
        "additionalProperties": False,
    }

    async def call(self, params: str | dict[str, Any], **kwargs: Any) -> str:
        code = self.verify_args(params)["code"]

        async def work() -> str:
            return render(await self.backend.check(code))

        return await self._run(work())


class SearchTool(_LeanTool):
    name = "search"
    description = (
        "Search Mathlib source files with a regular expression (ripgrep syntax). "
        f"Returns up to {GREP_HITS} `path:line: text` matches. Search for part of a "
        "lemma name (e.g. `theorem Nat\\.mod_two_eq`) or a distinctive piece of its "
        "statement, then `read` around a hit to see the exact form."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "regular expression"},
            "path": {
                "type": "string",
                "description": "restrict to a directory or file under Mathlib/, "
                "e.g. Mathlib/NumberTheory",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    }

    async def call(self, params: str | dict[str, Any], **kwargs: Any) -> str:
        args = self.verify_args(params)
        return await self._run(self.backend.grep(args["pattern"], args.get("path")))


class ReadTool(_LeanTool):
    name = "read"
    description = (
        f"Read up to {READ_LINES} numbered lines of a Mathlib source file, e.g. to see "
        "a lemma's exact statement and hypotheses after `search` finds it."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "file under Mathlib/"},
            "start": {"type": "integer", "minimum": 1, "default": 1},
            "lines": {
                "type": "integer",
                "minimum": 1,
                "maximum": READ_LINES,
                "default": READ_LINES,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    async def call(self, params: str | dict[str, Any], **kwargs: Any) -> str:
        args = self.verify_args(params)
        return await self._run(
            self.backend.read(
                args["path"], args.get("start", 1), args.get("lines", READ_LINES)
            )
        )


class ProofSubmit(SubmitTool):
    def __init__(self, name: str, *, retry: bool) -> None:
        outcome = (
            "If verification fails you get the reason and may continue."
            if retry
            else "This ends the task whether or not the proof is accepted."
        )
        super().__init__(
            field="code",
            description=(
                f"Submit a complete proof for verification: Lean code declaring "
                f"`theorem {name}` with exactly the given statement, optionally "
                "preceded by helper lemmas. It must compile with no `sorry`. "
                f"If it passes, the task ends successfully. {outcome}"
            ),
            parameters={
                "type": "object",
                "properties": {"code": _CODE},
                "required": ["code"],
                "additionalProperties": False,
            },
        )

    def verify_args(self, params: Any) -> dict[str, Any]:
        args = super().verify_args(params)
        if not isinstance(args.get("code"), str) or not args["code"].strip():
            raise ToolError("code must be non-empty Lean source")
        return {"code": args["code"]}


# --------------------------------------------------------------------------- env


@dataclass(frozen=True)
class ProofState(RoundBudget):
    checks: int = 0
    submissions: int = 0
    #: The latest submitted code, and its verdict (``PASSED`` or the failure reason).
    proof: str | None = None
    verdict: str | None = None
    compaction_failure: tuple[str, ...] = ()

    @property
    def solved(self) -> bool:
        return self.verdict == PASSED


class MiniF2FEnv(ToolEnv[ProofState]):
    def __init__(
        self,
        problem: Problem,
        backend: LeanBackend,
        *,
        call_budget: int = 20,
        retry_submit: bool = True,
    ) -> None:
        if call_budget < 1:
            raise ValueError("call_budget must be positive")
        self.problem = problem
        self.backend = backend
        self.retry_submit = retry_submit
        self._call_budget = call_budget
        self._check = CheckTool(backend)
        self._lean_tools = (self._check, SearchTool(backend), ReadTool(backend))
        self._submit = ProofSubmit(problem.name, retry=retry_submit)
        super().__init__(
            [
                *self._lean_tools,
                self._submit,
            ]
        )

    async def initial_state(self) -> ProofState:
        return ProofState(
            calls_remaining=self._call_budget, calls_max=self._call_budget
        )

    def finish_tools(self, tools: Any) -> Any:
        """The forced final turn offers only ``submit``."""
        return tuple(t for t in tools if t["function"]["name"] == self._submit.name)

    def _code(self, call: ToolCall | None) -> str | None:
        """The submitted code, or None when the call is unreadable or malformed."""
        if call is None or call.raw is not None:
            return None
        try:
            code: str = self._submit.verify_args(call.arguments)["code"]
            return code
        except ToolError:
            return None

    async def _judge(self, state: ProofState, code: str) -> tuple[ProofState, str]:
        verdict = await self.backend.verify(self.problem, code)
        state = replace(
            state,
            submissions=state.submissions + 1,
            proof=code,
            verdict=PASSED if verdict.passed else verdict.reason,
        )
        feedback = f"Verification failed: {verdict.reason}."
        if verdict.result is not None and not verdict.result.ok:
            feedback += "\n\n" + render(verdict.result)
        return state, feedback

    async def step(
        self,
        state: ProofState,
        turn: ToolTurn,
        *,
        workspace: Workspace | None = None,
    ) -> StepResult[ProofState]:
        call = self.terminal_call(turn)
        code = self._code(call)
        if call is None or code is None:
            result = await super().step(state, turn, workspace=workspace)
            failure = next(
                (t.failure for t in self._lean_tools if t.failure is not None), None
            )
            if failure is not None:
                raise RuntimeError(
                    "Lean infrastructure failure; discard/requeue this rollout"
                ) from failure
            checks = sum(c.name == self._check.name for c in turn.tool_calls)
            return replace(
                result,
                next_state=replace(
                    result.next_state, checks=result.next_state.checks + checks
                ),
            )
        state, feedback = await self._judge(state, code)
        if state.solved or not self.retry_submit:
            return await super().step(state, turn, workspace=workspace)
        return StepResult(
            self.on_tool_calls(state, turn),
            messages=tuple(
                tool_reply(
                    sibling,
                    feedback
                    if sibling is call
                    else f"Not executed: {call.name} took precedence in this turn.",
                )
                for sibling in turn.tool_calls
            ),
        )

    async def finish(self, state: ProofState, turn: ToolTurn) -> StepResult[ProofState]:
        code = self._code(self.terminal_call(turn))
        if code is not None:
            state, _ = await self._judge(state, code)
        return await super().finish(state, turn)

    def reward(
        self, state: ProofState, turn: ToolTurn, submission: Submission
    ) -> float:
        return float(state.solved and submission.payload.get("code") == state.proof)

    def on_compaction_failure(
        self, state: ProofState, reasons: tuple[str, ...]
    ) -> ProofState:
        return replace(state, proof=None, verdict=None, compaction_failure=reasons)


# --------------------------------------------------------------------------- prompts

SYSTEM_PROMPT = """\
You are an expert in Lean 4 and Mathlib. Your task is to prove one theorem.

Tools:
- check: compile Lean code and see errors and the goals left at each `sorry`.
- search / read: find lemmas in the Mathlib source.
- submit: submit the finished proof for verification.

Work iteratively. Write a proof sketch with `sorry` placeholders, check it to see the \
remaining goals, and fill them in one at a time. When unsure of a lemma's name or \
form, search Mathlib or try `exact?` / `apply?` inside check. Prefer short, robust \
tactic proofs (`norm_num`, `linarith`, `nlinarith`, `omega`, `simp`, `field_simp`, \
`ring`, `decide`, `positivity`), and verify each step with check.

Submit only code that check accepts with no errors and no `sorry`. It must declare \
the theorem with its statement exactly as given (same name, binders, hypotheses and \
conclusion); you may put helper lemmas before it. Do not write `import`; do not use \
`sorry`, `admit`, `native_decide`, new axioms, or meta-programming commands.\
"""

#: A user turn, not a tool reply: it is the harness speaking, not a tool result.
FINISH_PROMPT = {
    "role": "user",
    "content": "You have reached the step limit. Call submit now with your best "
    "complete proof.",
}


def task_prompt(problem: Problem, *, show_informal: bool = True) -> str:
    scope = "\n".join(
        line for line in HEADER.splitlines() if not line.startswith("import")
    )
    parts = [f"Prove `{problem.name}` in Lean 4."]
    if show_informal and problem.informal:
        parts.append(f"Informal statement:\n{problem.informal}")
    parts.append(f"Formal statement:\n```lean\n{problem.sorried}\n```")
    parts.append(
        "Already in scope (do not repeat): all of Mathlib, the `answer(x)` notation "
        "(it simply means `x`), and\n```lean\n" + scope + "\n```"
    )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- world


@dataclass(frozen=True)
class RunConfig:
    policy: Policy
    max_steps: int = 40
    #: Tool calls per compaction round (read by a ``StateCounter`` trigger, if any).
    call_budget: int = 20
    retry_submit: bool = True
    show_informal: bool = True
    sampling_params: SamplingParams | None = None
    context_limit: int | None = None
    compaction_failure: Literal["raise", "end"] = "raise"

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.call_budget < 1:
            raise ValueError("max_steps and call_budget must be positive")


@dataclass(frozen=True)
class World:
    agent: Agent[ProofState, ToolTurn]
    workspace: NullWorkspace
    prompt: str


def build_world(problem: Problem, backend: LeanBackend, config: RunConfig) -> World:
    """One rollout's agent for ``problem``, with no compaction (append-only context)."""
    env = MiniF2FEnv(
        problem,
        backend,
        call_budget=config.call_budget,
        retry_submit=config.retry_submit,
    )
    agent = Agent(
        policy=config.policy,
        env=env,
        system_prompt=SYSTEM_PROMPT,
        context=AppendOnly(),
        sampling_params=config.sampling_params,
        max_steps=config.max_steps,
        finish_prompt=FINISH_PROMPT,
        context_limit=config.context_limit,
        on_compaction_failure=config.compaction_failure,
    )
    return World(
        agent,
        NullWorkspace(),
        task_prompt(problem, show_informal=config.show_informal),
    )


__all__ = [
    "PASSED",
    "SYSTEM_PROMPT",
    "CheckTool",
    "MiniF2FEnv",
    "ProofState",
    "ProofSubmit",
    "ReadTool",
    "RunConfig",
    "SearchTool",
    "World",
    "build_world",
    "local_backend",
    "remote_backend",
    "render",
    "task_prompt",
]
