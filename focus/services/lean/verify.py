"""Deciding whether submitted code proves the benchmark statement -- the reward.

A pass needs all of:

1. **Screen.** No ``sorry``/``admit``, and none of the commands that could reach
   outside elaboration or rewrite how the statement or this checker reads: ``#eval``,
   ``run_cmd``, ``elab``/``macro``/``syntax``/``notation``, ``axiom``, ``unsafe``,
   ``implemented_by``/``extern``, ``debug.*`` options, ``import``. Under RL a policy
   *will* find whatever the checker forgets, so the screen errs toward refusing.
2. **Elaboration.** The code compiles on the benchmark header with no error. Lean's
   kernel checks every declaration as it is added.
3. **Probe.** In the resulting environment, a fixed command reads back the constant
   named like the problem: it must be a ``theorem``, its type must print (via
   ``Expr.dbgToString``, a function no instance can override) exactly as the reference
   statement's does, and its axioms must lie within :data:`ALLOWED_AXIOMS` -- which
   also rejects ``native_decide`` (``Lean.ofReduceBool``) and any hidden ``sorryAx``.

Comparing elaborated types rather than source text means the model may restate the
theorem however it likes (spacing, comments, helper lemmas before it) as long as it
means the same term. Bound-variable names do not count (``Expr.dbgToString`` omits
them), so renaming a hypothesis is the same theorem. The reference type comes from
elaborating the benchmark's own statement on a clean header, once per problem.

This is the per-rollout reward check (~1 s). For published numbers, audit passing
proofs with an independent replay such as leanprover/comparator or lean4checker.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol

from .pool import LeanError, LeanPool, LeanTimeout, Result, _Worker
from .source import sorried, strip_comments

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

#: A command's start: attributes and modifiers may precede the keyword.
_LEAD = (
    r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]*)?"
    r"(?:(?:private|protected|local|scoped|noncomputable|partial|nonrec)[ \t]+)*"
)
_FORBIDDEN: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), reason)
    for pattern, reason in (
        (r"(?m)^\s*import\b", "imports are fixed; do not write `import`"),
        (
            r"#eval\b|#exit\b|\brun_(?:cmd|tac|elab|meta)\b",
            "meta commands are not allowed",
        ),
        (
            _LEAD + r"(?:elab|elab_rules|macro|macro_rules|syntax|declare_syntax_cat|"
            r"notation|infix|infixl|infixr|prefix|postfix|initialize|"
            r"builtin_initialize)\b",
            "syntax extensions (macro/elab/syntax/notation) are not allowed",
        ),
        (_LEAD + r"(?:axiom|opaque)\b", "new axioms are not allowed"),
        (
            r"\bunsafe\b|\bimplemented_by\b|\bextern\b|\bcsimp\b",
            "unsafe code is not allowed",
        ),
        (r"\bdebug\.", "debug options are not allowed"),
        (r"\bnative_decide\b", "native_decide is not allowed (it trusts the compiler)"),
    )
)
_SORRY = re.compile(r"\b(?:sorry|admit)\b")
#: One component of a Lean name the probe may quote. Names are spliced into an
#: ``#eval``, so anything that could close a ``«»`` quote (or start a new command) is
#: rejected outright.
_COMPONENT = re.compile(r"[^\W\d][\w'!?]*")


class Theorem(Protocol):
    """What the verifier needs of a problem: its name and its statement head."""

    @property
    def name(self) -> str: ...

    @property
    def statement(self) -> str: ...


@dataclass(frozen=True)
class Target:
    """A plain :class:`Theorem` (what the HTTP server builds from a request)."""

    name: str
    #: ``[open ... in\n]theorem <name> <binders> : <type>``, with no ``:=``.
    statement: str


def check_name(name: str) -> str:
    """``name`` if every dot-separated component is a plain identifier."""
    if not name or not all(_COMPONENT.fullmatch(c) for c in name.split(".")):
        raise ValueError(f"not a plain Lean identifier: {name!r}")
    return name


def _quoted(name: str) -> str:
    """``name`` as a Lean name literal, each component quoted: `` `«a».«b» ``."""
    return "`" + ".".join(f"«{c}»" for c in check_name(name).split("."))


class Refused(ValueError):
    """The screen rejected the code before elaboration (a model-facing error)."""


def screen(code: str, *, allow_sorry: bool) -> str | None:
    """Why ``code`` is refused before elaboration, or ``None`` if it may run."""
    text = strip_comments(code)
    for pattern, reason in _FORBIDDEN:
        if pattern.search(text):
            return reason
    if not allow_sorry and _SORRY.search(text):
        return "the proof still contains `sorry` or `admit`"
    return None


def _probe(name: str) -> str:
    # Plain functions on plain Strings, written straight to stdout (which ``#eval``
    # turns into a message): no type-class instance is involved, so nothing the
    # submitted code declares can change what this reports.
    literal = _quoted(name)
    return f"""open Lean in
#eval show CoreM Unit from do
  let out ← IO.getStdout
  match (← getEnv).find? {literal} with
  | none => out.putStrLn "FOCUS_PROBE\nmissing"
  | some info =>
    let kind := match info with
      | .thmInfo _ => "theorem"
      | _ => "other"
    let axioms ← collectAxioms {literal}
    let names := String.intercalate " " (axioms.toList.map Name.toString)
    let type := Expr.dbgToString info.type
    out.putStrLn (String.join ["FOCUS_PROBE\n", kind, "\n", names, "\n", type])"""


@dataclass(frozen=True)
class Probe:
    kind: str  # "theorem" | "other" | "missing"
    axioms: frozenset[str] = frozenset()
    type: str = ""


async def probe(worker: _Worker, name: str, env: int) -> Probe:
    result = await worker.command(_probe(name), env=env)
    for message in result.messages:
        if message.text.startswith("FOCUS_PROBE\n"):
            _, kind, *rest = message.text.split("\n", 3)
            if kind.strip() == "missing":
                return Probe("missing")
            axioms, type_ = rest if len(rest) == 2 else ("", "")
            return Probe(kind.strip(), frozenset(axioms.split()), type_.rstrip("\n"))
    raise LeanError(f"probe produced no report: {result.messages!r}")


@dataclass(frozen=True)
class Verdict:
    passed: bool
    #: Why it failed, phrased for the model; empty on a pass.
    reason: str = ""
    #: The elaboration result, when the code got that far.
    result: Result | None = field(default=None, compare=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "result": None if self.result is None else self.result.to_json(),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Verdict:
        raw = data.get("result")
        return cls(
            bool(data["passed"]),
            str(data.get("reason", "")),
            None if raw is None else Result.from_json(raw),
        )


class Verifier:
    """Verdicts for (theorem, code), sharing one :class:`LeanPool`."""

    def __init__(self, pool: LeanPool, *, cache_size: int = 8192) -> None:
        self.pool = pool
        self._reference: dict[tuple[str, str], str] = {}
        self._verdicts: OrderedDict[tuple[str, str, str], Verdict] = OrderedDict()
        self._cache_size = cache_size

    async def reference_type(self, problem: Theorem) -> str:
        """The elaborated type of the reference statement (cached per statement)."""
        key = (check_name(problem.name), problem.statement)
        if key not in self._reference:
            async with self.pool.session() as worker:
                result = await worker.command(sorried(problem.statement))
                if not result.ok:
                    raise LeanError(
                        f"{problem.name}: reference statement does not elaborate: "
                        f"{result.errors[0].text}"
                    )
                found = await probe(worker, problem.name, result.env)
            if found.kind != "theorem":
                raise LeanError(f"{problem.name}: reference probe: {found.kind}")
            self._reference[key] = found.type
        return self._reference[key]

    async def verify(self, problem: Theorem, code: str) -> Verdict:
        key = (problem.name, problem.statement, code)
        if key in self._verdicts:
            self._verdicts.move_to_end(key)
            return self._verdicts[key]
        try:
            verdict = await self._verify(problem, code)
        except LeanTimeout as exc:  # load-dependent, so never cached
            return Verdict(False, f"{exc}; the proof is too slow to check")
        self._verdicts[key] = verdict
        while len(self._verdicts) > self._cache_size:
            self._verdicts.popitem(last=False)
        return verdict

    async def _verify(self, problem: Theorem, code: str) -> Verdict:
        refused = screen(code, allow_sorry=False)
        if refused:
            return Verdict(False, refused)
        reference = await self.reference_type(problem)
        async with self.pool.session() as worker:
            result = await worker.command(code)
            if not result.ok:
                return Verdict(False, "the code does not compile", result)
            found = await probe(worker, problem.name, result.env)
        if found.kind == "missing":
            return Verdict(
                False, f"no top-level declaration named `{problem.name}`", result
            )
        if found.kind != "theorem":
            return Verdict(False, f"`{problem.name}` must be a theorem", result)
        if found.type != reference:
            return Verdict(
                False,
                f"`{problem.name}` does not state the original theorem; keep its "
                "binders, hypotheses and conclusion exactly as given",
                result,
            )
        extra = sorted(found.axioms - ALLOWED_AXIOMS)
        if extra:
            return Verdict(False, f"the proof depends on {', '.join(extra)}", result)
        return Verdict(True, "", result)


__all__ = [
    "ALLOWED_AXIOMS",
    "Probe",
    "Refused",
    "Target",
    "Theorem",
    "Verdict",
    "Verifier",
    "check_name",
    "screen",
]
