"""miniF2F problems, read from google-deepmind/miniF2F's Lean sources.

The benchmark is two Lean files (``MiniF2F/Test.lean``, ``MiniF2F/Valid.lean``), one
``theorem ... := by sorry`` per problem with the informal statement as its docstring.
They are not a uniform template: some theorems sit inside block comments, a few carry
an ``open ... in`` prefix, and two already have proofs. So the parser masks comments
before looking for declarations, and the loader's output is meant to be checked by
elaborating every statement (``LeanBackend.prepare``), not trusted blindly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from focus.services.lean.source import mask_comments, sorried

Split = Literal["test", "valid"]

SPLITS: dict[Split, str] = {"test": "MiniF2F/Test.lean", "valid": "MiniF2F/Valid.lean"}

#: Everything in scope before a problem: the union of both benchmark files' preambles
#: (``Valid.lean`` also opens ``Topology`` and ``Polynomial``: ``nhds``, ``R[X]``)
#: plus the lakefile options a ``lake build`` applies (the REPL reads no lakefile).
#: One header for both splits keeps one Lean server per deployment; :func:`parse`
#: refuses a file whose preamble needs anything this header lacks.
HEADER = """\
import MiniF2F.ProblemImports
set_option autoImplicit false
set_option relaxedAutoImplicit false
open scoped Nat
open scoped Real
open scoped Topology
open scoped Polynomial
"""

_HEADER_LINES = frozenset(line.strip() for line in HEADER.splitlines())
_CLOSE = {")": "(", "]": "[", "}": "{", "⟩": "⟨", "⦄": "⦃"}


@dataclass(frozen=True)
class Problem:
    name: str
    split: Split
    #: ``[open ... in\n]theorem <name> <binders> : <type>``, with no ``:=``.
    statement: str
    #: The docstring: the problem in natural language, when the file gives one.
    informal: str | None = None

    @property
    def sorried(self) -> str:
        """The statement with a ``sorry`` proof, as the benchmark file states it."""
        return sorried(self.statement)


def _assignment(masked: str, start: int, end: int) -> int:
    """Offset of the ``:=`` that starts the proof in ``masked[start:end]``.

    Statements may bind with ``let x := ...`` themselves, so the first top-level
    ``:=`` is not enough: the proof's is the first one followed by ``by`` or a line
    break (``:= by``, ``:=\n  rfl``), else the last top-level one.
    """
    depth = 0
    found: list[int] = []
    for k in range(start, end):
        ch = masked[k]
        if ch in "([{⟨⦃":
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        elif depth == 0 and masked.startswith(":=", k):
            found.append(k)
    if not found:
        raise ValueError(f"no top-level := in declaration at offset {start}")
    for k in found:
        if re.match(r"[ \t]*(?:\n|by\b)", masked[k + 2 : end]):
            return k
    return found[-1]


def _preamble(masked: str) -> list[str]:
    """The file's ``import``/``open`` lines before its first declaration."""
    first = re.search(r"(?m)^(?:theorem|lemma|def|example)\b", masked)
    head = masked[: first.start() if first else len(masked)]
    return [
        line.strip()
        for line in head.splitlines()
        if re.match(r"(?:import|open)\b", line.strip())
        and not re.search(r"\bin\s*$", line)
    ]


def parse(text: str, split: Split) -> list[Problem]:
    """Every live (uncommented) ``theorem`` in one benchmark file."""
    masked, docs = mask_comments(text)
    missing = [line for line in _preamble(masked) if line not in _HEADER_LINES]
    if missing:
        raise ValueError(f"benchmark preamble needs lines HEADER lacks: {missing}")
    starts = [m.start() for m in re.finditer(r"(?m)^\S", masked)] + [len(masked)]
    problems = []
    for match in re.finditer(r"(?m)^theorem\s+(\S+)", masked):
        start = match.start()
        end = next(s for s in starts if s > start)
        assign = _assignment(masked, start, end)
        head = start
        before = masked[:start].rstrip()
        last = before[before.rfind("\n") + 1 :]
        if re.fullmatch(r"open\s.*\sin", last.strip()):
            head = before.rfind("\n") + 1
        informal = None
        for doc_start, doc_end in docs:
            if doc_end <= head and not masked[doc_end:head].strip():
                informal = text[doc_start + 3 : doc_end - 2].strip()
        problems.append(
            Problem(
                name=match[1],
                split=split,
                statement=text[head:assign].rstrip(),
                informal=informal or None,
            )
        )
    return problems


def load_problems(project: Path, split: Split | None = None) -> list[Problem]:
    """Problems from a miniF2F checkout; both splits when ``split`` is None."""
    splits: tuple[Split, ...] = (split,) if split else ("test", "valid")
    problems = [p for s in splits for p in parse((project / SPLITS[s]).read_text(), s)]
    names = [p.name for p in problems]
    if len(set(names)) != len(names):
        raise ValueError("duplicate theorem names across the requested splits")
    return problems


__all__ = [
    "HEADER",
    "SPLITS",
    "Problem",
    "Split",
    "load_problems",
    "parse",
]
