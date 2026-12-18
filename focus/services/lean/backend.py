"""The Lean backend contract, and its in-process implementation.

An environment talks to Lean only through :class:`LeanBackend`: compile code, verify a
proof, check reference statements, search and read Mathlib. Two implementations:

* :class:`LocalBackend` -- the REPL pool, verifier and Mathlib index in this process.
  Right for one process on one node (tests, evaluation scripts).
* :class:`~focus.services.lean.client.RemoteBackend` -- the same five calls over HTTP
  to one or more ``python -m focus.services.lean serve`` processes. Right for Ray
  rollouts across nodes: workers stay warm on dedicated CPU nodes, caches are shared,
  and the backend object pickles.

Errors are split by who should see them, the same rule the BrowseComp retriever
client follows:

* model-facing -- :class:`~.verify.Refused` (the screen rejected the code),
  :class:`~.pool.LeanTimeout` (the code is too slow), :class:`~.mathlib.SearchError`
  (a bad pattern or path). The tool reports these to the model.
* infrastructure -- any other :class:`~.pool.LeanError`. Never shown to the model:
  the rollout is dropped or requeued, because a failure that depends on cluster load
  rather than on the action is noise the policy would learn from.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

from .mathlib import READ_LINES, Mathlib, SearchError
from .pool import LeanConfig, LeanError, LeanPool, Result
from .verify import Refused, Theorem, Verdict, Verifier, screen


class LeanBackend(Protocol):
    async def start(self) -> Self: ...

    async def aclose(self) -> None: ...

    async def __aenter__(self) -> Self: ...

    async def __aexit__(self, *exc: object) -> None: ...

    async def check(self, code: str) -> Result:
        """Elaborate ``code`` (``sorry`` allowed) on the header."""
        ...

    async def verify(self, theorem: Theorem, code: str) -> Verdict:
        """Whether ``code`` proves ``theorem`` (see :mod:`.verify`)."""
        ...

    async def prepare(self, theorems: Sequence[Theorem]) -> dict[str, str]:
        """Elaborate each reference statement; failures by theorem name."""
        ...

    async def grep(self, pattern: str, path: str | None = None) -> str: ...

    async def read(self, path: str, start: int = 1, lines: int = READ_LINES) -> str: ...


@dataclass
class LocalBackend:
    """The pool, verifier and Mathlib index, in this process and event loop."""

    pool: LeanPool
    verifier: Verifier
    mathlib: Mathlib | None = None

    @classmethod
    def create(
        cls,
        project: Path,
        repl: Path,
        *,
        header: str,
        workers: int = 8,
        timeout: float = 60.0,
        mathlib: Path | None = None,
        **pool: Any,
    ) -> LocalBackend:
        """``project``: a built Lake project; ``repl``: its toolchain's REPL binary.

        ``mathlib`` defaults to the project's ``.lake/packages/mathlib`` checkout when
        present; search and read are unavailable without one.
        """
        lean = LeanPool(
            LeanConfig(
                project=project,
                repl=repl,
                header=header,
                workers=workers,
                timeout=timeout,
                **pool,
            )
        )
        package = mathlib or project / ".lake/packages/mathlib"
        index = Mathlib(package) if (package / "Mathlib").is_dir() else None
        return cls(lean, Verifier(lean), index)

    @property
    def header(self) -> str:
        return self.pool.config.header

    def stats(self) -> dict[str, Any]:
        return self.pool.stats()

    async def start(self) -> Self:
        await self.pool.start()
        return self

    async def aclose(self) -> None:
        await self.pool.aclose()

    async def __aenter__(self) -> Self:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def check(self, code: str) -> Result:
        refused = screen(code, allow_sorry=True)
        if refused:
            raise Refused(refused)
        return await self.pool.run(code)

    async def verify(self, theorem: Theorem, code: str) -> Verdict:
        return await self.verifier.verify(theorem, code)

    async def prepare(self, theorems: Sequence[Theorem]) -> dict[str, str]:
        async def one(theorem: Theorem) -> tuple[str, str | None]:
            try:
                await self.verifier.reference_type(theorem)
            except (LeanError, ValueError) as exc:
                return theorem.name, str(exc)
            return theorem.name, None

        results = await asyncio.gather(*(one(t) for t in theorems))
        return {name: error for name, error in results if error is not None}

    def _index(self) -> Mathlib:
        if self.mathlib is None:
            raise SearchError("Mathlib search is not available on this backend")
        return self.mathlib

    async def grep(self, pattern: str, path: str | None = None) -> str:
        return await self._index().grep(pattern, path)

    async def read(self, path: str, start: int = 1, lines: int = READ_LINES) -> str:
        return await self._index().read(path, start, lines)


__all__ = ["LeanBackend", "LocalBackend"]
