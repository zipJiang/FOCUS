"""Read-only access to the Mathlib sources the proofs are checked against.

``grep`` is ripgrep over ``Mathlib/`` of the exact Mathlib revision the REPL imports,
so every name it finds exists for ``check``. The root is deliberately ``Mathlib/``
and not the package root: the package also ships ``Archive/``, which holds formal
solutions to olympiad problems (some of them miniF2F problems), and
``Counterexamples/``.

Both operations are cheap and stateless; one :class:`Mathlib` is shared by every
rollout, with a concurrency cap so a burst of rollouts cannot fork hundreds of ``rg``.
"""

from __future__ import annotations

import asyncio
import shutil
from collections import OrderedDict
from pathlib import Path, PurePosixPath

GREP_HITS = 40
READ_LINES = 80
MAX_LINE_CHARS = 300


class SearchError(ValueError):
    """A bad query or path, reported to the model."""


class Mathlib:
    def __init__(
        self,
        package: Path,
        *,
        concurrency: int = 16,
        timeout: float = 20.0,
        cache_size: int = 4096,
    ) -> None:
        """``package``: the mathlib checkout, ``<project>/.lake/packages/mathlib``."""
        self.package = package.resolve()
        if not (self.package / "Mathlib").is_dir():
            raise FileNotFoundError(f"no Mathlib/ under {self.package}")
        rg = shutil.which("rg")
        if rg is None:
            raise FileNotFoundError("ripgrep (rg) is required for Mathlib search")
        self.rg = rg
        self._slots = asyncio.Semaphore(concurrency)
        self._timeout = timeout
        self._cache: OrderedDict[tuple[str, str, int], str] = OrderedDict()
        self._cache_size = cache_size

    def _resolve(self, path: str | None) -> Path:
        """A path inside ``Mathlib/``; module names (``Mathlib.Data.Nat``) accepted."""
        path = (path or "Mathlib").strip().strip("/")
        if path.startswith("Mathlib.") and "/" not in path:
            path = path.replace(".", "/")
            if not (self.package / path).is_dir():
                path += ".lean"
        rel = PurePosixPath(path)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("Mathlib",):
            raise SearchError("path must lie under Mathlib/, e.g. Mathlib/Data/Nat")
        full = self.package / rel
        if not full.exists():
            raise SearchError(f"{path} does not exist")
        return full

    async def grep(
        self, pattern: str, path: str | None = None, limit: int = GREP_HITS
    ) -> str:
        if not pattern.strip():
            raise SearchError("pattern must not be empty")
        target = self._resolve(path)
        key = (pattern, str(target), limit)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        argv = [
            self.rg, "--line-number", "--no-heading", "--color=never",
            "--glob=*.lean", "--with-filename", f"--max-columns={MAX_LINE_CHARS}",
            "--max-columns-preview", "--sort=path", "-e", pattern, "--",
            str(target.relative_to(self.package)),
        ]  # fmt: skip
        async with self._slots:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.package,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            assert proc.stdout is not None
            assert proc.stderr is not None
            stdout = proc.stdout

            async def collect() -> list[str]:
                # Stop reading (and kill rg) once the limit is exceeded: a pattern
                # like `.` would otherwise buffer all of Mathlib per call.
                found: list[str] = []
                while len(found) <= limit:
                    line = await stdout.readline()
                    if not line:
                        break
                    found.append(line.decode(errors="replace").rstrip("\n"))
                return found

            try:
                lines = await asyncio.wait_for(collect(), self._timeout)
            except TimeoutError:
                lines = None
            truncated = lines is None or len(lines) > limit
            if truncated and proc.returncode is None:
                proc.kill()
            err = await proc.stderr.read()
            await proc.wait()
        if lines is None:
            raise SearchError("search timed out; use a narrower pattern or path")
        if not truncated and proc.returncode not in (0, 1):
            raise SearchError(err.decode(errors="replace").strip()[:500])
        if not lines:
            text = "No matches."
        else:
            text = "\n".join(lines[:limit])
            if truncated:
                text += f"\n... more than {limit} matches; narrow the pattern or path."
        self._cache[key] = text
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return text

    async def read(self, path: str, start: int = 1, lines: int = READ_LINES) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise SearchError(f"{path} is a directory; grep it or name a .lean file")
        if start < 1 or not 1 <= lines <= READ_LINES:
            raise SearchError(f"start must be >= 1 and lines in 1..{READ_LINES}")
        text = await asyncio.to_thread(target.read_text, encoding="utf-8")
        all_lines = text.splitlines()
        chunk = all_lines[start - 1 : start - 1 + lines]
        if not chunk:
            raise SearchError(f"{path} has only {len(all_lines)} lines")
        body = "\n".join(
            f"{n}: {line[:MAX_LINE_CHARS]}" for n, line in enumerate(chunk, start)
        )
        end = start + len(chunk) - 1
        rel = target.relative_to(self.package)
        return f"{rel} lines {start}-{end} of {len(all_lines)}\n{body}"


__all__ = ["GREP_HITS", "READ_LINES", "Mathlib", "SearchError"]
