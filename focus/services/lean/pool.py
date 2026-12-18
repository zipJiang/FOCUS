"""A pool of warm Lean REPLs, shared by every request on one event loop.

Importing Mathlib is the expensive part of checking a proof (seconds to a minute), and
the checking itself is usually well under a second. So each worker is one
`leanprover-community/repl <https://github.com/leanprover-community/repl>`_ process
that elaborates the benchmark header once, as its base environment, and then runs each
request as a fresh command on top of that base. Nothing a request declares is visible
to the next one.

Workers are interchangeable and stateless from the caller's side. One is retired --
killed and replaced in the background -- when a request times out (the REPL cannot
cancel a command), when the process dies, after ``max_commands`` requests (the REPL
keeps every environment it ever produced), or once its resident memory passes
``max_rss_mb``. A timeout is the *request's* outcome (:class:`LeanTimeout`, which a
tool reports to the model); only a pool that cannot start workers at all is an
infrastructure failure (:class:`LeanError`).

The pool lives on one event loop: create it, ``await start()``, share it between any
number of callers on that loop, and ``await aclose()`` at the end. Across processes
or nodes, put it behind :mod:`focus.services.lean.server` instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import shutil
import signal
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_STREAM_LIMIT = 64 * 1024 * 1024


class LeanError(RuntimeError):
    """The Lean service itself failed (it could not start, or answered nonsense)."""


class LeanTimeout(LeanError):
    """One request exceeded its wall-clock limit; its worker was replaced."""


@dataclass(frozen=True)
class Message:
    severity: str  # "error" | "warning" | "info"
    line: int
    column: int
    text: str


@dataclass(frozen=True)
class Sorry:
    line: int
    column: int
    goal: str


@dataclass(frozen=True)
class Result:
    """One command's outcome. Positions are 1-based lines of the submitted code."""

    env: int
    messages: tuple[Message, ...] = ()
    sorries: tuple[Sorry, ...] = ()

    @property
    def errors(self) -> tuple[Message, ...]:
        return tuple(m for m in self.messages if m.severity == "error")

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> dict[str, Any]:
        return {
            "env": self.env,
            "messages": [
                {
                    "severity": m.severity,
                    "line": m.line,
                    "column": m.column,
                    "text": m.text,
                }
                for m in self.messages
            ],
            "sorries": [
                {"line": s.line, "column": s.column, "goal": s.goal}
                for s in self.sorries
            ],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Result:
        """Inverse of :meth:`to_json` (not the REPL's own wire format)."""
        return cls(
            env=int(data.get("env", -1)),
            messages=tuple(
                Message(m["severity"], m["line"], m["column"], m["text"])
                for m in data.get("messages", ())
            ),
            sorries=tuple(
                Sorry(s["line"], s["column"], s["goal"])
                for s in data.get("sorries", ())
            ),
        )

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> Result:
        """From one REPL response."""
        if "env" not in raw:
            raise LeanError(f"REPL error: {raw.get('message', raw)!r}")
        return cls(
            env=int(raw["env"]),
            messages=tuple(
                Message(
                    m.get("severity", "error"),
                    m["pos"]["line"],
                    m["pos"]["column"],
                    m.get("data", ""),
                )
                for m in raw.get("messages", ())
            ),
            sorries=tuple(
                Sorry(s["pos"]["line"], s["pos"]["column"], s.get("goal", ""))
                for s in raw.get("sorries", ())
            ),
        )


@dataclass(frozen=True)
class LeanConfig:
    #: A built Lake project whose ``header`` imports resolve (the miniF2F checkout).
    project: Path
    #: The ``repl`` binary, built with the project's toolchain.
    repl: Path
    #: Commands every request runs on top of (imports, options, opens).
    header: str
    workers: int = 4
    #: Wall-clock seconds per request before the worker is killed.
    timeout: float = 60.0
    #: Wall-clock seconds to elaborate ``header`` in a fresh worker.
    startup_timeout: float = 900.0
    max_commands: int = 256
    max_rss_mb: int = 16_000
    #: Remembered results of identical code; zero disables the cache.
    cache_size: int = 8192
    #: Process environment for workers; ``None`` asks ``lake env`` in ``project``.
    environment: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.workers < 1 or self.timeout <= 0 or self.max_commands < 1:
            raise ValueError("workers, timeout and max_commands must be positive")


def header_digest(header: str) -> str:
    """Identifies a header across processes (servers and clients must agree)."""
    return hashlib.sha256(header.encode()).hexdigest()


async def lake_environment(project: Path) -> dict[str, str]:
    """The variables ``lake env`` sets (LEAN_PATH, LEAN_SYSROOT, ...), read once.

    Workers are then spawned directly rather than under ``lake env``, so killing a
    worker's process group cannot leave an orphaned REPL behind a dead ``lake``.
    """
    lake = shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    proc = await asyncio.create_subprocess_exec(
        lake,
        "env",
        "env",
        "-0",
        cwd=project,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode:
        raise LeanError(f"`lake env` failed in {project}: {err.decode()[-2000:]}")
    pairs = (item.partition("=") for item in out.decode().split("\0") if item)
    return {key: value for key, _, value in pairs}


class _Worker:
    """One REPL process holding the header as environment ``base``."""

    def __init__(self, config: LeanConfig, environ: dict[str, str]) -> None:
        self.config = config
        self.environ = environ
        self.proc: asyncio.subprocess.Process | None = None
        self.base = -1
        self.commands = 0
        self.dead = False

    async def start(self) -> _Worker:
        self.proc = await asyncio.create_subprocess_exec(
            str(self.config.repl),
            cwd=self.config.project,
            env=self.environ,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=_STREAM_LIMIT,
            start_new_session=True,
        )
        try:
            raw = await self._send(
                {"cmd": self.config.header}, self.config.startup_timeout
            )
            result = Result.parse(raw)
        except BaseException:
            self.kill()
            raise
        if not result.ok:
            self.kill()
            raise LeanError(f"header does not elaborate: {result.errors[0].text}")
        self.base = result.env
        return self

    async def command(self, code: str, env: int | None = None) -> Result:
        """Elaborate ``code`` on top of ``env`` (the header by default)."""
        payload = {"cmd": code, "env": self.base if env is None else env}
        try:
            raw = await self._send(payload, self.config.timeout)
        except TimeoutError:
            self.kill()
            raise LeanTimeout(
                f"Lean did not finish within {self.config.timeout:g}s"
            ) from None
        self.commands += 1
        return Result.parse(raw)

    async def _send(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        assert self.proc is not None
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        stdout = self.proc.stdout

        async def read() -> dict[str, Any]:
            lines: list[bytes] = []
            while True:
                line = await stdout.readline()
                if not line:
                    raise LeanError("Lean REPL exited (crash or out of memory)")
                if line.strip():
                    lines.append(line)
                elif lines:  # a blank line ends one JSON response
                    response: dict[str, Any] = json.loads(b"".join(lines))
                    return response

        try:
            self.proc.stdin.write(json.dumps(payload).encode() + b"\n\n")
            await self.proc.stdin.drain()
            return await asyncio.wait_for(read(), timeout)
        except TimeoutError:
            # TimeoutError subclasses OSError: let the caller classify it as a slow
            # request (LeanTimeout), not as a broken worker.
            raise
        except (OSError, LeanError, ValueError) as exc:
            self.kill()
            if isinstance(exc, LeanError):
                raise
            raise LeanError(f"Lean REPL I/O failed: {exc}") from exc

    def rss_mb(self) -> float:
        if self.proc is None:
            return 0.0
        with contextlib.suppress(OSError):
            for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
        return 0.0

    @property
    def retired(self) -> bool:
        return (
            self.dead
            or self.commands >= self.config.max_commands
            or self.rss_mb() > self.config.max_rss_mb
        )

    def kill(self) -> None:
        self.dead = True
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, signal.SIGKILL)


class LeanPool:
    """A fixed-size pool of :class:`_Worker`, with a result cache in front."""

    def __init__(self, config: LeanConfig) -> None:
        self.config = config
        self._idle: asyncio.Queue[_Worker] = asyncio.Queue()
        self._live = 0
        self._environ: dict[str, str] | None = None
        self._start_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._cache: OrderedDict[str, Result] = OrderedDict()
        self._failure: BaseException | None = None
        self._closed = False

    async def start(self) -> LeanPool:
        """Start every worker; idempotent. Raises if not even one can start."""
        async with self._start_lock:
            if self._environ is not None:
                return self
            self._environ = (
                dict(self.config.environment)
                if self.config.environment is not None
                else await lake_environment(self.config.project)
            )
            started = await asyncio.gather(
                *(self._new_worker() for _ in range(self.config.workers)),
                return_exceptions=True,
            )
            for worker in started:
                if isinstance(worker, _Worker):
                    self._live += 1
                    self._idle.put_nowait(worker)
            if not self._live:
                errors = [e for e in started if isinstance(e, BaseException)]
                raise LeanError(f"no Lean worker started: {errors[0]!r}")
            log.info("Lean pool: %d/%d workers", self._live, self.config.workers)
            return self

    async def _new_worker(self) -> _Worker:
        assert self._environ is not None
        return await _Worker(self.config, self._environ).start()

    @contextlib.asynccontextmanager
    async def session(self) -> AsyncIterator[_Worker]:
        """Borrow one worker for several dependent commands (e.g. code, then probe)."""
        await self.start()
        while True:
            if self._failure is not None and not self._live:
                raise LeanError("every Lean worker failed") from self._failure
            try:
                worker = await asyncio.wait_for(self._idle.get(), 5.0)
                break
            except TimeoutError:
                continue
        try:
            yield worker
        finally:
            if worker.retired or self._closed:
                worker.kill()
                if not self._closed:
                    self._replace()
            else:
                self._idle.put_nowait(worker)

    def _replace(self) -> None:
        self._live -= 1

        async def replace() -> None:
            for attempt in range(3):
                try:
                    worker = await self._new_worker()
                except Exception as exc:  # recorded, then retried
                    self._failure = exc
                    log.warning("Lean worker restart failed (%d/3): %r", attempt, exc)
                    await asyncio.sleep(5.0 * 2**attempt)
                    continue
                if self._closed:
                    worker.kill()
                    return
                self._live += 1
                self._idle.put_nowait(worker)
                return

        task = asyncio.create_task(replace())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def stats(self) -> dict[str, Any]:
        return {
            "workers": self.config.workers,
            "live": self._live,
            "idle": self._idle.qsize(),
            "restarting": len(self._tasks),
            "cached": len(self._cache),
        }

    async def run(self, code: str) -> Result:
        """Elaborate ``code`` on the header, reusing an identical earlier result."""
        cached = self._cache.get(code)
        if cached is not None:
            self._cache.move_to_end(code)
            return cached
        async with self.session() as worker:
            result = await worker.command(code)
        if self.config.cache_size:
            self._cache[code] = result
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)
        return result

    async def aclose(self) -> None:
        self._closed = True
        for task in tuple(self._tasks):
            task.cancel()
        while not self._idle.empty():
            self._idle.get_nowait().kill()

    async def __aenter__(self) -> LeanPool:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


__all__ = [
    "LeanConfig",
    "LeanError",
    "LeanPool",
    "LeanTimeout",
    "Message",
    "Result",
    "Sorry",
    "header_digest",
    "lake_environment",
]
