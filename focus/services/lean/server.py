"""HTTP front end for a :class:`~.backend.LeanBackend` (requires ``focus[lean]``).

One uvicorn process, one event loop, one REPL pool: the work happens in the pool's
subprocesses, so a single frontend is not the bottleneck and keeps every cache (REPL
results, reference types, verdicts, Mathlib queries) in one place.

Endpoints (all JSON):

========================  ===================================================
``GET  /health``          ``{status, header_sha256, pool}``; 503 until ready
``GET  /metrics``         request, rejection and latency counters
``POST /check``           ``{code}`` -> ``{status: ok|timeout, result|message}``
``POST /verify``          ``{name, statement, code}`` -> verdict
``POST /prepare``         ``{theorems: [{name, statement}]}`` -> ``{failures}``
``POST /search``          ``{pattern, path?}`` -> ``{text}``
``POST /read``            ``{path, start?, lines?}`` -> ``{text}``
========================  ===================================================

Model-facing failures are 4xx with an ``error`` kind the client maps back to the
same exception a local backend raises: ``refused`` (422), ``search`` (400). A full
admission queue is 503 with ``Retry-After``: the server first waits up to
``admission_timeout`` for a slot (absorbing a burst is better than shedding it in a
closed training loop), and only then refuses.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .backend import LeanBackend
from .mathlib import READ_LINES, SearchError
from .pool import LeanError, LeanTimeout, header_digest
from .verify import Refused, Target


class CheckBody(BaseModel):
    code: str = Field(max_length=200_000)


class TheoremBody(BaseModel):
    name: str = Field(max_length=500)
    statement: str = Field(max_length=50_000)


class VerifyBody(TheoremBody):
    code: str = Field(max_length=200_000)


class PrepareBody(BaseModel):
    theorems: list[TheoremBody] = Field(max_length=10_000)


class SearchBody(BaseModel):
    pattern: str = Field(max_length=2_000)
    path: str | None = Field(default=None, max_length=500)


class ReadBody(BaseModel):
    path: str = Field(max_length=500)
    start: int = 1
    lines: int = READ_LINES


def create_app(
    backend: LeanBackend,
    *,
    max_inflight: int = 64,
    admission_timeout: float = 30.0,
    manage_backend: bool = True,
) -> FastAPI:
    """``max_inflight`` bounds concurrent Lean requests (a few per pool worker).

    ``manage_backend`` starts and closes the backend with the app; turn it off when
    the caller owns the backend's lifetime (tests).
    """
    slots = asyncio.Semaphore(max_inflight)
    counts: Counter[str] = Counter()
    latency: Counter[str] = Counter()
    state = {"ready": False}
    gauge = {"inflight": 0}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if manage_backend:
            await backend.start()
        state["ready"] = True
        try:
            yield
        finally:
            state["ready"] = False
            if manage_backend:
                await backend.aclose()

    app = FastAPI(title="FOCUS Lean service", lifespan=lifespan)

    def error(status: int, kind: str, message: str, **headers: str) -> JSONResponse:
        counts[f"error_{kind}"] += 1
        return JSONResponse(
            {"error": kind, "message": message}, status_code=status, headers=headers
        )

    async def admitted(
        route: str, work: Callable[[], Awaitable[dict[str, Any]]]
    ) -> JSONResponse:
        if not state["ready"]:
            return error(
                503, "not_ready", "Lean pool is starting", **{"Retry-After": "5"}
            )
        try:
            await asyncio.wait_for(slots.acquire(), admission_timeout)
        except TimeoutError:
            return error(
                503, "overloaded", "admission queue full", **{"Retry-After": "1"}
            )
        started = time.monotonic()
        gauge["inflight"] += 1
        try:
            counts[route] += 1
            return JSONResponse(await work())
        except Refused as exc:
            return error(422, "refused", str(exc))
        except SearchError as exc:
            return error(400, "search", str(exc))
        except ValueError as exc:
            return error(400, "invalid", str(exc))
        except LeanError as exc:
            return error(500, "lean", str(exc))
        finally:
            gauge["inflight"] -= 1
            slots.release()
            latency[route] += int((time.monotonic() - started) * 1000)

    @app.get("/health")
    async def health() -> JSONResponse:
        header = getattr(backend, "header", None)
        stats = getattr(backend, "stats", None)
        body = {
            "status": "ok" if state["ready"] else "starting",
            "header_sha256": None if header is None else header_digest(header),
            "pool": stats() if callable(stats) else None,
            "inflight": gauge["inflight"],
        }
        return JSONResponse(body, status_code=200 if state["ready"] else 503)

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {
            "requests": dict(counts),
            "latency_ms_total": dict(latency),
            "inflight": gauge["inflight"],
        }

    @app.post("/check")
    async def check(body: CheckBody) -> JSONResponse:
        async def work() -> dict[str, Any]:
            try:
                result = await backend.check(body.code)
            except LeanTimeout as exc:
                return {"status": "timeout", "message": str(exc)}
            return {"status": "ok", "result": result.to_json()}

        return await admitted("check", work)

    @app.post("/verify")
    async def verify(body: VerifyBody) -> JSONResponse:
        async def work() -> dict[str, Any]:
            target = Target(body.name, body.statement)
            return (await backend.verify(target, body.code)).to_json()

        return await admitted("verify", work)

    @app.post("/prepare")
    async def prepare(body: PrepareBody) -> JSONResponse:
        async def work() -> dict[str, Any]:
            theorems = [Target(t.name, t.statement) for t in body.theorems]
            return {"failures": await backend.prepare(theorems)}

        return await admitted("prepare", work)

    @app.post("/search")
    async def search(body: SearchBody) -> JSONResponse:
        async def work() -> dict[str, Any]:
            return {"text": await backend.grep(body.pattern, body.path)}

        return await admitted("search", work)

    @app.post("/read")
    async def read(body: ReadBody) -> JSONResponse:
        async def work() -> dict[str, Any]:
            return {"text": await backend.read(body.path, body.start, body.lines)}

        return await admitted("read", work)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        return error(500, "internal", f"{type(exc).__name__}: {exc}")

    return app


__all__ = ["create_app"]
