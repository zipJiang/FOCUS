"""``RemoteBackend``: the :class:`~.backend.LeanBackend` contract over HTTP.

Point it at one or more ``python -m focus.services.lean serve`` processes. It is
built for Ray rollouts across many nodes:

* **Picklable.** Only the configuration is pickled; each process (and event loop)
  opens its own connections lazily on first use. Build one on the driver and ship
  it to every rollout actor.
* **Self-throttled.** ``max_inflight`` bounds this client's outstanding requests, so
  with a sane setting the servers' admission queues never fill.
* **Spread and retried.** Each request goes to the least-busy server that is not
  cooling down after a failure; transport errors, 5xx and 503s are retried on
  another server with jittered exponential backoff, honouring ``Retry-After``.
* **Infra errors never reach the model.** When retries run out, it raises
  :class:`~.pool.LeanError`; the environment drops or requeues the rollout. Only the
  model-facing kinds come back as their local exceptions (``Refused``,
  ``LeanTimeout``, ``SearchError``) -- the same contract as :class:`LocalBackend`.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Sequence
from typing import Any, Self

import httpx

from .mathlib import READ_LINES, SearchError
from .pool import LeanError, LeanTimeout, Result, header_digest
from .verify import Refused, Theorem, Verdict

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
PREPARE_CHUNK = 64


class RemoteBackend:
    def __init__(
        self,
        urls: str | Sequence[str],
        *,
        header: str | None = None,
        max_inflight: int = 64,
        max_retries: int = 6,
        timeout: float = 900.0,
        backoff_base: float = 0.5,
        backoff_max: float = 15.0,
        cooldown: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """``header``, when given, must match the servers' (checked in :meth:`start`).

        ``transport`` replaces the network (tests, custom routing); it is not pickled.
        """
        self.urls = tuple(
            u.rstrip("/") for u in ([urls] if isinstance(urls, str) else urls)
        )
        if not self.urls:
            raise ValueError("RemoteBackend needs at least one server URL")
        self.header = header
        self.max_inflight = max_inflight
        self.max_retries = max_retries
        self.timeout = timeout
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.cooldown = cooldown
        self._transport = transport
        self._reset()

    def _reset(self) -> None:
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._slots: asyncio.Semaphore | None = None
        self._inflight = dict.fromkeys(self.urls, 0)
        self._down_until = dict.fromkeys(self.urls, 0.0)

    # Ray ships the backend to actors by pickling: send configuration, not sockets.
    def __getstate__(self) -> dict[str, Any]:
        keep = (
            "urls", "header", "max_inflight", "max_retries", "timeout",
            "backoff_base", "backoff_max", "cooldown",
        )  # fmt: skip
        return {k: self.__dict__[k] for k in keep}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._transport = None
        self._reset()

    def _connection(self) -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            self._loop = loop
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                limits=httpx.Limits(max_connections=max(2 * self.max_inflight, 8)),
                transport=self._transport,
            )
            self._slots = asyncio.Semaphore(self.max_inflight)
        assert self._slots is not None
        return self._client, self._slots

    async def start(self) -> Self:
        """Fail fast: at least one server must be up, and headers must agree."""
        client, _ = self._connection()
        ready, problems = 0, []
        for url in self.urls:
            try:
                response = await client.get(f"{url}/health")
                body = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                problems.append(f"{url}: {exc!r}")
                continue
            if response.status_code != 200:
                problems.append(f"{url}: {body.get('status', response.status_code)}")
                continue
            if self.header is not None and body.get("header_sha256") != header_digest(
                self.header
            ):
                raise LeanError(
                    f"{url} serves a different Lean header than this environment "
                    "expects; start it with the environment's header"
                )
            ready += 1
        if not ready:
            raise LeanError("no Lean server is ready: " + "; ".join(problems))
        return self

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._reset()

    async def __aenter__(self) -> Self:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ----------------------------------------------------------------- transport

    def _pick(self, avoid: set[str]) -> str:
        now = time.monotonic()
        pool = [u for u in self.urls if u not in avoid and self._down_until[u] <= now]
        pool = pool or [u for u in self.urls if u not in avoid] or list(self.urls)
        low = min(self._inflight[u] for u in pool)
        return random.choice([u for u in pool if self._inflight[u] == low])

    async def _post(self, route: str, body: dict[str, Any]) -> dict[str, Any]:
        client, slots = self._connection()
        last: str = ""
        tried: set[str] = set()
        async with slots:
            for attempt in range(self.max_retries + 1):
                url = self._pick(tried)
                tried.add(url)
                if len(tried) == len(self.urls):
                    tried.clear()
                self._inflight[url] += 1
                retry_after: float | None = None
                try:
                    response = await client.post(f"{url}{route}", json=body)
                except httpx.HTTPError as exc:
                    last = f"{url}: {exc!r}"
                    self._down_until[url] = time.monotonic() + self.cooldown
                else:
                    if response.status_code == 200:
                        data: dict[str, Any] = response.json()
                        return data
                    payload = _json(response)
                    kind = payload.get("error")
                    message = str(payload.get("message", response.text[:300]))
                    if kind == "refused":
                        raise Refused(message)
                    if kind == "search":
                        raise SearchError(message)
                    if response.status_code not in RETRY_STATUS:
                        raise LeanError(
                            f"{response.status_code} from {route}: {message}"
                        )
                    last = f"{url}: {response.status_code} {message}"
                    retry_after = _retry_after(response)
                    if response.status_code >= 500 and kind != "overloaded":
                        self._down_until[url] = time.monotonic() + self.cooldown
                finally:
                    self._inflight[url] -= 1
                if attempt < self.max_retries:
                    delay = min(self.backoff_base * 2**attempt, self.backoff_max)
                    await asyncio.sleep(
                        retry_after
                        if retry_after is not None
                        else random.uniform(0, delay)
                    )
        raise LeanError(f"{route} failed after {self.max_retries + 1} attempts: {last}")

    # ----------------------------------------------------------------- contract

    async def check(self, code: str) -> Result:
        data = await self._post("/check", {"code": code})
        if data.get("status") == "timeout":
            raise LeanTimeout(str(data.get("message", "Lean timed out")))
        return Result.from_json(data["result"])

    async def verify(self, theorem: Theorem, code: str) -> Verdict:
        body = {"name": theorem.name, "statement": theorem.statement, "code": code}
        return Verdict.from_json(await self._post("/verify", body))

    async def prepare(self, theorems: Sequence[Theorem]) -> dict[str, str]:
        """Chunked, so a long list neither times out nor pins one server."""
        chunks = [
            list(theorems[i : i + PREPARE_CHUNK])
            for i in range(0, len(theorems), PREPARE_CHUNK)
        ]

        async def one(chunk: list[Theorem]) -> dict[str, str]:
            body = {
                "theorems": [{"name": t.name, "statement": t.statement} for t in chunk]
            }
            failures: dict[str, str] = (await self._post("/prepare", body))["failures"]
            return failures

        merged: dict[str, str] = {}
        for failures in await asyncio.gather(*(one(c) for c in chunks)):
            merged.update(failures)
        return merged

    async def grep(self, pattern: str, path: str | None = None) -> str:
        text: str = (await self._post("/search", {"pattern": pattern, "path": path}))[
            "text"
        ]
        return text

    async def read(self, path: str, start: int = 1, lines: int = READ_LINES) -> str:
        body = {"path": path, "start": start, "lines": lines}
        text: str = (await self._post("/read", body))["text"]
        return text


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    try:
        return None if raw is None else max(0.0, float(raw))
    except ValueError:
        return None


__all__ = ["RemoteBackend"]
