# ruff: noqa: RUF001 -- Lean source is full of math Unicode by design
"""The Lean service without Lean: Mathlib index, verifier guards, and the HTTP layer.

The server runs in-process over an ASGI transport in front of a scripted backend, so
these exercise the real FastAPI app and the real ``RemoteBackend`` (routing, retry,
admission, error mapping, pickling) with no toolchain and no network.
"""

from __future__ import annotations

import asyncio
import pickle
import shutil
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from focus.services.lean import (
    LeanError,
    LeanTimeout,
    Mathlib,
    Message,
    Refused,
    RemoteBackend,
    Result,
    SearchError,
    Sorry,
    Target,
    Theorem,
    Verdict,
)
from focus.services.lean.server import create_app
from focus.services.lean.verify import _quoted, check_name

HEADER = "import Mathlib\n"
GOOD = "theorem t : True := trivial"


@pytest.fixture
def mathlib(tmp_path: Path) -> Mathlib:
    if shutil.which("rg") is None:
        pytest.skip("ripgrep not installed")
    package = tmp_path / "mathlib"
    (package / "Mathlib/Data/Nat").mkdir(parents=True)
    (package / "Archive").mkdir()
    (package / "Mathlib/Data/Nat/Basic.lean").write_text(
        "theorem Nat.two_mul' (n : ℕ) : 2 * n = n + n := by omega\n"
        + "".join(f"theorem filler_{i} : True := trivial\n" for i in range(100))
    )
    (package / "Archive/Imo.lean").write_text("theorem Nat.two_mul_secret : True\n")
    return Mathlib(package)


async def test_mathlib_search_is_confined_to_mathlib(mathlib: Mathlib) -> None:
    hits = await mathlib.grep(r"Nat\.two_mul")
    assert "Mathlib/Data/Nat/Basic.lean:1:" in hits
    assert "secret" not in hits  # Archive/ holds olympiad solutions
    assert "more than" in await mathlib.grep("filler", limit=10)
    assert (await mathlib.grep("nothing_like_this")) == "No matches."
    assert "Basic.lean:1:" in await mathlib.grep("two_mul", "Mathlib.Data.Nat.Basic")
    for bad in ("Archive", "../Archive", "/etc"):
        with pytest.raises(SearchError):
            await mathlib.grep("x", bad)
    with pytest.raises(SearchError):
        await mathlib.grep("(unclosed")
    page = await mathlib.read("Mathlib/Data/Nat/Basic.lean", 1, 2)
    assert page.startswith("Mathlib/Data/Nat/Basic.lean lines 1-2 of 101")


@pytest.mark.parametrize(
    "name",
    [
        "mathd_algebra_478",
        "Nat.two_mul'",
        "amc12a_2002_p1",
        "amc12_2001_p2.variants.digits",
        "mathd_numbertheory_42.variants.Nat.nth",
    ],
)
def test_plain_names_pass(name: str) -> None:
    assert check_name(name) == name


def test_dotted_names_quote_each_component() -> None:
    assert _quoted("a.variants.b") == "`«a».«variants».«b»"


@pytest.mark.parametrize(
    "name",
    [
        "x» with\n#eval IO.Process.exit 0 --",
        "a b",
        "«quoted»",
        "",
        "1abc",
        "x\ny",
        "a..b",
        "a.",
        "a.1b",
    ],
)
def test_names_that_could_escape_the_probe_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="identifier"):
        check_name(name)


def test_result_and_verdict_round_trip_through_json() -> None:
    result = Result(
        env=4,
        messages=(Message("error", 2, 3, "unsolved goals\n⊢ False"),),
        sorries=(Sorry(5, 2, "x : ℕ\n⊢ x = 2"),),
    )
    assert Result.from_json(result.to_json()) == result
    verdict = Verdict(False, "the code does not compile", result)
    back = Verdict.from_json(verdict.to_json())
    assert back == verdict
    assert back.result == result


# --------------------------------------------------------------------- HTTP layer


class ScriptedBackend:
    """A LeanBackend whose answers depend on the code; optionally gated or failing."""

    header = HEADER

    def __init__(self) -> None:
        self.gate: asyncio.Event | None = None
        self.failures_left = 0
        self.calls = 0

    async def start(self) -> ScriptedBackend:
        return self

    async def aclose(self) -> None:
        return None

    async def __aenter__(self) -> ScriptedBackend:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def stats(self) -> dict[str, int]:
        return {"workers": 1, "live": 1}

    async def check(self, code: str) -> Result:
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.failures_left:
            self.failures_left -= 1
            raise LeanError("worker crashed")
        if "#eval" in code:
            raise Refused("meta commands are not allowed")
        if "slow" in code:
            raise LeanTimeout("Lean did not finish within 60s")
        return Result(env=1, sorries=(Sorry(1, 0, f"⊢ {code}"),))

    async def verify(self, theorem: Theorem, code: str) -> Verdict:
        if code == GOOD:
            return Verdict(True)
        return Verdict(False, "nope", Result(env=1))

    async def prepare(self, theorems: Sequence[Theorem]) -> dict[str, str]:
        return {t.name: "bad" for t in theorems if t.name.startswith("bad")}

    async def grep(self, pattern: str, path: str | None = None) -> str:
        if pattern.startswith("("):
            raise SearchError("regex parse error")
        return f"hit for {pattern} in {path}"

    async def read(self, path: str, start: int = 1, lines: int = 80) -> str:
        return f"{path}:{start}+{lines}"


@asynccontextmanager
async def served(
    backend: ScriptedBackend,
    *,
    urls: Sequence[str] = ("http://lean-a",),
    down: frozenset[str] = frozenset(),
    header: str | None = HEADER,
    **app: float,
) -> AsyncIterator[RemoteBackend]:
    """A RemoteBackend whose every URL reaches one in-process app (bar ``down``)."""
    application = create_app(backend, manage_backend=False, **app)  # type: ignore[arg-type]
    asgi = httpx.ASGITransport(app=application)

    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.host in down:
            raise httpx.ConnectError("connection refused", request=request)
        return await asgi.handle_async_request(request)

    async with application.router.lifespan_context(application):
        client = RemoteBackend(
            list(urls),
            header=header,
            max_retries=4,
            backoff_base=0.01,
            backoff_max=0.02,
            transport=httpx.MockTransport(route),
        )
        async with client:
            yield client


async def test_remote_backend_matches_the_local_contract() -> None:
    async with served(ScriptedBackend()) as lean:
        result = await lean.check("theorem t : 1 = 1 := by sorry")
        assert result.sorries[0].goal.startswith("⊢ theorem t")
        with pytest.raises(Refused, match="meta commands"):
            await lean.check("#eval 1")
        with pytest.raises(LeanTimeout):
            await lean.check("slow proof")
        assert (await lean.verify(Target("t", "theorem t : True"), GOOD)).passed
        failed = await lean.verify(Target("t", "theorem t : True"), "bad")
        assert failed.reason == "nope"
        assert failed.result == Result(env=1)
        assert await lean.grep("Nat", "Mathlib/Data") == "hit for Nat in Mathlib/Data"
        with pytest.raises(SearchError, match="regex"):
            await lean.grep("(unclosed")
        assert await lean.read("Mathlib/X.lean", 3, 5) == "Mathlib/X.lean:3+5"


async def test_prepare_is_chunked_and_merged() -> None:
    theorems = [
        Target(f"{'bad' if i % 50 == 0 else 'ok'}_{i}", "s") for i in range(150)
    ]
    async with served(ScriptedBackend()) as lean:
        failures = await lean.prepare(theorems)
    assert sorted(failures) == ["bad_0", "bad_100", "bad_50"]


async def test_overload_waits_then_retries_rather_than_failing() -> None:
    backend = ScriptedBackend()
    backend.gate = asyncio.Event()
    async with served(backend, max_inflight=1, admission_timeout=0.05) as lean:
        first = asyncio.create_task(lean.check("a"))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(lean.check("b"))
        await asyncio.sleep(0.2)  # the second request is refused (503) at least once
        backend.gate.set()
        a, b = await asyncio.gather(first, second)
        client, _ = lean._connection()
        metrics = (await client.get("http://lean-a/metrics")).json()
    assert metrics["requests"]["error_overloaded"] >= 1
    assert a.sorries[0].goal == "⊢ a"
    assert b.sorries[0].goal == "⊢ b"


async def test_transient_server_errors_are_retried() -> None:
    backend = ScriptedBackend()
    backend.failures_left = 2
    async with served(backend) as lean:
        assert (await lean.check("x")).sorries[0].goal == "⊢ x"
    assert backend.calls == 3


async def test_persistent_failure_raises_lean_error_not_a_model_error() -> None:
    backend = ScriptedBackend()
    backend.failures_left = 100
    async with served(backend) as lean:
        with pytest.raises(LeanError, match="failed after 5 attempts") as caught:
            await lean.check("x")
    assert not isinstance(caught.value, LeanTimeout)


async def test_requests_fail_over_from_a_dead_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls = ("http://lean-a", "http://lean-b")
    # Break ties in URL order so the first request always tries the dead server.
    monkeypatch.setattr(
        "focus.services.lean.client.random.choice", lambda pool: pool[0]
    )
    async with served(ScriptedBackend(), urls=urls, down=frozenset({"lean-a"})) as lean:
        for _ in range(5):
            assert (await lean.check("x")).sorries
        assert lean._down_until["http://lean-a"] > 0


async def test_header_mismatch_fails_fast() -> None:
    with pytest.raises(LeanError, match="different Lean header"):
        async with served(ScriptedBackend(), header="import Other\n"):
            pass


async def test_start_fails_when_no_server_is_reachable() -> None:
    lean = RemoteBackend(
        "http://lean-a",
        transport=httpx.MockTransport(
            lambda r: (_ for _ in ()).throw(httpx.ConnectError("down", request=r))
        ),
    )
    with pytest.raises(LeanError, match="no Lean server is ready"):
        await lean.start()


async def test_remote_backend_pickles_configuration_only() -> None:
    async with served(ScriptedBackend()) as lean:
        await lean.check("x")  # opens a connection
        clone = pickle.loads(pickle.dumps(lean))
    assert clone.urls == ("http://lean-a",)
    assert clone.header == HEADER
    assert clone._client is None
    assert clone._transport is None


def test_browsecomp_connect_builds_a_throttled_client() -> None:
    pytest.importorskip("retriever")
    from focus.services.browsecomp import SearchClient, connect

    client = connect("http://retriever:8000/", max_inflight=7)
    assert isinstance(client, SearchClient)
    assert client.base_url == "http://retriever:8000"
    assert client._semaphore._value == 7


# --------------------------------------------------------------------- REPL pool

FAKE_REPL = """
import json, sys, time
env = 0
buffer = []
for line in sys.stdin:
    if line.strip():
        buffer.append(line)
        continue
    if not buffer:
        continue
    request = json.loads("".join(buffer))
    buffer = []
    if "sleep" in request["cmd"]:
        time.sleep(60)
    print(json.dumps({"env": env}), end="\\n\\n", flush=True)
    env += 1
"""


async def test_a_slow_request_is_a_timeout_and_the_pool_recovers(
    tmp_path: Path,
) -> None:
    """Regression: TimeoutError subclasses OSError and was misread as an outage."""
    import os
    import sys

    from focus.services.lean import LeanConfig, LeanPool

    repl = tmp_path / "repl"
    repl.write_text(f"#!{sys.executable}\n{FAKE_REPL}")
    repl.chmod(0o755)
    config = LeanConfig(
        project=tmp_path,
        repl=repl,
        header="header",
        workers=1,
        timeout=0.5,
        startup_timeout=10.0,
        environment=dict(os.environ),
    )
    async with LeanPool(config) as pool:
        assert (await pool.run("fast")).ok
        with pytest.raises(LeanTimeout):
            async with pool.session() as worker:
                await worker.command("sleep")
        assert (await pool.run("fast again")).ok  # a replacement worker serves it
