"""The critic server's client: a :class:`~focus.critic.Critic` for search.

:class:`ServedCritic` scores checkpoints with the served critic and drives its step
protocol. Every prediction made while a step is open is scored by that step's
critic -- the server guarantees it -- so any number of :class:`ServedCritic`
instances, built anywhere, agree within a step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from focus.critic import HTTPCritic


class CriticServiceError(RuntimeError):
    """The critic server refused a request; ``status`` is its HTTP code."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"critic server {status}: {detail}")
        self.status = status


class ServedCritic(HTTPCritic):
    """A critic served by ``python -m focus.services.critic serve``."""

    async def _call(self, method: str, path: str, body: Any = None) -> Any:
        resp = await self._http().request(method, path, json=body)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise CriticServiceError(resp.status_code, str(detail))
        return resp.json()

    async def predict(self, contexts: Sequence[str]) -> list[float]:
        reply = await self._call("POST", "/predict", {"contexts": list(contexts)})
        return [float(v) for v in reply["values"]]

    async def begin_step(self, step: int) -> str:
        """Open step ``step``, scored by the critic trained through ``step - 1``;
        returns that critic's version."""
        return str((await self._call("POST", "/begin_step", {"step": step}))["version"])

    async def end_step(self, step: int, records: Sequence[Mapping[str, Any]]) -> Any:
        """Close step ``step`` and queue training on its critic records -- FOCUS's
        exported critic lane. Returns once the server has queued them."""
        rows = [
            {"context": r["context"], "target": float(r["target"])} for r in records
        ]
        return await self._call("POST", "/end_step", {"step": step, "records": rows})

    async def status(self) -> Any:
        return await self._call("GET", "/status")

    async def save(self, path: str | None = None) -> str:
        return str((await self._call("POST", "/save", {"path": path}))["path"])


__all__ = ["CriticServiceError", "ServedCritic"]
