"""The critic's HTTP API, on rank 0. See :mod:`focus.services.critic.service`.

=======================  ==============================================================
``POST /begin_step``     ``{"step"}`` -> ``{"version"}``
``POST /predict``        ``{"contexts"}`` -> ``{"version", "values"}``
``POST /end_step``       ``{"step", "records": [{"context", "target"}]}``
``POST /save``           ``{"path"?}`` -> ``{"path"}``
``GET /status``          the protocol's state and the last training metrics
``GET /health``          ``{"ok": true}``
=======================  ==============================================================

A request out of step with the critic -- no step open, a step out of order -- is
``409``; an invalid request (a context too long, a target out of range) is ``400``.
Tokenizing runs in a thread, overlapping whatever the model is doing.
"""

# No `from __future__ import annotations`: FastAPI must resolve the request models,
# which are local to create_app, from the endpoint signatures.
import asyncio
from typing import Any

from focus.services.critic.service import CriticService, StepConflict


def create_app(service: CriticService) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    class Step(BaseModel):
        step: int

    class Predict(BaseModel):
        contexts: list[str]

    class Record(BaseModel):
        context: str
        target: float

    class EndStep(BaseModel):
        step: int
        records: list[Record]

    class Save(BaseModel):
        path: str | None = None

    app = FastAPI(title="FOCUS critic")

    @app.exception_handler(StepConflict)
    async def conflict(_: Request, exc: StepConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def invalid(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/status")
    async def status() -> dict[str, Any]:
        return service.status()

    @app.post("/begin_step")
    async def begin_step(body: Step) -> dict[str, str]:
        return {"version": await asyncio.wrap_future(service.begin_step(body.step))}

    @app.post("/predict")
    async def predict(body: Predict) -> dict[str, Any]:
        future = await asyncio.to_thread(service.predict, body.contexts)
        version, values = await asyncio.wrap_future(future)
        return {"version": version, "values": values}

    @app.post("/end_step")
    async def end_step(body: EndStep) -> dict[str, Any]:
        contexts = [r.context for r in body.records]
        targets = [r.target for r in body.records]
        return await asyncio.to_thread(service.end_step, body.step, contexts, targets)

    @app.post("/save")
    async def save(body: Save) -> dict[str, str]:
        return {"path": await asyncio.wrap_future(service.save(body.path))}

    return app


__all__ = ["create_app"]
