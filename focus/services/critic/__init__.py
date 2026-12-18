"""The critic as a service: one learner that both serves predictions and trains.

Run ``python -m focus.services.critic serve`` under ``accelerate launch`` and point
:class:`ServedCritic` at it from search. The server works in steps (see
:mod:`focus.services.critic.service`): a step's predictions all use one critic
version, and the critic trains on that step's targets before the next step begins.
Setup and operations: ``focus/services/critic/README.md``.

The client uses only core dependencies; the server needs ``pip install
'focus[critic]'`` (torch, Accelerate, FastAPI, uvicorn).
"""

from .client import CriticServiceError, ServedCritic

__all__ = ["CriticServiceError", "ServedCritic"]
