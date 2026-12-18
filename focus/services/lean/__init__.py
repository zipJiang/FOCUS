"""Lean 4 checking as a service: a warm REPL pool, a proof verifier, Mathlib search.

Use :class:`LocalBackend` in one process, or run ``python -m focus.services.lean
serve`` on CPU nodes and point :class:`RemoteBackend` at them from any number of
rollout processes. Both satisfy :class:`LeanBackend`. Setup and operations:
``focus/services/lean/README.md``. The HTTP server needs ``pip install 'focus[lean]'``;
everything else here (including the client) uses only core dependencies.
"""

from .backend import LeanBackend, LocalBackend
from .client import RemoteBackend
from .mathlib import Mathlib, SearchError
from .pool import (
    LeanConfig,
    LeanError,
    LeanPool,
    LeanTimeout,
    Message,
    Result,
    Sorry,
    header_digest,
)
from .verify import ALLOWED_AXIOMS, Refused, Target, Theorem, Verdict, Verifier, screen

__all__ = [
    "ALLOWED_AXIOMS",
    "LeanBackend",
    "LeanConfig",
    "LeanError",
    "LeanPool",
    "LeanTimeout",
    "LocalBackend",
    "Mathlib",
    "Message",
    "Refused",
    "RemoteBackend",
    "Result",
    "SearchError",
    "Sorry",
    "Target",
    "Theorem",
    "Verdict",
    "Verifier",
    "header_digest",
    "screen",
]
