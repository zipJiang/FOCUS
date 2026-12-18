"""Argument helpers shared by the toolkit's tools."""

from __future__ import annotations

from typing import Any


def _as_int(args: dict[str, Any], key: str, default: int, *, lo: int, hi: int) -> int:
    """An integer argument, clamped into range.

    The *type* is already settled: the dialect read the value by the tool's schema
    (Qwen3.5's XML ``3`` arrives as ``3``) and ``BaseTool.verify_args`` rejected a
    mistyped one. All that is left is the default and the range.
    """
    raw = args.get(key)
    return default if raw is None else max(lo, min(hi, int(raw)))
