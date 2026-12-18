"""Canonical identities for the fixed repository tool interface."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .metrics import relative_path
from .repository import MAX_HITS, READ_LINES


def call_key(name: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
    """Canonicalize valid defaults so omitted page sizes don't hide exact repeats."""
    args = dict(arguments)
    written = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    try:
        if name in {"list", "grep", "read"} and args.get("path") is not None:
            args["path"] = relative_path(args["path"], allow_root=name != "read")
        if name == "read":
            _default(args, "start", 1)
            _default(args, "lines", READ_LINES)
        elif name == "grep":
            _default(args, "max_hits", MAX_HITS)
            args.setdefault("path", None)
        if name == "grep" and args.get("path") in {None, "", "."}:
            args["path"] = None
        if name == "list":
            # Explicit root lists to depth two; omitted/null path lists depth one.
            args.setdefault("path", None)
        return name, json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return name, written


def _default(args: dict[str, Any], key: str, value: int) -> None:
    """An omitted (absent or null) page size reads as its default."""
    if args.get(key) is None:
        args[key] = value
