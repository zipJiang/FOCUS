"""The Nous/Hermes dialect (Qwen2.5): a JSON object inside each ``<tool_call>``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, ClassVar

from focus.generation.dialects.arguments import json_object
from focus.generation.dialects.think import ThinkDialect

_DECODER = json.JSONDecoder()


class HermesDialect(ThinkDialect):
    """``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.

    The object is located with :meth:`json.JSONDecoder.raw_decode` from the first
    ``{``, so prose around it and braces inside string values are handled. Arguments
    keep their JSON types.
    """

    name: ClassVar[str] = "hermes"

    def decode_call(self, body: str) -> tuple[str, Mapping[str, Any] | None]:
        start = body.find("{")
        if start == -1:
            return "", None
        try:
            obj, _ = _DECODER.raw_decode(body, start)
            name = str(obj["name"])
            args = obj.get("arguments", {})
        except (ValueError, KeyError, TypeError):
            return "", None
        if isinstance(args, str):  # arguments sent as JSON text, OpenAI-style
            args = json_object(args)
        return name, args if isinstance(args, dict) else None

    def write_call(self, name: str, arguments: Mapping[str, str]) -> str:
        return json.dumps({"name": name, "arguments": dict(arguments)})


__all__ = ["HermesDialect"]
