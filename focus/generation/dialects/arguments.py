"""Tool-call arguments as JSON values, whichever format the model wrote them in.

A JSON format (Hermes, an API's ``tool_calls``) carries its own types. A format that
writes every value as text (Qwen3.5's ``<parameter=...>``, Muse's
``<atem:parameter ...>``) does not: its chat template renders a string argument as
itself and anything else through a ``tojson`` / ``string`` filter, so ``3`` and ``"3"``
look the same on the page. :func:`typed_arguments` undoes that rendering with the one
thing that tells them apart -- the tool's schema -- so a tool receives ``3`` from every
model, and only *validates* (``BaseTool.verify_args``) rather than guessing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

#: How the templates' ``string`` filter spells the scalars JSON spells otherwise.
_PYTHON_LITERALS: dict[str, Any] = {"True": True, "False": False, "None": None}


def declared_types(spec: Mapping[str, Any] | None) -> frozenset[str]:
    """The JSON types a property schema allows; empty when it does not say."""
    if not spec:
        return frozenset()
    kind = spec.get("type")
    if isinstance(kind, str):
        return frozenset((kind,))
    if isinstance(kind, list):
        return frozenset(kind)
    options = spec.get("anyOf") or spec.get("oneOf") or ()
    return frozenset().union(*(declared_types(option) for option in options))


def schema_properties(
    tools: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Each tool's parameter properties by tool name, from OpenAI tool schemas."""
    out: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        function = tool.get("function", tool)
        out[function["name"]] = function.get("parameters", {}).get("properties", {})
    return out


def typed_arguments(
    written: Mapping[str, str], properties: Mapping[str, Any]
) -> dict[str, Any]:
    """Text-written arguments read as the JSON values their schema declares.

    A property declared a string (or allowing one), or not declared at all, keeps its
    text. Any other is read as JSON -- or as the ``True`` / ``False`` / ``None`` a
    template's ``string`` filter writes -- and an empty value as omitted (``None``).
    Text that reads as neither stays text, for validation to report.
    """
    return {key: _typed(value, properties.get(key)) for key, value in written.items()}


def _typed(text: str, spec: Mapping[str, Any] | None) -> Any:
    kinds = declared_types(spec)
    if not kinds or "string" in kinds:
        return text
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return _PYTHON_LITERALS.get(stripped, text)


def json_object(text: str) -> dict[str, Any] | None:
    """``text`` decoded as a JSON object, or ``None`` if it is not one."""
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


__all__ = ["declared_types", "json_object", "schema_properties", "typed_arguments"]
