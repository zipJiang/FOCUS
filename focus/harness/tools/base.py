"""The Nous/Hermes tool contract, aligned with qwen-agent's ``BaseTool``.

A tool is anything the model can invoke by name with JSON arguments. The :class:`Tool`
protocol is structural, so a real ``qwen_agent.tools.BaseTool`` instance satisfies it --
no dependency in either direction: tools written for qwen-agent drop straight in, and
ours run in their framework. :func:`tool_schema` turns a tool into the OpenAI function
schema the Qwen chat template renders into its ``<tools>`` block; :func:`dispatch` runs
a parsed call and turns every failure (unknown tool, bad args, an exception) into text
the model reads back -- a tool fault must never kill a rollout (qwen-agent's rule).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from focus.generation.dialects.arguments import declared_types

if TYPE_CHECKING:
    from focus.harness.workspace.base import Workspace


@runtime_checkable
class Tool(Protocol):
    """A callable the model may invoke. Structurally like a qwen-agent tool."""

    name: str
    description: str
    #: OpenAI-style JSON Schema for the args (``{"type","properties","required"}``).
    parameters: dict[str, Any]

    #: ``kwargs`` is the per-call context :func:`dispatch` forwards (``workspace=``,
    #: and whatever else an env threads through). Deliberately ``Any``, not
    #: ``object``: the context is open, and a tool that consumes one of those
    #: keywords declares it with its real type (see ``StorageTool.call``) -- which
    #: against a narrower ``object`` would be an LSP violation.
    def call(
        self, params: str | dict[str, Any], **kwargs: Any
    ) -> str | Awaitable[str]: ...


def tool_schema(tool: Tool) -> dict[str, Any]:
    """The OpenAI function schema the chat template renders into ``<tools>``."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


class ToolError(Exception):
    """A bad-argument problem surfaced back to the model as the tool result string."""


class BaseTool(ABC):
    """Author a tool by subclassing: set name/description/parameters, define ``call``.

    Mirrors ``qwen_agent.tools.base.BaseTool``: :attr:`function` self-describes, and
    :meth:`verify_args` checks the model's arguments against the declared schema.
    """

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}

    @property
    def function(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def validate_workspace(self, workspace: Workspace) -> None:
        """Check this tool's workspace requirements before generation.

        ToolEnv calls this optional hook for each tool. Stateless tools accept
        any workspace; tools that read or write state can require capabilities.
        """
        return None

    def verify_args(self, params: str | Mapping[str, Any]) -> dict[str, Any]:
        """Check ``params`` against :attr:`parameters`: required keys, declared types.

        ``params`` is the call's arguments (JSON text is accepted too, as qwen-agent
        passes it). Returns a fresh dict the tool may change.
        """
        data = dict(params) if isinstance(params, Mapping) else _loads(params)
        required = self.parameters.get("required", [])
        missing = [k for k in required if data.get(k) is None]  # null is omitted
        if missing:
            raise ToolError(f"missing required argument(s): {', '.join(missing)}")
        return _checked(data, self.parameters.get("properties", {}))

    @abstractmethod
    def call(
        self, params: str | dict[str, Any], **kwargs: Any
    ) -> str | Awaitable[str]: ...


def _loads(params: str) -> dict[str, Any]:
    try:
        data = json.loads(params)
    except (ValueError, TypeError) as exc:
        raise ToolError(f"arguments are not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolError("arguments must be a JSON object")
    return data


#: Whether a value is of a JSON Schema type. ``bool`` is excluded from the numbers
#: (Python's ``True == 1``); an integral float is an integer, as JSON Schema says.
_IS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: (
        (isinstance(v, int) and not isinstance(v, bool))
        or (isinstance(v, float) and v.is_integer())
    ),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list | tuple),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _checked(data: dict[str, Any], properties: dict[str, Any]) -> dict[str, Any]:
    """``data`` if every value has its declared type, else :class:`ToolError`.

    Nothing is converted: arguments arrive as JSON values whichever format the model
    wrote (the dialect read them -- see ``ToolCall.arguments``), so a wrong type is
    the model's mistake, reported for it to fix. ``None`` passes, as an omitted value
    (:meth:`BaseTool.verify_args` rejects it for a required key); an integral float
    becomes an ``int``.
    """
    out = dict(data)
    for key, value in data.items():
        kinds = declared_types(properties.get(key))
        if value is None or not kinds:
            continue
        if not any(_IS.get(kind, lambda _: True)(value) for kind in kinds):
            names = " or ".join(sorted(kinds))
            article = "an" if names[0] in "aeiou" else "a"
            raise ToolError(f"`{key}` must be {article} {names}, got {value!r}")
        if isinstance(value, float) and kinds == {"integer"}:
            out[key] = int(value)
    return out


__all__ = ["BaseTool", "Tool", "ToolError", "tool_schema"]
