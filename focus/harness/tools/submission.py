"""The terminal action: ending an episode by *calling* a tool, not by staying silent.

The older convention was that an assistant turn with no tool call **is** the answer.
That reads the ending off an absence, and an absence is a weak signal: a model
post-trained on tool use keeps emitting calls, so the ending it produces most naturally
is the one the convention cannot see.

Ending is therefore an environment's tool like any other, chosen by the environment: a
tool whose ``terminal`` attribute is true ends the episode when called.
:class:`SubmitTool` is the stock one -- its arguments *are* the answer, typed by a
schema the env chooses, so a task wanting an answer plus a citation asks for two fields
rather than parsing them back out of prose. An env may register several terminal tools
(``submit`` and ``give_up``, say) or none; nothing about it lives in the dialects or the
agent. :class:`~focus.harness.tools.environment.ToolEnv` hands the env's hooks a
:class:`Submission` describing how the episode ended.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from focus.generation.dialects import ToolCall
from focus.harness.tools.base import BaseTool, Tool

DEFAULT_DESCRIPTION = (
    "Submit your final answer. This ends the task: no tool call after it will run, so "
    + "call it only once the answer is settled."
)


def is_terminal(tool: Tool) -> bool:
    """Whether calling ``tool`` ends the episode."""
    return bool(getattr(tool, "terminal", False))


@dataclass(frozen=True)
class SubmitFields:
    """Optional answer storage for a task state dataclass."""

    answer: str | None = None


@dataclass(frozen=True)
class Submission:
    """How an episode ended: a terminal tool's verified call, or a text reply.

    ``tool`` and ``call`` are ``None`` for a text ending (an env with no terminal tool
    ends on the first reply without a call); ``payload`` is then empty and ``text``
    holds the reply.
    """

    payload: Mapping[str, Any] = field(default_factory=dict)
    call: ToolCall | None = None
    tool: Tool | None = None
    text: str = ""

    @property
    def answer(self) -> str | None:
        """The answer string: the terminal tool's ``field`` argument, else the text."""
        if self.tool is None:
            return self.text
        value = self.payload.get(getattr(self.tool, "field", "answer"))
        return None if value is None else str(value)


class SubmitTool(BaseTool):
    """A terminal tool: its arguments are the answer, and calling it ends the episode.

    The default schema takes one string. Pass ``parameters`` (and ``field``, naming
    which key holds the answer for :attr:`Submission.answer`) to demand more structure.
    Register it among an environment's tools to make it that environment's ending.
    """

    terminal = True
    name = "submit"
    description = DEFAULT_DESCRIPTION
    parameters = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "your final answer, in the form the task asked for",
            }
        },
        "required": ["answer"],
    }

    def __init__(
        self,
        *,
        name: str = "submit",
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        field: str = "answer",
    ) -> None:
        self.name = name
        self.description = description or DEFAULT_DESCRIPTION
        if parameters is not None:
            self.parameters = parameters
        #: Which argument holds the answer, for envs that just want the string.
        self.field = field

    def call(self, params: str | dict[str, Any], **kwargs: object) -> str:
        # A terminal tool ends the episode instead of being dispatched; this runs only
        # if one is registered with an env that does not end on terminal tools.
        del params, kwargs
        return (
            f"{self.name} is not wired up in this environment, so nothing was recorded."
        )


__all__ = [
    "DEFAULT_DESCRIPTION",
    "Submission",
    "SubmitFields",
    "SubmitTool",
    "is_terminal",
]
