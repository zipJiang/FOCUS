"""Qwen3.5's dialect: nested ``<function=...>`` XML inside each ``<tool_call>`` block.

::

    <tool_call>
    <function=search>
    <parameter=query>
    who founded it
    </parameter>
    </function>
    </tool_call>

The template has nowhere to put a type, so every parameter arrives as text
(:attr:`~QwenXMLDialect.text_arguments`) and is read by the tool's schema -- the
same conversion vLLM's ``qwen3_xml`` tool parser makes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar

from focus.generation.dialects.think import ThinkDialect

_FUNCTION = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)\s*>\n?(.*?)\n?</parameter>", re.DOTALL)


class QwenXMLDialect(ThinkDialect):
    """Qwen3.5 tool calls: the shared turn grammar, an XML block body."""

    name: ClassVar[str] = "qwen_xml"
    text_arguments: ClassVar[bool] = True

    def decode_call(self, body: str) -> tuple[str, Mapping[str, Any] | None]:
        match = _FUNCTION.search(body)
        if match is None:
            return "", None
        return match.group(1).strip(), dict(_PARAMETER.findall(match.group(2)))

    def write_call(self, name: str, arguments: Mapping[str, str]) -> str:
        params = "".join(
            f"<parameter={key}>\n{value}\n</parameter>\n"
            for key, value in arguments.items()
        )
        return f"<function={name}>\n{params}</function>"


__all__ = ["QwenXMLDialect"]
