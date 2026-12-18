"""A character tokenizer whose structural markers are single ids, as in the real ones.

Every family the harness speaks encodes ``<think>``, ``<tool_call>``, ``<|im_end|>``,
``<|start|>`` ... as one added token, and dialects parse on those ids. The shared
:class:`~tests.helpers.FakeChatTokenizer` spells markers out a character per id, which
exercises the multi-id matching path; this one exercises the production path, and
renders a real pinned chat template so appending is tested against real formatting.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment

from focus.codec import Message

TEMPLATES = Path(__file__).parents[2] / "fixtures" / "templates"

#: Marker text -> (id, special). Special ids are dropped by ``skip_special_tokens``,
#: as Qwen's ``<|im_end|>`` is while its ``<think>`` / ``<tool_call>`` are not.
MARKERS: dict[str, tuple[int, bool]] = {
    "<|im_start|>": (1_000_000, True),
    "<|im_end|>": (1_000_001, True),
    "<|endoftext|>": (1_000_002, True),
    "<think>": (1_000_003, False),
    "</think>": (1_000_004, False),
    "<tool_call>": (1_000_005, False),
    "</tool_call>": (1_000_006, False),
    "<tool_response>": (1_000_007, False),
    "</tool_response>": (1_000_008, False),
    "<|start|>": (1_000_009, True),
    "<|message|>": (1_000_010, True),
    "<|eom|>": (1_000_011, True),
    "<|eot|>": (1_000_012, True),
    "<|end_of_text|>": (1_000_013, True),
}
_BY_ID = {i: (text, special) for text, (i, special) in MARKERS.items()}
_SPLIT = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")


class MarkerTokenizer:
    """Markers are one id each; every other character is its code point."""

    chat_template: str | None = None

    def __init__(self, template: str | None = None) -> None:
        if template is not None:
            self.chat_template = (TEMPLATES / template).read_text()
            self._template = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True
            ).from_string(self.chat_template)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for part in _SPLIT.split(text):
            if part in MARKERS:
                ids.append(MARKERS[part][0])
            else:
                ids.extend(ord(c) for c in part)
        return ids

    def literal(self, text: str) -> list[int]:
        """``text`` spelled out one character per id, markers included."""
        return [ord(c) for c in text]

    def decode(
        self, token_ids: Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        out: list[str] = []
        for token in token_ids:
            if token in _BY_ID:
                text, special = _BY_ID[token]
                if not (skip_special_tokens and special):
                    out.append(text)
            else:
                out.append(chr(token))
        return "".join(out)

    def apply_chat_template(
        self,
        conversation: Sequence[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
        return_tensors: str | None,
    ) -> list[int]:
        del tokenize, return_dict, return_tensors
        text = self._template.render(
            messages=list(conversation),
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )
        return self.encode(text)
