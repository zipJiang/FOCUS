"""Tool calls a backend hands back as *structure*, not as text.

A hosted chat model given real ``tools`` returns ``message.tool_calls`` -- a field
beside the completion, in the API's own shape -- and its completion text contains no
call at all. This dialect reads that channel.

The price is exactness, which is why :attr:`NativeDialect.trainable` is ``False``: the
call never was tokens, so a training pass over this turn's ids would be a pass over the
prose around an action it cannot see. Its turns cannot be extended by appending tokens
either, since the backend's own template is unknowable.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, ClassVar

from focus.codec import Message
from focus.generation.dialects.arguments import json_object
from focus.generation.dialects.base import Dialect, ParsedTurn, ToolCall, TurnBuilder
from focus.generation.dialects.plain import text_turn
from focus.generation.types import GenerateResult


class NativeDialect(Dialect):
    """Read a backend's structured ``tool_calls`` into the env's :class:`ToolTurn`."""

    name: ClassVar[str] = "native"
    trainable: ClassVar[bool] = False
    requires_native_channel: ClassVar[bool] = True

    def parse(
        self,
        result: GenerateResult,
        *,
        prefix: Sequence[int] = (),
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        del prefix, tools  # the API's arguments are JSON: typed as the model wrote them
        if result.native_tool_calls is None:
            # `None` is the backend saying it has no structured channel at all, and
            # every call would otherwise decode as an answer.
            raise RuntimeError(
                "no native tool-call channel on this backend: this dialect reads a "
                + "backend's own `message.tool_calls`, which only a tools-aware chat "
                + "backend provides. Run it against `OpenAIChatPolicy`, or use an "
                + "in-band dialect (`hermes` / `qwen_xml` / `muse`)"
            )
        turn = TurnBuilder(self, result.tokens)
        turn.say(result.text)
        turn.span("text", 0, len(turn.tokens))
        for call in result.native_tool_calls:
            turn.call(
                call.name,
                json_object(call.arguments),
                raw=call.arguments,
                call_id=call.call_id,
            )
        return turn.build(result.stop_reason)

    def parse_tokens(
        self,
        tokens: Sequence[int],
        *,
        prefix: Sequence[int] = (),
        stop_reason: str = "stop",
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> ParsedTurn:
        """Tokens alone carry no native calls: the text, and nothing else."""
        del prefix, tools
        return text_turn(self, tokens, stop_reason)

    def reply_message(
        self, parsed: ParsedTurn, result: GenerateResult | None = None
    ) -> Message:
        """The API's own shape: content, ``tool_calls``, and any opaque output items.

        Each call's arguments go back as the JSON text the API sent, when known.
        """
        sent = {
            call.call_id: call.arguments
            for call in (result.native_tool_calls if result is not None else None) or ()
        }
        message: Message = {
            "role": "assistant",
            "content": result.text if result is not None else parsed.turn.text,
        }
        if parsed.turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": sent.get(call.call_id, _json(call)),
                    },
                }
                for call in parsed.turn.tool_calls
            ]
        if result is not None and result.native_output:
            message["native_output"] = deepcopy(result.native_output)
        return message


def _json(call: ToolCall) -> str:
    if call.raw is not None:
        return call.raw
    return json.dumps(call.arguments, ensure_ascii=False)


__all__ = ["NativeDialect"]
