"""The ``<think>`` / ``<tool_call>`` family: Qwen3.5's XML and Hermes' JSON bodies."""

from __future__ import annotations

import pytest

from focus.codec import ChatCodec
from focus.generation.dialects import (
    HermesDialect,
    Issue,
    QwenXMLDialect,
    Span,
    ThinkDialect,
)
from tests.generation.dialects._tokenizers import MarkerTokenizer
from tests.helpers import parse_turn

OPEN = "<|im_start|>assistant\n<think>\n"  # Qwen3.5's generation prompt ends here
XML = (
    "<tool_call>\n<function=search>\n<parameter=query>\nwho founded it\n"
    + "</parameter>\n</function>\n</tool_call>"
)
JSON_CALL = (
    '<tool_call>\n{"name": "search", "arguments": {"query": "x", "k": 3}}\n'
    + "</tool_call>"
)


def _qwen() -> tuple[QwenXMLDialect, MarkerTokenizer]:
    tokenizer = MarkerTokenizer()
    return QwenXMLDialect(ChatCodec(tokenizer)), tokenizer


def _parse(text: str, *, prefix: str = OPEN, stop_reason: str = "stop"):
    dialect, tokenizer = _qwen()
    return dialect.parse_tokens(
        tokenizer.encode(text),
        prefix=tokenizer.encode(prefix),
        stop_reason=stop_reason,
    )


def test_reasoning_text_and_call_are_disjoint_slices() -> None:
    parsed = _parse(f"I should look.\n</think>\n\nLet me look.\n{XML}<|im_end|>")
    turn = parsed.turn
    assert turn.reasoning == "I should look."
    assert turn.text == "Let me look."
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("search", {"query": "who founded it"})
    ]
    assert turn.issues == ()


def test_spans_tile_the_completion_and_label_each_part() -> None:
    parsed = _parse(f"R\n</think>\n\nT{XML}<|im_end|>")
    assert parsed.spans[0].start == 0
    assert parsed.spans[-1].end == len(parsed.tokens)
    assert all(
        a.end == b.start for a, b in zip(parsed.spans, parsed.spans[1:], strict=False)
    )
    kinds = [span.kind for span in parsed.spans]
    assert kinds == ["reasoning", "markup", "text", "call", "markup"]
    call = next(span for span in parsed.spans if span.kind == "call")
    # the call span is the whole block, markers included: one action, one span
    dialect, _ = _qwen()
    assert dialect.text(parsed.tokens, call.start, call.end) == XML


def test_an_opened_think_with_no_close_is_unclosed_reasoning() -> None:
    # The prompt opened <think>; a completion cut off before </think> said nothing.
    parsed = _parse("still thinking", stop_reason="length")
    assert parsed.turn.reasoning == "still thinking"
    assert parsed.turn.text == ""
    assert set(parsed.issues) == {
        Issue.UNCLOSED_REASONING,
        Issue.TRUNCATED,
        Issue.EMPTY,
    }


def test_without_an_opener_a_turn_with_no_close_is_all_visible() -> None:
    # Qwen2.5 / non-thinking templates: nothing opened reasoning.
    parsed = _parse("The answer is 42<|im_end|>", prefix="<|im_start|>assistant\n")
    assert parsed.turn.text == "The answer is 42"
    assert parsed.turn.reasoning == ""
    assert parsed.issues == ()


def test_a_close_with_no_opener_in_sight_ends_reasoning() -> None:
    # qwen-agent's reading: everything before </think> was thought.
    parsed = _parse("thought</think>said", prefix="")
    assert (parsed.turn.reasoning, parsed.turn.text) == ("thought", "said")


def test_the_model_may_open_its_own_think_block() -> None:
    parsed = _parse("\n<think>\nhmm\n</think>\n\nok", prefix="<|im_start|>assistant\n")
    assert (parsed.turn.reasoning, parsed.turn.text) == ("hmm", "ok")


def test_a_call_inside_reasoning_never_fires() -> None:
    parsed = _parse(f"I could write {XML} but wait\n</think>\n\nActually, done.")
    assert parsed.turn.tool_calls == ()
    assert parsed.turn.text == "Actually, done."
    assert Issue.CALL_IN_REASONING in parsed.issues


def test_a_marker_spelled_out_as_text_is_flagged_not_obeyed() -> None:
    # The model wrote "<tool_call>" character by character, not the marker token:
    # those are not the tokens the template renders, so it is not a call.
    dialect, tokenizer = _qwen()
    tokens = [
        *tokenizer.encode("r</think>\n\n"),
        *tokenizer.literal(XML),
        *tokenizer.encode("<|im_end|>"),
    ]
    parsed = dialect.parse_tokens(tokens, prefix=tokenizer.encode(OPEN))
    assert parsed.turn.tool_calls == ()
    assert Issue.LITERAL_MARKER in parsed.issues


def test_an_undecodable_block_is_a_nameless_call_not_an_answer() -> None:
    parsed = _parse("r</think><tool_call>garbage</tool_call>")
    call = parsed.turn.tool_calls[0]
    assert (call.name, call.arguments, call.raw) == ("", {}, "garbage")
    assert Issue.UNDECODABLE_CALL in parsed.issues


def test_hermes_keeps_the_name_of_a_call_whose_arguments_are_not_an_object() -> None:
    turn = parse_turn(
        'r</think><tool_call>{"name": "f", "arguments": [1]}</tool_call>',
        HermesDialect,
    )
    assert (turn.tool_calls[0].name, turn.tool_calls[0].arguments) == ("f", {})
    assert turn.tool_calls[0].raw is not None
    assert Issue.UNDECODABLE_CALL in turn.issues


def test_a_block_cut_off_before_its_close_is_still_read() -> None:
    body = XML.removesuffix("</tool_call>")
    parsed = _parse(f"r</think>{body}", stop_reason="length")
    assert [c.name for c in parsed.turn.tool_calls] == ["search"]
    assert {Issue.UNCLOSED_CALL, Issue.TRUNCATED} <= set(parsed.issues)


def test_parallel_calls_get_distinct_deterministic_ids() -> None:
    text = f"r</think>{XML}\n{XML}<|im_end|>"
    first = _parse(text).turn.tool_calls
    assert len({c.call_id for c in first}) == 2
    assert all(c.call_id for c in first)
    assert _parse(text).turn.tool_calls == first  # replay reproduces history
    other = _parse(f"r2</think>{XML}<|im_end|>").turn.tool_calls
    assert other[0].call_id not in {c.call_id for c in first}


def _xml(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _schema(name: str, **types: object) -> dict[str, object]:
    properties = {
        key: kind if isinstance(kind, dict) else {"type": kind}
        for key, kind in types.items()
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": properties},
        },
    }


def test_parameters_are_typed_by_the_offered_schema() -> None:
    dialect, tokenizer = _qwen()
    block = _xml(
        "read",
        docid="40103",
        offset="6000",
        ratio="0.5",
        exact="true",
        flags='["a", 1]',
        where='{"x": 1}',
        note="None",
    )
    tools = [
        _schema(
            "read",
            docid="string",
            offset="integer",
            ratio="number",
            exact="boolean",
            flags="array",
            where="object",
            note={"type": ["integer", "null"]},
        )
    ]
    tokens = tokenizer.encode(f"t</think>{block}")
    call = dialect.parse_tokens(tokens, tools=tools).turn.tool_calls[0]
    assert call.arguments == {
        "docid": "40103",  # declared a string: stays one, digits and all
        "offset": 6000,
        "ratio": 0.5,
        "exact": True,
        "flags": ["a", 1],
        "where": {"x": 1},
        "note": None,  # the template's `string` filter writes None as "None"
    }
    # Without a schema (or for a tool not offered) every value stays text.
    untyped = dialect.parse_tokens(tokens).turn.tool_calls[0]
    assert untyped.arguments["offset"] == "6000"


def test_text_that_is_not_the_declared_type_stays_text_for_validation() -> None:
    dialect, tokenizer = _qwen()
    tools = [_schema("read", offset="integer", limit="integer")]
    tokens = tokenizer.encode(f"t</think>{_xml('read', offset='ten', limit='')}")
    call = dialect.parse_tokens(tokens, tools=tools).turn.tool_calls[0]
    assert call.arguments == {"offset": "ten", "limit": None}  # empty = omitted


def test_json_formats_keep_the_types_the_model_wrote() -> None:
    # Hermes carries its own types: a schema never rewrites them (validation judges).
    tools = [_schema("search", query="integer", k="string")]
    dialect = HermesDialect(ChatCodec(MarkerTokenizer()))
    tokens = dialect.codec.encode(f"r</think>{JSON_CALL}")
    call = dialect.parse_tokens(tokens, tools=tools).turn.tool_calls[0]
    assert call.arguments == {"query": "x", "k": 3}


def test_hermes_reads_a_json_object_with_prose_and_braces_around_it() -> None:
    text = (
        'r</think><tool_call>\nsure: {"name": "f", "arguments": {"s": "a}b"}} ok\n'
        + "</tool_call>"
    )
    turn = parse_turn(text, HermesDialect)
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [("f", {"s": "a}b"})]


def test_hermes_keeps_json_types() -> None:
    turn = parse_turn(f"r</think>{JSON_CALL}", HermesDialect)
    assert turn.tool_calls[0].arguments == {"query": "x", "k": 3}


def test_multi_id_markers_agree_with_single_id_markers() -> None:
    # The shared fake tokenizer spells markers out per character; parsing matches
    # them as id sequences, so it reads the same turn as the single-id path.
    def readable(turn):  # call ids hash the tokens, which differ by tokenizer
        calls = [(c.name, c.arguments) for c in turn.tool_calls]
        return turn.reasoning, turn.text, calls, turn.issues

    text = f"r</think>T{XML}"
    assert readable(parse_turn(text, QwenXMLDialect)) == readable(
        _parse(text, prefix="").turn
    )


@pytest.mark.parametrize("cls", [HermesDialect, QwenXMLDialect])
def test_example_call_is_read_back_as_that_call(cls: type[ThinkDialect]) -> None:
    dialect = cls(ChatCodec(MarkerTokenizer()))
    example = dialect.example_call("submit", {"answer": "ANSWER"})
    turn = dialect.parse_tokens(dialect.codec.encode(f"r</think>{example}")).turn
    assert [(c.name, c.arguments) for c in turn.tool_calls] == [
        ("submit", {"answer": "ANSWER"})
    ]


def test_history_keeps_the_raw_completion_without_special_tokens() -> None:
    dialect, tokenizer = _qwen()
    parsed = dialect.parse_tokens(tokenizer.encode(f"R\n</think>\n\nT{XML}<|im_end|>"))
    assert dialect.reply_message(parsed) == {
        "role": "assistant",
        "content": f"R\n</think>\n\nT{XML}",
    }


def test_view_reads_a_raw_history_message_as_a_turn() -> None:
    dialect, _ = _qwen()
    view = dialect.view({"role": "assistant", "content": f"R\n</think>\n\nT{XML}"})
    assert (view.reasoning, view.text) == ("R", "T")
    assert [c.name for c in view.tool_calls] == ["search"]
    assert dialect.view({"role": "tool", "content": "result"}).text == "result"


def test_spans_are_spans() -> None:
    assert len(Span("text", 3, 7)) == 4
