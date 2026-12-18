"""Muse Glimmer's addressed messages, read off token ids."""

from __future__ import annotations

from focus.codec import ChatCodec
from focus.generation.dialects import Issue, MuseDialect
from tests.generation.dialects._tokenizers import MarkerTokenizer
from tests.helpers import FakeChatTokenizer


def _invoke(name: str, **params: str) -> str:
    body = "".join(
        f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items()
    )
    return (
        f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}'
        + "</atem:invoke>\n</atem:function_calls>"
    )


def _to(recipient: str, body: str, end: str = "<|eom|>") -> str:
    return f"<|start|>assistant to={recipient}<|message|>{body}{end}"


# The shape of a live gh206 sample: the prompt ends at `<|start|>assistant`, so the
# completion opens on a bare header; parallel calls are one message each.
PARALLEL = (
    " to=self<|message|>We need to search both.\n\n<|eom|>"
    + _to("search", _invoke("search", query="Mozilla founder", k="5"))
    + _to("search", _invoke("search", query="Netscape founder", k="5"), "<|eot|>")
)


def _dialect() -> MuseDialect:
    return MuseDialect(ChatCodec(MarkerTokenizer()))


def _parse(text: str, *, stop_reason: str = "stop"):
    dialect = _dialect()
    return dialect.parse_tokens(dialect.codec.encode(text), stop_reason=stop_reason)


def _calls(parsed) -> list[tuple[str, dict[str, str]]]:
    return [(c.name, c.arguments) for c in parsed.turn.tool_calls]


def test_reasoning_and_parallel_calls() -> None:
    parsed = _parse(PARALLEL)
    assert parsed.turn.reasoning == "We need to search both."
    assert parsed.turn.text == ""
    assert _calls(parsed) == [
        ("search", {"query": "Mozilla founder", "k": "5"}),
        ("search", {"query": "Netscape founder", "k": "5"}),
    ]
    assert parsed.issues == ()


def test_spans_carry_the_channel_each_token_was_addressed_to() -> None:
    parsed = _parse(PARALLEL)
    body = [(s.kind, s.channel) for s in parsed.spans if s.kind != "markup"]
    assert body == [("reasoning", "self"), ("call", "search"), ("call", "search")]
    assert parsed.spans[0].start == 0
    assert parsed.spans[-1].end == len(parsed.tokens)


def test_call_ids_are_unique_within_and_across_turns() -> None:
    first = _parse(PARALLEL).turn.tool_calls
    other = _parse(_to("read", _invoke("read", docid="7"), "<|eot|>")).turn.tool_calls
    ids = [c.call_id for c in (*first, *other)]
    assert all(ids)
    assert len(set(ids)) == 3
    assert _parse(PARALLEL).turn.tool_calls == first


def test_the_user_channel_is_the_visible_text() -> None:
    parsed = _parse(
        " to=self<|message|>17*23=391<|eom|>" + _to("user", "391", "<|eot|>")
    )
    assert (parsed.turn.reasoning, parsed.turn.text) == ("17*23=391", "391")


def test_a_bare_header_is_the_user_channel() -> None:
    assert _parse("<|message|>Hello!<|eot|>").turn.text == "Hello!"


def test_parameter_values_are_verbatim_strings() -> None:
    parsed = _parse(_to("f", _invoke("f", s="  two\nlines\n", xs="[1, 2]"), "<|eot|>"))
    assert _calls(parsed) == [("f", {"s": "  two\nlines\n", "xs": "[1, 2]"})]


def test_calls_in_reasoning_or_in_the_answer_never_fire() -> None:
    thought = _parse(
        f" to=self<|message|>I could {_invoke('search', query='x')}<|eom|>"
        + _to("user", "Done.", "<|eot|>")
    )
    assert thought.turn.tool_calls == ()
    assert thought.turn.text == "Done."
    echoed = _parse(_to("user", f"I would run {_invoke('search', query='x')}", ""))
    assert echoed.turn.tool_calls == ()
    assert echoed.turn.text == "I would run"
    assert Issue.CALL_IN_TEXT in echoed.issues


def test_an_undecodable_tool_message_is_a_call_not_an_answer() -> None:
    parsed = _parse(_to("search", "garbage", "<|eot|>"))
    call = parsed.turn.tool_calls[0]
    # the header still names the tool, so the error reported back can too
    assert (call.name, call.arguments, call.raw) == ("search", {}, "garbage")
    assert Issue.UNDECODABLE_CALL in parsed.issues


def test_parameters_are_typed_by_the_schema_but_recorded_as_written() -> None:
    dialect = _dialect()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer"},
                    },
                },
            },
        }
    ]
    text = _to("search", _invoke("search", query="391", k="5"), "<|eot|>")
    parsed = dialect.parse_tokens(dialect.codec.encode(text), tools=tools)
    # vLLM would json.loads the string answer "391" into an int; the schema says not
    assert parsed.turn.tool_calls[0].arguments == {"query": "391", "k": 5}
    # the history keeps the text, so the template re-renders the generated tokens
    written = dialect.reply_message(parsed)["tool_calls"][0]["function"]
    assert written["arguments"] == {"query": "391", "k": "5"}


def test_unterminated_reasoning_does_not_swallow_the_next_call() -> None:
    parsed = _parse(
        " to=self<|message|>thinking"
        + _to("search", _invoke("search", query="q"), "<|eot|>")
    )
    assert parsed.turn.reasoning == "thinking"
    assert [c.name for c in parsed.turn.tool_calls] == ["search"]
    assert Issue.UNCLOSED_REASONING in parsed.issues


def test_truncated_reasoning_stays_reasoning() -> None:
    parsed = _parse(" to=self<|message|>still thinking", stop_reason="length")
    assert (parsed.turn.reasoning, parsed.turn.text) == ("still thinking", "")
    assert {Issue.UNCLOSED_REASONING, Issue.TRUNCATED, Issue.EMPTY} == set(
        parsed.issues
    )


def test_a_self_namespaced_name_dispatches_bare_and_renders_as_written() -> None:
    # The template lists a bare `search` tool as recipient "search.*", and the model
    # then writes `search.search` (seen live on Muse-Glimmer-30B).
    dialect = _dialect()
    parsed = _parse(_to("search.search", _invoke("search.search", q="q"), "<|eot|>"))
    assert parsed.turn.tool_calls[0].name == "search"
    message = dialect.reply_message(parsed)
    assert message["tool_calls"][0]["function"]["name"] == "search.search"


def test_only_the_exactly_doubled_name_collapses() -> None:
    parsed = _parse(_to("weather.get", _invoke("weather.get", city="x"), "<|eot|>"))
    assert parsed.turn.tool_calls[0].name == "weather.get"


def test_text_without_framing_is_read_leniently_and_flagged() -> None:
    parsed = _parse(f"plain answer {_invoke('search', query='q')}<|eot|>")
    assert parsed.turn.text == "plain answer"
    assert [c.name for c in parsed.turn.tool_calls] == ["search"]
    assert Issue.UNFRAMED in parsed.issues


def test_reply_message_writes_verbatim_fields_the_template_renders() -> None:
    dialect = _dialect()
    message = dialect.reply_message(_parse(PARALLEL))
    assert message["content"] == ""
    # verbatim, so it re-renders to the generated tokens
    assert message["reasoning_content"] == "We need to search both.\n\n"
    calls = message["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["search", "search"]
    # the template raises on a JSON-string `arguments`; it needs the mapping
    assert calls[0]["function"]["arguments"] == {"query": "Mozilla founder", "k": "5"}
    assert all(c["id"] and c["type"] == "function" for c in calls)


def test_an_undecodable_call_records_empty_arguments() -> None:
    message = _dialect().reply_message(_parse(_to("search", "garbage", "<|eot|>")))
    assert message["tool_calls"][0]["function"]["arguments"] == {}


def test_view_reads_the_structured_history_message() -> None:
    dialect = _dialect()
    view = dialect.view(dialect.reply_message(_parse(PARALLEL)))
    assert view.reasoning == "We need to search both.\n\n"
    assert [c.name for c in view.tool_calls] == ["search", "search"]


def test_multi_id_markers_read_the_same_turn() -> None:
    fake = MuseDialect(ChatCodec(FakeChatTokenizer()))
    turn = fake.parse_tokens(fake.codec.encode(PARALLEL)).turn
    assert turn.reasoning == "We need to search both."
    assert [c.name for c in turn.tool_calls] == ["search", "search"]


def test_example_call_is_read_back_as_that_call() -> None:
    dialect = _dialect()
    example = dialect.example_call("submit", {"answer": "ANSWER"})
    # `example_call` is the template's own documentation form: header line, block
    header, _, block = example.partition("\n\n")
    assert header == "to=submit"
    parsed = _parse(_to("submit", block, "<|eot|>"))
    assert _calls(parsed) == [("submit", {"answer": "ANSWER"})]
