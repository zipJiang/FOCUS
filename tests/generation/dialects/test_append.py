"""Exact appending: the next prompt is the last one, its completion, and what followed.

Tested against the pinned Qwen3.5 template, whose rendering of an assistant turn
depends on what comes after it (its reasoning is dropped once a later user query
arrives) -- the case a re-render cannot keep exact and appending must.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from focus.codec import ChatCodec, Message
from focus.context import AppendOnly
from focus.generation import GenerateResult, Policy, PolicyFormat, SamplingParams
from focus.generation.dialects import AppendError, QwenXMLDialect
from focus.harness import Agent, Env, NullWorkspace, StepResult, regions
from focus.harness.tools import tool
from tests.generation.dialects._tokenizers import MarkerTokenizer
from tests.helpers import FakeChatTokenizer, SubmitEnv

SYSTEM = {"role": "system", "content": "S"}
USER = {"role": "user", "content": "q"}
CALL = (
    "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n"
    + "</function>\n</tool_call>"
)
SUBMIT = (
    "<tool_call>\n<function=submit>\n<parameter=answer>\n42\n</parameter>\n"
    + "</function>\n</tool_call>"
)


def _dialect() -> QwenXMLDialect:
    return QwenXMLDialect(ChatCodec(MarkerTokenizer("qwen35.jinja")))


def _record(
    dialect: QwenXMLDialect, completion: str
) -> tuple[tuple[int, ...], tuple[int, ...], list[Message]]:
    """The prompt for [SYSTEM, USER], a completion, and the history recording it."""
    prompt = dialect.codec.render([SYSTEM, USER])
    tokens = tuple(dialect.codec.encode(completion))
    parsed = dialect.parse_tokens(tokens, prefix=prompt)
    return prompt, tokens, [SYSTEM, USER, dialect.reply_message(parsed)]


def test_a_tool_reply_appends_what_a_rerender_would_render() -> None:
    dialect = _dialect()
    prompt, tokens, history = _record(dialect, f"R\n</think>\n\n{CALL}<|im_end|>")
    new = [{"role": "tool", "content": "RES"}]
    tail = dialect.append_tokens(tokens, history, new)
    assert dialect.codec.decode(tail) == (
        "\n<|im_start|>user\n<tool_response>\nRES\n</tool_response><|im_end|>\n"
        + "<|im_start|>assistant\n<think>\n"
    )
    # Where the template keeps history stable, appending *is* the re-render.
    assert (*prompt, *tokens, *tail) == dialect.codec.render([*history, *new])


def test_appending_keeps_what_a_rerender_rewrites() -> None:
    # A later user query makes the template drop the earlier turn's reasoning: the
    # re-render no longer starts with what the model was conditioned on, appending
    # does, and the observation it appends is the same.
    dialect = _dialect()
    prompt, tokens, history = _record(dialect, "R\n</think>\n\nhello<|im_end|>")
    new = [{"role": "user", "content": "go on"}]
    rerender = dialect.codec.render([*history, *new])
    assert rerender[: len(prompt) + len(tokens)] != (*prompt, *tokens)
    tail = dialect.append_tokens(tokens, history, new)
    assert dialect.codec.decode(tail) == (
        "\n<|im_start|>user\ngo on<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )


def test_a_cut_off_completion_is_closed_before_appending() -> None:
    dialect = _dialect()
    _, tokens, history = _record(dialect, "R\n</think>\n\nhal")
    tail = dialect.append_tokens(tokens, history, [{"role": "tool", "content": "x"}])
    assert dialect.codec.decode(tail[:1]) == "<|im_end|>"


def test_a_template_without_the_turn_end_cannot_be_appended_to() -> None:
    dialect = QwenXMLDialect(ChatCodec(FakeChatTokenizer()))
    with pytest.raises(AppendError):
        dialect.append_tokens((1,), [USER, {"role": "assistant", "content": "a"}], [])


# -- through the agent: one rollout, one training sequence ---------------------------


class _Scripted:
    """Completions encoded by the marker tokenizer; records each prompt."""

    def __init__(self, tokenizer: MarkerTokenizer, completions: Sequence[str]) -> None:
        self._tokenizer, self._completions = tokenizer, list(completions)
        self.prompts: list[tuple[int, ...]] = []

    async def __call__(
        self, prefix: Sequence[int], params: SamplingParams | None
    ) -> GenerateResult:
        del params
        self.prompts.append(tuple(prefix))
        text = self._completions[len(self.prompts) - 1]
        return GenerateResult(text=text, tokens=tuple(self._tokenizer.encode(text)))


def _policy(completions: Sequence[str]) -> tuple[Policy, _Scripted]:
    tokenizer = MarkerTokenizer("qwen35.jinja")
    scripted = _Scripted(tokenizer, completions)
    format = PolicyFormat("qwen-test", QwenXMLDialect(ChatCodec(tokenizer)))
    return Policy(format=format, complete=scripted), scripted


@tool
def search(query: str) -> str:
    """Search."""
    return f"found {query}"


@pytest.mark.parametrize("exact", [True, False])
async def test_a_tool_rollout_is_one_training_sequence(exact: bool) -> None:
    policy, _ = _policy(
        [
            f"R1\n</think>\n\n{CALL}<|im_end|>",
            f"R2\n</think>\n\n{SUBMIT}<|im_end|>",
        ]
    )
    agent = Agent(
        policy=policy,
        env=SubmitEnv([search]),
        system_prompt="S",
        context=AppendOnly(exact_append=exact),
    )
    rs = await agent.run(await agent.start("q", workspace=NullWorkspace()))
    assert rs.done
    first, second = rs.turns
    assert second.prefix[: len(first.prefix) + len(first.tokens)] == (
        *first.prefix,
        *first.tokens,
    )
    assert len(regions(rs.turns)) == 1
    assert rs.state.answer == "42"


@dataclass(frozen=True)
class _Count:
    n: int = 0


class _Chat(Env[_Count, str]):
    """Replies with a *user* turn: the template then rewrites the earlier reasoning."""

    async def reset(self) -> _Count:
        return _Count()

    async def step(
        self, state: _Count, action: str, *, workspace: Any = None
    ) -> StepResult[_Count]:
        nxt = _Count(state.n + 1)
        return StepResult(
            nxt, messages=({"role": "user", "content": "go on"},), done=nxt.n >= 2
        )


@pytest.mark.parametrize(("exact", "packs"), [(True, 1), (False, 2)])
async def test_appending_keeps_a_rewriting_template_in_one_sequence(
    exact: bool, packs: int
) -> None:
    policy, _ = _policy(
        ["R1\n</think>\n\none<|im_end|>", "R2\n</think>\n\ntwo<|im_end|>"]
    )
    agent = Agent(
        policy=policy,
        env=_Chat(),
        system_prompt="S",
        context=AppendOnly(exact_append=exact),
    )
    rs = await agent.run(await agent.start("q", workspace=NullWorkspace()))
    assert len(regions(rs.turns)) == packs


async def test_the_final_answer_turn_rerenders_when_its_tools_differ() -> None:
    # A finish turn may offer different tools (rendered into the system prompt), so
    # it cannot extend the chain; it falls back to a full render instead of failing.
    class OnlySubmit(SubmitEnv):
        def finish_tools(self, tools):
            return tuple(t for t in tools if t["function"]["name"] == "submit")

    policy, scripted = _policy(
        [f"R1\n</think>\n\n{CALL}<|im_end|>", f"R2\n</think>\n\n{SUBMIT}<|im_end|>"]
    )
    agent = Agent(
        policy=policy,
        env=OnlySubmit([search]),
        system_prompt="S",
        context=AppendOnly(exact_append=True),
        max_steps=1,
    )
    rs = await agent.run(await agent.start("q", workspace=NullWorkspace()))
    assert rs.state.answer == "42"
    assert rs.truncated
    assert "search" not in policy.format.codec.decode(scripted.prompts[-1])[:400]
