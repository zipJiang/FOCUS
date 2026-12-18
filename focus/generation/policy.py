"""A model's format, sampling, and action semantics as one operational API."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from focus.codec import ChatCodec, HFTokenizer, Message
from focus.generation._common import prepare_generation, run_async
from focus.generation.dialects import Dialect, ParsedTurn
from focus.generation.dialects.registry import dialect_for_model, make_dialect
from focus.generation.types import GenerateResult, SamplingParams, TokenId


@dataclass(frozen=True)
class PolicyFormat:
    """Explicit, immutable binding of one model artifact's tokenizer and dialect.

    The codec renders messages as model tokens; the dialect reads what the model
    generates back (see :mod:`focus.generation.dialects`). The dialect is built over
    the codec, so the two cannot disagree about what a token id means. Known model
    families resolve through :meth:`resolve`.
    """

    name: str
    dialect: Dialect

    @property
    def codec(self) -> ChatCodec:
        return self.dialect.codec

    def prepare(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] = (),
    ) -> PreparedPrompt:
        """Render the current conversation into a prompt snapshot."""
        history = deepcopy(tuple(messages))
        schemas = deepcopy(tuple(tools))
        return PreparedPrompt(
            self.codec.render(history, tools=schemas), self, history, schemas
        )

    def parse(
        self,
        result: GenerateResult,
        *,
        prefix: Sequence[int] = (),
        tools: Sequence[dict[str, Any]] = (),
    ) -> ParsedTurn:
        """Read one generation; ``prefix`` is the prompt it continued and ``tools``
        the schemas it was offered (see :meth:`Dialect.parse`)."""
        return self.dialect.parse(result, prefix=prefix, tools=tools)

    def reply(
        self, parsed: ParsedTurn, result: GenerateResult | None = None
    ) -> Message:
        """The history message a parsed reply is recorded as."""
        return self.dialect.reply_message(parsed, result)

    @classmethod
    def resolve(
        cls,
        model: str,
        *,
        tokenizer: HFTokenizer | None = None,
        profile: str | None = None,
    ) -> PolicyFormat:
        """The tokenizer and dialect for a model.

        ``profile`` names a registered dialect (``"qwen_xml"``, ``"hermes"``,
        ``"muse"``, ``"plain"``, ``"native"``, or one registered with
        :func:`~focus.generation.dialects.register_dialect`). Without one, the model
        name selects it by family.
        """
        name = profile or dialect_for_model(model)
        if name is None:
            raise ValueError(f"Unknown model format for {model!r}; supply a profile")
        if tokenizer is None:
            if name == "native":
                from focus.tiktoken_chat import TiktokenChatTokenizer

                tokenizer = TiktokenChatTokenizer()
            else:
                from transformers import AutoTokenizer

                tokenizer = cast(HFTokenizer, AutoTokenizer.from_pretrained(model))
        return cls(f"{model}:{name}", make_dialect(name, ChatCodec(tokenizer)))


@dataclass(frozen=True)
class PreparedPrompt:
    """A branch-local prompt snapshot. Tokens are estimates for native policies."""

    tokens: tuple[TokenId, ...]
    format: PolicyFormat
    _messages: tuple[Message, ...]
    _tools: tuple[dict[str, Any], ...]
    exact_continuation: bool = False

    @property
    def messages(self) -> list[Message]:
        return deepcopy(list(self._messages))

    @property
    def tools(self) -> list[dict[str, Any]]:
        return deepcopy(list(self._tools))


Completion = Callable[
    [Sequence[TokenId], SamplingParams | None], Awaitable[GenerateResult]
]


class Policy:
    """Own the model identity and every operation a rollout asks of that model.

    Backends implement ``agenerate_tokens`` or, for corporate APIs, ``agenerate``.
    A custom token policy may instead supply a completion callable. No codec or parser
    is independently selected by the agent. Remote vLLM is still token-native.
    """

    provides_exact_tokens = True
    provides_native_tool_calls = False

    def __init__(
        self,
        *,
        format: PolicyFormat,
        model: str = "custom",
        served_model: str | None = None,
        default_params: SamplingParams | None = None,
        complete: Completion | None = None,
        exact: bool = True,
        native: bool = False,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        if format.dialect.requires_native_channel and not native:
            raise ValueError("This format requires a structured tool-call channel")
        self._format = format
        self._model = model
        self._served_model = served_model or model
        self._complete = complete
        self.default_params = deepcopy(default_params or SamplingParams())
        self.provides_exact_tokens = exact
        self.provides_native_tool_calls = native

    @property
    def format(self) -> PolicyFormat:
        return self._format

    @property
    def model(self) -> str:
        return self._model

    @property
    def served_model(self) -> str:
        return self._served_model

    @property
    def trainable(self) -> bool:
        return self.provides_exact_tokens and self.format.dialect.trainable

    def prepare(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] = (),
    ) -> PreparedPrompt:
        return self.format.prepare(messages, tools)

    def _check_prompt(self, prompt: PreparedPrompt) -> None:
        if prompt.format is not self.format:
            raise ValueError("Prepared prompt belongs to a different policy format")

    def validate_context(self, messages: Sequence[Message]) -> None:
        """Reject unusable edited history before commit, without making a request.

        Native policies enforce their tool-call/response contract. Context managers
        validate their own prefix-preservation requirements.
        """
        return None

    async def agenerate(
        self,
        prompt: PreparedPrompt,
        sampling_params: SamplingParams | None = None,
    ) -> GenerateResult:
        self._check_prompt(prompt)
        return await self.agenerate_tokens(prompt.tokens, sampling_params)

    def generate(
        self,
        prompt: PreparedPrompt,
        sampling_params: SamplingParams | None = None,
    ) -> GenerateResult:
        return run_async(self.agenerate(prompt, sampling_params))

    async def agenerate_tokens(
        self,
        tokens: Sequence[TokenId],
        sampling_params: SamplingParams | None = None,
    ) -> GenerateResult:
        """Explicit token-input path for exact rollouts, replay and scoring."""
        if self._complete is None:
            raise NotImplementedError("This policy does not support token input")
        prefix, params = prepare_generation(
            self.default_params, tokens, sampling_params
        )
        result = await self._complete(prefix, params)
        result.exact_generation &= self.provides_exact_tokens
        return result

    def generate_tokens(
        self,
        tokens: Sequence[TokenId],
        sampling_params: SamplingParams | None = None,
    ) -> GenerateResult:
        return run_async(self.agenerate_tokens(tokens, sampling_params))

    def decode(
        self, tokens: Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        return self.format.codec.decode(tokens, skip_special_tokens=skip_special_tokens)

    def parse(
        self,
        result: GenerateResult,
        *,
        prefix: Sequence[int] = (),
        tools: Sequence[dict[str, Any]] = (),
    ) -> ParsedTurn:
        return self.format.parse(result, prefix=prefix, tools=tools)

    def is_exact(self, result: GenerateResult) -> bool:
        """Per-call provenance. Replay policies can mix inexact targets and live folds.

        ``trainable`` is the conservative capability used before a search starts;
        this method records what actually happened on a particular call.
        """
        return result.exact_generation and self.format.dialect.trainable

    def startup_check(self) -> None:
        """Optional readiness check."""

    def close(self) -> None:
        """Release policy-owned resources."""

    async def aclose(self) -> None:
        """Async lifecycle hook for policies that own an async client."""
        self.close()


__all__ = ["Policy", "PolicyFormat", "PreparedPrompt"]
