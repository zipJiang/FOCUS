"""Model backends, formats, and dialects.

A policy backend serves the actor; :class:`PolicyFormat` binds its tokenizer and chat
template to the model's :class:`~focus.generation.dialects.Dialect`. Backends resolve
the format from the model name unless one is given. :class:`VLLMCritic` serves a value
model.
"""

from focus.codec import ChatCodec, Message, TextCodec
from focus.critic import VLLMCritic
from focus.generation import (
    GenerateResult,
    OpenAIChatPolicy,
    OpenAIResponsesPolicy,
    Policy,
    PolicyFormat,
    PreparedPrompt,
    SamplingParams,
    SGLangPolicy,
    SlimePolicy,
    TinkerPolicy,
    TokenChunk,
    TokenId,
    VLLMPolicy,
)
from focus.generation.dialects import (
    Dialect,
    HermesDialect,
    MuseDialect,
    NativeDialect,
    PlainDialect,
    QwenXMLDialect,
    ToolTurn,
    register_dialect,
)
from focus.tiktoken_chat import TiktokenChatTokenizer

__all__ = [
    # Policies
    "Policy",
    "VLLMPolicy",
    "SGLangPolicy",
    "TinkerPolicy",
    "SlimePolicy",
    "OpenAIChatPolicy",
    "OpenAIResponsesPolicy",
    "VLLMCritic",
    # Formats and dialects
    "PolicyFormat",
    "ChatCodec",
    "TextCodec",
    "TiktokenChatTokenizer",
    "Dialect",
    "HermesDialect",
    "QwenXMLDialect",
    "MuseDialect",
    "PlainDialect",
    "NativeDialect",
    "register_dialect",
    # Generation records
    "SamplingParams",
    "GenerateResult",
    "PreparedPrompt",
    "Message",
    "TokenChunk",
    "TokenId",
    "ToolTurn",
]
