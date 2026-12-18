"""Model policies: preparation, generation, dialects, and action reading.

Token-native policies retain exact input and output IDs. Corporate API policies send
structured messages and report estimated IDs as inexact, suitable for evaluation.
"""

from focus.generation.actions import (
    ActionKind,
    ActionReader,
    TextReader,
    TokenChunk,
    TokenChunkReader,
    ToolTurnReader,
)
from focus.generation.dialects import (
    Dialect,
    Issue,
    ParsedTurn,
    Span,
    ToolCall,
    ToolTurn,
    register_dialect,
)
from focus.generation.openai_chat import OpenAIChatPolicy
from focus.generation.openai_responses import OpenAIResponsesPolicy
from focus.generation.policy import (
    Policy,
    PolicyFormat,
    PreparedPrompt,
)
from focus.generation.sglang import SGLangPolicy
from focus.generation.slime import SlimePolicy
from focus.generation.tinker import TinkerPolicy
from focus.generation.types import (
    GenerateResult,
    NativeToolCall,
    SamplingParams,
    TokenId,
)
from focus.generation.vllm import VLLMPolicy

__all__ = [
    "OpenAIChatPolicy",
    "OpenAIResponsesPolicy",
    "SGLangPolicy",
    "SlimePolicy",
    "TinkerPolicy",
    "Policy",
    "PolicyFormat",
    "PreparedPrompt",
    "VLLMPolicy",
    "GenerateResult",
    "NativeToolCall",
    "SamplingParams",
    "ActionKind",
    "ActionReader",
    "Dialect",
    "Issue",
    "ParsedTurn",
    "Span",
    "TextReader",
    "TokenChunk",
    "TokenChunkReader",
    "ToolCall",
    "ToolTurn",
    "ToolTurnReader",
    "register_dialect",
    "TokenId",
]
