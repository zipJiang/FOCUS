"""Model output formats, read off token ids. See :mod:`.base` and :mod:`.registry`."""

from .base import (
    AppendError,
    Dialect,
    Issue,
    ParsedTurn,
    Span,
    SpanKind,
    ToolCall,
    ToolTurn,
    TurnBuilder,
)
from .hermes import HermesDialect
from .muse import MuseDialect
from .native import NativeDialect
from .plain import PlainDialect
from .qwen_xml import QwenXMLDialect
from .registry import (
    dialect_for_model,
    dialect_names,
    make_dialect,
    register_dialect,
)
from .think import ThinkDialect

register_dialect(HermesDialect, families=("qwen2.5-",))
register_dialect(QwenXMLDialect, families=("qwen3.5-",))
register_dialect(MuseDialect, families=("muse-glimmer-",))
register_dialect(PlainDialect)
register_dialect(NativeDialect)

__all__ = [
    "AppendError",
    "Dialect",
    "HermesDialect",
    "Issue",
    "MuseDialect",
    "NativeDialect",
    "ParsedTurn",
    "PlainDialect",
    "QwenXMLDialect",
    "Span",
    "SpanKind",
    "ThinkDialect",
    "ToolCall",
    "ToolTurn",
    "TurnBuilder",
    "dialect_for_model",
    "dialect_names",
    "make_dialect",
    "register_dialect",
]
