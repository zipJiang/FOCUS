"""Name -> dialect, and model family -> name: the one place a new format plugs in.

Supporting a new model family is::

    class MyDialect(Dialect):
        name = "my_format"
        markers = {...}
        turn_end = "..."
        def parse_tokens(self, tokens, *, prefix=(), stop_reason="stop", tools=()):
            ...  # walk the format, report to a TurnBuilder

    register_dialect(MyDialect, families=("my-model-",))

after which ``PolicyFormat.resolve("org/My-Model-7B")`` picks it, and every consumer
(env actions, history, compaction, transcripts, exact appending) speaks it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from focus.codec import ChatCodec
from focus.generation.dialects.base import Dialect

#: Builds a dialect for one tokenizer.
type DialectFactory = Callable[[ChatCodec], Dialect]

_DIALECTS: dict[str, DialectFactory] = {}
#: ``(lowercased model-name prefix, dialect name)``, most recently registered first.
_FAMILIES: list[tuple[str, str]] = []


def register_dialect(
    dialect: type[Dialect] | DialectFactory,
    *,
    name: str | None = None,
    families: Iterable[str] = (),
) -> None:
    """Make ``dialect`` resolvable by ``name`` and by model-name prefix.

    ``dialect`` is a :class:`Dialect` subclass (its ``name`` is used) or any factory
    taking a codec (then ``name`` is required). ``families`` are matched against the
    last path segment of a model id, case-insensitively, so ``"qwen3.5-"`` selects
    ``Qwen/Qwen3.5-27B``. A later registration wins over an earlier one.
    """
    key = name or getattr(dialect, "name", "")
    if not key:
        raise ValueError("a dialect needs a name to be registered")
    _DIALECTS[key] = dialect
    for family in families:
        _FAMILIES.insert(0, (family.lower(), key))


def dialect_names() -> tuple[str, ...]:
    """Every registered dialect name."""
    return tuple(_DIALECTS)


def dialect_for_model(model: str) -> str | None:
    """The registered dialect for a model id, by family prefix, or ``None``."""
    family = model.lower().rsplit("/", 1)[-1]
    return next((name for prefix, name in _FAMILIES if family.startswith(prefix)), None)


def make_dialect(name: str, codec: ChatCodec) -> Dialect:
    """Build the dialect registered as ``name`` over ``codec``."""
    if name not in _DIALECTS:
        known = ", ".join(sorted(_DIALECTS))
        raise ValueError(f"Unknown dialect {name!r}; registered: {known}")
    return _DIALECTS[name](codec)


__all__ = [
    "DialectFactory",
    "dialect_for_model",
    "dialect_names",
    "make_dialect",
    "register_dialect",
]
