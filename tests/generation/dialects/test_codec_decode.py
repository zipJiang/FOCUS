"""The codec's Rust-backend decode is a pure speedup: identical text, every time."""

from __future__ import annotations

import random
from typing import Any

import pytest

from focus.codec import ChatCodec
from tests.helpers import FakeChatTokenizer

MODELS = [
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-models/Muse-Glimmer-30B",
]


def _cached(model: str) -> Any:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
    except Exception:
        pytest.skip(f"{model} tokenizer is not cached here")


@pytest.mark.parametrize("model", MODELS)
def test_fast_decode_matches_the_tokenizer_on_random_sequences(model: str) -> None:
    tokenizer = _cached(model)
    codec = ChatCodec(tokenizer)
    assert codec._fast_decode is not None  # the fast path is actually taken
    rng = random.Random(0)
    vocab = len(tokenizer)
    specials = sorted(tokenizer.added_tokens_decoder)
    for _ in range(200):
        ids = [rng.randrange(vocab) for _ in range(rng.randrange(1, 64))]
        for _ in range(rng.randrange(1, 4)):  # markers and specials mid-sequence
            ids.insert(rng.randrange(len(ids) + 1), rng.choice(specials))
        for skip in (False, True):
            assert codec.decode(ids, skip_special_tokens=skip) == tokenizer.decode(
                ids, skip_special_tokens=skip
            )


def test_a_tokenizer_without_a_rust_backend_keeps_its_own_decode() -> None:
    codec = ChatCodec(FakeChatTokenizer())
    assert codec._fast_decode is None
    assert codec.decode([104, 105]) == "hi"


@pytest.mark.parametrize(
    ("model", "dialect"),
    [("Qwen/Qwen3.5-27B", "qwen_xml"), ("Qwen/Qwen2.5-7B-Instruct", "hermes")],
)
def test_history_content_reused_from_the_parse_equals_a_full_decode(
    model: str, dialect: str
) -> None:
    # The think dialects build the history message from the pieces the parse
    # decoded; it must be exactly the completion decoded without special tokens,
    # on well-formed turns and on arbitrary token soup alike.
    from focus.generation.dialects import make_dialect

    tokenizer = _cached(model)
    reader = make_dialect(dialect, ChatCodec(tokenizer))
    assert reader.codec.piecewise_decode
    call = (
        "<tool_call>\n<function=f>\n<parameter=a>\nx é 中\n</parameter>\n</function>"
        + "\n</tool_call>"
    )
    texts = [
        f"thinking ü\n</think>\n\nanswer{call}<|im_end|>",
        f"<think>\nr\n</think>\n\n{call}\n{call}<|im_end|>",
        "cut off mid thought",
        f"r</think>{call[:30]}",
        "r</think>text with <|im_start|> inside<|im_end|>",
    ]
    rng = random.Random(1)
    vocab = tokenizer.get_vocab()
    markers = [
        vocab[m]
        for m in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
        if m in vocab  # Qwen2.5 has no <think> token
    ]
    soups = []
    for _ in range(100):
        ids = [rng.randrange(len(tokenizer)) for _ in range(rng.randrange(1, 80))]
        for _ in range(rng.randrange(0, 6)):
            ids.insert(rng.randrange(len(ids) + 1), rng.choice(markers))
        soups.append(ids)
    reused = 0
    for tokens in [
        tokenizer.encode(t, add_special_tokens=False) for t in texts
    ] + soups:
        parsed = reader.parse_tokens(tokens)
        reused += parsed.message is not None
        assert reader.reply_message(parsed)["content"] == tokenizer.decode(
            tokens, skip_special_tokens=True
        )
    assert reused >= len(texts) - 1  # the reuse path is the one actually taken
