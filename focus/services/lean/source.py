"""Lexical helpers for Lean 4 source text, shared by the verifier and parsers."""

from __future__ import annotations


def mask_comments(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Blank out comments, keeping offsets and newlines; also return docstring spans.

    Handles nested ``/- -/`` blocks, ``--`` line comments, and string literals (so a
    ``--`` inside ``"..."`` is not a comment). Docstrings (``/-- ... -/``) are blanked
    like any comment; their ``(start, end)`` spans in ``text`` are returned so a
    caller can attach them to the declaration that follows.
    """
    out = list(text)
    docs: list[tuple[int, int]] = []
    i, n = 0, len(text)

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        if text.startswith("--", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif text.startswith("/-", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/-", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("-/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if text.startswith("/--", i):
                docs.append((i, j))
            blank(i, j)
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
        else:
            i += 1
    return "".join(out), docs


def strip_comments(code: str) -> str:
    """``code`` with every comment blanked (offsets preserved)."""
    return mask_comments(code)[0]


def sorried(statement: str) -> str:
    """A declaration head (``theorem name ... : type``) with a ``sorry`` proof."""
    return f"{statement} := by\n  sorry"


__all__ = ["mask_comments", "sorried", "strip_comments"]
