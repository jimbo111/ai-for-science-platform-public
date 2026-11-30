"""Sentence-packing chunker.

There is no section awareness: `chunk_text` splits text on sentence terminators (. ! ? followed by
whitespace) and packs whole sentences greedily into chunks of at most `max_chars` characters,
counting the joining spaces. A sentence longer than `max_chars` (or text with no terminators at
all, such as a PDF table) is first cut at the last whitespace character (space, newline, tab, ...)
at or before `max_chars`, or hard-cut when there is none, so no chunk ever exceeds `max_chars`.
Callers attach the section and ordinal (see ingest.build_chunks and fulltext.build_fulltext_chunks)
so provenance survives.

Overlap: after a chunk is flushed, its last `overlap` sentences start the next chunk, but only when
the flushed chunk had more than `overlap` sentences (so a chunk is never repeated whole inside its
successor) and the carried sentences plus the next sentence still fit in `max_chars`.
"""
from __future__ import annotations

import re

# Splitting on the terminator + whitespace with the terminator CAPTURED gives
# [sentence, '.', sentence, '!', ..., last]; _sentences glues each terminator back onto its sentence.
# The result is the same list as splitting on the lookbehind (?<=[.!?])\s+, but the regex engine no
# longer tries a lookbehind at every character (build_chunks on the full corpus: about 2.4 s -> 1.5 s).
_SENT = re.compile(r"([.!?])\s+")


def _sentences(text: str) -> list[str]:
    """`text` split after each '.', '!' or '?' that is followed by whitespace; the terminator stays
    on its sentence and the whitespace is dropped (the pieces are not stripped)."""
    parts = _SENT.split(text)
    return [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)] + [parts[-1]]


def _last_space(s: str, end: int) -> int:
    """Index of the last whitespace character (space, newline, tab, ...) in s[:end + 1], or -1."""
    for i in range(min(end, len(s) - 1), -1, -1):
        if s[i].isspace():
            return i
    return -1


def _pieces(text: str, max_chars: int) -> list[str]:
    """Sentences of `text`, each cut to at most `max_chars` characters."""
    out: list[str] = []
    for s in (x.strip() for x in _sentences(text)):
        while len(s) > max_chars:
            cut = _last_space(s, max_chars)        # last whitespace at or before max_chars
            if cut <= 0:
                cut = max_chars                    # no whitespace: hard cut
            out.append(s[:cut].rstrip())
            s = s[cut:].lstrip()
        if s:
            out.append(s)
    return out


def chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 1) -> list[str]:
    """Split `text` into chunks of at most `max_chars` characters (see the module docstring)."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    text = (text or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    size = 0                                       # len(" ".join(cur))
    for s in _pieces(text, max_chars):
        add = len(s) + (1 if cur else 0)
        if cur and size + add > max_chars:
            chunks.append(" ".join(cur))
            carry = cur[-overlap:] if overlap and len(cur) > overlap else []
            if carry and sum(len(x) for x in carry) + len(carry) + len(s) > max_chars:
                carry = []                         # carry + next sentence would not fit
            cur = carry
            size = sum(len(x) for x in cur) + max(0, len(cur) - 1)
            add = len(s) + (1 if cur else 0)
        cur.append(s)
        size += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks
