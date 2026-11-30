"""chunk_text bounds every chunk by max_chars and never repeats a whole chunk as overlap."""
from __future__ import annotations

import random
import re

import pytest

from aiscience.knowledge.chunking import _sentences, chunk_text


def _check(text: str, max_chars: int, overlap: int = 1) -> list[str]:
    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)
    assert chunks, "non-empty text must give at least one chunk"
    assert all(0 < len(c) <= max_chars for c in chunks), [len(c) for c in chunks]
    for a, b in zip(chunks, chunks[1:]):
        assert a not in b, "a chunk is contained whole in its successor"
    words = set(" ".join(chunks).split())
    assert set(text.split()) <= words, "a word of the input is missing from every chunk"
    return chunks


def test_three_long_sentences_stay_within_max_chars():
    text = " ".join(ch * 999 + "." for ch in "xyz")              # three 1000-char sentences
    assert [len(c) for c in _check(text, 1200)] == [1000, 1000, 1000]   # was [1000, 2001, 2001]


def test_text_without_terminators_is_cut_at_whitespace():
    text = " ".join(f"w{i:03d}" for i in range(1000))            # was one 4,999-char chunk
    chunks = _check(text, 1200)
    assert len(chunks) == 5
    assert " ".join(chunks) == text                               # cut between words, never inside one


def test_many_short_sentences_are_packed_with_joining_spaces_counted():
    text = " ".join(f"{i:03d}." for i in range(400))              # was one 1,999-char chunk
    chunks = _check(text, 1200)
    assert len(chunks) == 2
    assert len(chunks[0]) == 1199                                 # 240 sentences + 239 spaces


def test_a_word_longer_than_max_chars_is_hard_cut():
    text = "a" * 25 + " tail."
    chunks = chunk_text(text, max_chars=10)
    assert all(len(c) <= 10 for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_overlap_is_carried_only_when_it_fits():
    text = "Alpha one. Beta two. Gamma three. Delta four."
    chunks = _check(text, 22)
    assert chunks[1].startswith("Beta two.")                     # the overlap sentence is carried
    assert _check(text, 22, overlap=0)[1].startswith("Gamma")    # overlap=0 carries nothing


def test_random_sentence_lengths():
    rng = random.Random(7)
    n = 0
    for _ in range(300):
        max_chars = rng.randint(20, 400)
        sents = []
        for _ in range(rng.randint(1, 30)):
            words = []
            for _ in range(rng.randint(1, 60)):
                n += 1                                            # unique words: no chance containment
                words.append("w" * rng.randint(1, 12) + str(n))
            sents.append(" ".join(words) + rng.choice([".", "!", "?", ""]))
        _check(" ".join(sents), max_chars, overlap=rng.randint(0, 2))


def test_empty_and_invalid_arguments():
    assert chunk_text("") == [] and chunk_text("   ") == [] and chunk_text(None) == []
    with pytest.raises(ValueError):
        chunk_text("text.", max_chars=0)


def test_newline_separated_tokens_are_cut_at_newlines_not_mid_token():
    tokens = [str(10000 + i) for i in range(50)]
    chunks = chunk_text("\n".join(tokens), max_chars=40)
    assert all(len(c) <= 40 for c in chunks), [len(c) for c in chunks]
    got = [t for c in chunks for t in c.split()]
    assert all(len(t) == 5 for t in got), got          # no 5-digit token was split
    assert set(got) == set(tokens)                     # and every token survives whole


_LOOKBEHIND = re.compile(r"(?<=[.!?])\s+")      # the splitter _sentences replaced


@pytest.mark.parametrize("text", [
    "", "no terminator here", "ends with a dot.   ", "what?!  next", "end.", ".", "?!  ", "a.. b",
    "  lead. x", "x.\n\ty!\r\nz?", "\u00a0a.\u2003b", "one. two! three? four", "a ! b",
])
def test_sentences_equal_the_lookbehind_split(text):
    assert _sentences(text) == _LOOKBEHIND.split(text)


def test_sentences_equal_the_lookbehind_split_on_random_text():
    rnd = random.Random(7)
    for _ in range(3000):
        text = "".join(rnd.choice("ab .!?\n\t") for _ in range(rnd.randint(0, 30)))
        assert _sentences(text) == _LOOKBEHIND.split(text), repr(text)
