"""humanize_auto_fix: dash collapsing and the profile's sentence auto-strip.

Both bugs found 2026-11-26; each bug test below failed before the fix. The strip phrase
comes from candidate.example/gates.json (auto_strip_sentences: "work permit holder").
Run: python -m pytest tests/test_humanizer_autofix.py -q
"""
import re

from pipeline.humanizer import humanize_auto_fix


def _fix(text):
    return re.sub(r"\s+", " ", humanize_auto_fix(text)).strip()


# ── dashes ────────────────────────────────────────────────────────────────────

def test_numeric_range_keeps_its_dash():
    """En dash between numbers is a range: LaTeX '--', not a comma list."""
    assert _fix("Cut latency 3–5x over 2024–2026.") == "Cut latency 3--5x over 2024--2026."


def test_spaced_numeric_range_keeps_its_dash():
    assert _fix("Ran from 2024 – 2026.") == "Ran from 2024--2026."


def test_prose_dashes_still_become_commas():
    """The em dash strip exists for this and must not regress."""
    assert _fix("It was fast — and cheap.") == "It was fast, and cheap."
    assert _fix("Built it – then shipped it.") == "Built it, then shipped it."


# ── sentence auto-strip ───────────────────────────────────────────────────────────

def test_stripped_sentence_with_decimal_is_removed_whole():
    """Was: "With 2.5 I like it." The decimal point counted as a sentence end."""
    assert _fix("With 2.5 years of RAG work, I am a work permit holder. I like it.") == "I like it."


def test_stripped_sentence_with_decimal_after_it_is_removed_whole():
    out = _fix("I bring 3 years. As a work permit holder I start at a 45.9k salary. Thanks.")
    assert out == "I bring 3 years. Thanks."


def test_stripped_sentence_with_abbreviation_is_removed_whole():
    assert _fix("As an M.Sc. student I am a work permit holder. Next.") == "Next."


def test_decimal_in_other_sentences_is_untouched():
    assert _fix("Reached 0.94 hit@5 on 1.2k queries.") == "Reached 0.94 hit@5 on 1.2k queries."
