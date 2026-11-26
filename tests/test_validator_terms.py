"""validator.py new-term check: stem matching must not back one tool with another.

Run: python -m pytest tests/test_validator_terms.py -q
"""
from pipeline.validator import validate


def _resume(summary):
    return {"summary": summary,
            "experience": [{"title": "AI Engineer", "bullets": ["Developed TensorFlow models and agents."]}],
            "projects": [], "skills": {"ML": "TensorFlow, PyTorch"}}


def _new_terms(summary):
    return [w for w in validate(_resume("Developed TensorFlow models."), _resume(summary))
            if w.startswith("New term in summary")]


def test_tool_not_backed_by_a_tool_sharing_its_stem():
    """2026-11-26: "TensorRT" passed on "TensorFlow" via the 5-char prefix."""
    assert any("TensorRT" in w for w in _new_terms("Develops TensorRT models."))


def test_ordinary_word_still_stem_matched():
    """The stem rule exists for this: "Develops" is backed by "Developed"."""
    assert _new_terms("Develops TensorFlow agents.") == []
