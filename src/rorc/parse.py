"""Answer extraction and checking for GSM8K-style math answers.

``extract_number_dhoka`` reproduces the rule in Dhoka et al.'s scorer (rah/evaluation/scorers.py):
take the number after '####', else after 'answer is', else the last number in the text.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_HASH = re.compile(r"####\s*(-?[\d,]*\.?\d+)")
_ANSWER_IS = re.compile(r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", flags=re.I)


def _to_float(s: str) -> float | None:
    try:
        x = float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None
    return x if math.isfinite(x) else None  # a 400-digit number from a broken model is no answer


def extract_number_dhoka(text: str) -> tuple[float | None, str]:
    """Return (number, how it was found): how is 'hash', 'answer_is', 'last_number' or 'none'."""
    m = _HASH.search(text)
    if m:
        return _to_float(m.group(1)), "hash"
    m = _ANSWER_IS.search(text)
    if m:
        return _to_float(m.group(1)), "answer_is"
    nums = _NUM.findall(text)
    if nums:
        return _to_float(nums[-1]), "last_number"
    return None, "none"


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) in the text, with nested braces handled."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None  # unclosed, e.g. cut off by the length cap


_TEXT_CMD = re.compile(r"\\(?:text|mathrm|textbf|mbox)\{[^{}]*\}")


_BOXED_NUMBER = re.compile(r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)(?:\s*[A-Za-z][A-Za-z ]*)?")
_BOXED_FRACTION = re.compile(r"(-?)\\[dt]?frac\{(\d+)\}\{(\d+)\}|(-?\d+)\s*/\s*(\d+)")


def _number_from_snippet(snippet: str) -> float | None:
    """The number in a boxed final answer, or None if the box holds anything but one number.

    Accepted: '18', '1,600', '2.5', '-3', '\\$18', '50\\%', '18 \\text{ dollars}', '18 dollars',
    '\\frac{3}{2}', '3/2'. Rejected: arithmetic ('3 + 4'), equations ('x = 5'), several numbers.
    A box holding arithmetic is not evaluated and no number is pulled out of it: the answer is missing.
    """
    s = _TEXT_CMD.sub(" ", snippet)
    for tok in ("\\$", "\\%", "\\!", "\\,", "\\;", "\\ ", "$", "%"):
        s = s.replace(tok, " ")
    s = re.sub(r"\s+", " ", s).strip().rstrip(".").strip()
    m = _BOXED_NUMBER.fullmatch(s)
    if m:
        return _to_float(m.group(1))
    m = _BOXED_FRACTION.fullmatch(s)
    if m:
        sign, a, b = (m.group(1), m.group(2), m.group(3)) if m.group(2) else ("", m.group(4), m.group(5))
        if int(b) != 0:
            return float(Fraction(int(a), int(b)) * (-1 if sign else 1))
    return None


def extract_answer(text: str) -> tuple[float | None, str]:
    """Final numeric answer. Returns (number, how).

    If there is a \\boxed{}, the last one decides: one number in it is the answer, anything else is no
    answer ('boxed_invalid'). Without a box, Dhoka et al.'s rule ('####', 'answer is', last number).
    """
    boxed = last_boxed(text)
    if boxed is not None:
        value = _number_from_snippet(boxed)
        return (value, "boxed") if value is not None else (None, "boxed_invalid")
    return extract_number_dhoka(text)


_LATEX_MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$(.+?)\$", flags=re.S)


def extract_expression(text: str) -> tuple[str | None, str]:
    """The arithmetic expression a model wrote.

    In order: the last \\boxed{}; the text after '####'; the last LaTeX math span (\\( \\), \\[ \\], $ $),
    which is how Qwen usually writes a bare expression; the whole reply if it is a single short line.
    """
    boxed = last_boxed(text)
    if boxed:
        return _TEXT_CMD.sub("", boxed).strip(), "boxed"
    m = re.search(r"####\s*(.+)", text)
    if m:
        return m.group(1).strip().splitlines()[0].strip(), "hash"
    spans = [next(g for g in m.groups() if g is not None) for m in _LATEX_MATH.finditer(text)]
    spans = [sp.strip() for sp in spans if sp and sp.strip()]
    if spans:
        return _TEXT_CMD.sub("", spans[-1]).strip(), "latex"
    stripped = text.strip().rstrip(".")
    if stripped and "\n" not in stripped and len(stripped) <= 200 and _looks_like_expression(stripped):
        return stripped, "whole"
    return None, "none"


def _looks_like_expression(s: str) -> bool:
    """Only digits, operators, brackets and LaTeX commands: no words, so a sentence never counts."""
    return bool(re.search(r"\d", s)) and not re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", s))


def has_operator(expression: str) -> bool:
    """True if the expression contains an arithmetic operation, not just a bare number."""
    s = re.sub(r"^\s*-", "", expression)  # a leading minus sign alone is not an operation
    return bool(re.search(r"[-+*/×÷^]|\\times|\\div|\\cdot|\\frac", s))


def gold_number(answer: str) -> float:
    """Gold answer from a GSM8K answer field ('... #### 72') or a bare number string."""
    return float(str(answer).split("####")[-1].strip().replace(",", ""))


def is_correct(pred: float | None, gold: float, tol: float = 1e-6) -> bool:
    """Dhoka et al.'s correctness rule, used only to reproduce their scores (reproduce_dhoka.py)."""
    return pred is not None and math.isclose(pred, gold, rel_tol=tol, abs_tol=tol)


FRACTIONAL_TOLERANCE = Fraction(1, 200)
SCORER_VERSION = "exact-v1"  # answer_correct below (since 2026-12-20: exact for integer gold, 0.005 otherwise)


def _exact(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(repr(float(x))) if isinstance(x, float) else Fraction(x)


def answer_correct(pred, gold) -> bool:
    """Final-answer check used for all our experiments.

    Integer gold: the prediction must equal it exactly. Non-integer gold (some GSM-Hard answers, e.g.
    14053029.666...): the prediction must agree to two decimal places, |pred - gold| <= 0.005.
    No relative tolerance, so 74,364,308 is wrong for 74,363,508. (The rounding tolerance for
    intermediate steps is separate: rorc.stepcalc._written_ok.)
    """
    if pred is None or gold is None:
        return False
    try:
        p, g = _exact(pred), _exact(gold)
    except (ValueError, OverflowError, TypeError):
        return False
    if g.denominator == 1:
        return p == g
    return abs(p - g) <= FRACTIONAL_TOLERANCE
