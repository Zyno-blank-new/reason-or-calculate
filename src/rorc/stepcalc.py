"""Arithmetic steps inside chain-of-thought text.

``calculator_call`` is the tool in the ``cot_calc`` condition: when the model has just written
``<arithmetic> =``, the calculator computes the arithmetic and the value is inserted after the ``=``,
before the model writes anything else (as in the GSM8K calculator of Cobbe et al., 2021).

``audit_steps`` finds every ``<arithmetic> = <number>`` the model wrote itself and checks the number,
which gives an arithmetic error rate for natural step-by-step answers.
"""
from __future__ import annotations

import re
from fractions import Fraction

from .calculator import CalcError, evaluate_expression

# Characters and LaTeX commands that can make up an arithmetic expression written in text or LaTeX.
# Unit labels such as \text{ meters/sprint} are allowed inside an expression and dropped before computing.
_UNIT = r"\\(?:text|mathrm|textrm|mbox)\{[^{}]*\}"
_PIECE = (_UNIT + r"|\d[\d,]*(?:\.\d+)?|\.\d+|[ \t+\-*/×÷·−()\[\]{}^%$]"
          r"|\\times|\\div|\\cdot|\\frac|\\dfrac|\\tfrac|\\left|\\right|\\%|\\\$|\\[,;! ]")
# Atomic, possessive repetition: each piece is matched once and never re-split, so the search is linear
# (a plain (?:...)+ backtracks exponentially on long digit runs such as "0000...0x").
_TAIL = re.compile(rf"(?>{_PIECE})++$")
_WINDOW = 300  # an arithmetic step is never longer than this; search only the end of the text
_OPERATOR = re.compile(r"[+*/×÷·−^]|(?<=[\d)\s}])-|\\times|\\div|\\cdot|\\frac|\\dfrac|\\tfrac|%")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
_RESULT = re.compile(r"[ \t]*\\?\$?[ \t]*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
_CONTINUES = re.compile(r"[ \t]*(?:[+*/×÷·(^]|-\s*\d|\\times|\\div|\\cdot|\\frac)")
_OPEN, _CLOSE = "([{", ")]}"


def _balance_start(tail: str) -> str:
    """Drop opening brackets at the start that are never closed (e.g. from ``\\[ 3 + 4 =``)."""
    tail = tail.strip()
    while tail and tail[0] in _OPEN and sum(tail.count(c) for c in _OPEN) > sum(tail.count(c) for c in _CLOSE):
        tail = tail[1:].lstrip()
    return tail


def _clean(expr: str) -> str:
    expr = re.sub(r"/\s*" + _UNIT, " ", expr)  # \$4.00/\text{carton}: a per-unit label, not a division
    expr = re.sub(_UNIT, " ", expr)
    expr = expr.replace("\\%", "%").replace("\\$", "").replace("$", "").replace("−", "-")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr)


def trailing_arithmetic(text: str) -> tuple[str, Fraction] | None:
    """The arithmetic expression at the very end of ``text`` and its exact value, or None.

    The expression must contain at least two numbers and one operator, start with a number, ``(``,
    ``-`` or ``\\frac``, and directly follow something that is not part of a word or subscript, so
    ``x_{1} + 3`` or ``2x + 3`` are never evaluated.
    """
    window = text[-_WINDOW:]
    m = _TAIL.search(window)
    if not m or (m.start() == 0 and len(text) > _WINDOW):
        return None
    before, tail = window[: m.start()], m.group(0)
    if before.endswith("\\") and tail[:1] in "([":  # LaTeX delimiter \( or \[
        tail = tail[1:]
    elif before and not tail[0].isspace() and (before[-1].isalnum() or before[-1] in "_^\\"):
        return None  # glued to a word, subscript or command, e.g. x_{1} + 3
    tail = _balance_start(tail)
    if not tail or not (tail[0].isdigit() or tail[0] in "(.-$"
                        or tail.startswith(("\\frac", "\\dfrac", "\\tfrac", "\\$"))):
        return None
    expr = _clean(tail)
    if "," in expr or len(_NUMBER.findall(expr)) < 2 or not _OPERATOR.search(expr):
        return None
    try:
        return tail, evaluate_expression(expr)
    except (CalcError, ZeroDivisionError, ValueError, OverflowError):
        return None


# Recorded with every calculator run. v3 reads number literals from their text; v2 (all our cot_calc,
# cot_calc_fast and gold_compute_calc results) went through Python floats, which changed 127 of their 245,613
# calls past the 16th significant digit; v1 rounded values to 4 decimals (the dev pilot only).
CALCULATOR_FORMAT = "exact-v3"


def format_value(value: Fraction) -> str:
    """How the calculator writes a value into the text, always exactly.

    Integers as integers, terminating decimals in full ('2.5', '0.0009765625'), and anything else as a
    reduced fraction ('100/3'), which the calculator reads back exactly if the model reuses it.
    """
    if value.denominator == 1:
        return str(value.numerator)
    den, twos, fives = value.denominator, 0, 0
    while den % 2 == 0:
        den, twos = den // 2, twos + 1
    while den % 5 == 0:
        den, fives = den // 5, fives + 1
    if den != 1:
        return f"{value.numerator}/{value.denominator}"
    places = max(twos, fives)
    scaled = abs(value.numerator) * 10 ** places // value.denominator
    whole, frac = divmod(scaled, 10 ** places)
    return ("-" if value < 0 else "") + f"{whole}.{frac:0{places}d}".rstrip("0")


def calculator_call(text: str) -> dict | None:
    """If ``text`` ends with ``<arithmetic> =``, return the call: expression and the value to insert."""
    if not text.rstrip().endswith("="):
        return None
    found = trailing_arithmetic(text.rstrip()[:-1])
    if not found:
        return None
    expression, value = found
    return {"expression": expression, "value": format_value(value)}


def _written_ok(written: str, exact: Fraction) -> bool:
    """Is the number the model wrote the exact value, allowing rounding to the decimals it wrote?"""
    written = written.replace(",", "")
    decimals = len(written.split(".")[1]) if "." in written else 0
    tol = Fraction(1, 2 * 10 ** decimals) if decimals else Fraction(0)
    try:
        return abs(Fraction(written) - exact) <= tol + Fraction(1, 10 ** 9)
    except (ValueError, ZeroDivisionError):
        return False


def audit_steps(text: str) -> list[dict]:
    """Every ``<arithmetic> = <number>`` step in ``text``, with whether the number is right.

    A number after ``=`` that continues into another expression (``= 3 \\times 4 = 12``) is a rewrite
    of the expression, not a result, and is skipped.
    """
    steps = []
    for m in re.finditer(r"(?<![=<>!])=(?!=)", text):
        found = trailing_arithmetic(text[: m.start()])
        if not found:
            continue
        r = _RESULT.match(text, m.end())
        if not r or _CONTINUES.match(text, r.end()):
            continue
        written = r.group(1)
        expression, exact = found
        start = text.rfind(expression, 0, m.start())
        units = [(u.start(), u.end()) for u in re.finditer(_UNIT, expression)]
        operands = [(start + n.start(), start + n.end()) for n in _NUMBER.finditer(expression)
                    if not any(a <= n.start() < b for a, b in units)]
        steps.append({"expression": expression, "written": written, "exact": format_value(exact),
                      "correct": _written_ok(written, exact), "expression_span": (start, start + len(expression)),
                      "operand_spans": operands, "result_span": (r.start(1), r.end(1))})
    return steps
