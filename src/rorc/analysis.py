"""Small, testable helpers for the analysis of saved results (no model, no GPU).

- ``dropped_term_values``: the values an expression takes when one operand subtree is left out, used to test
  whether a wrong answer comes from skipping part of the computation rather than from bad arithmetic.
- ``repeating_intermediate``: whether any intermediate value of an expression is a repeating decimal, where
  rounding conventions could decide correctness.
- ``count_operations`` / ``whole_expression_call``: how much of an expression one calculator call evaluated.
- ``holm``: Holm-Bonferroni adjusted p-values for a family of tests.
"""
from __future__ import annotations

import ast
import copy
import re
from collections import Counter
from fractions import Fraction

from .calculator import literal_value
from .schedule import Unsupported, expression_steps

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _normalize(expr: str) -> str:
    return (expr.replace(",", "").replace("×", "*").replace("÷", "/").replace("−", "-")
            .replace("^", "**").strip())


def _value(node: ast.AST, src: str) -> Fraction:
    if isinstance(node, ast.Expression):
        return _value(node.body, src)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return literal_value(node, src)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _value(node.operand, src)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _value(node.left, src), _value(node.right, src)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise ZeroDivisionError
            return a / b
    raise ValueError(f"unsupported node {type(node).__name__}")


def _parse(expr: str) -> ast.Expression | None:
    try:
        return ast.parse(_normalize(expr), mode="eval")
    except SyntaxError:
        return None


def dropped_term_values(expr: str) -> set[Fraction]:
    """Values of ``expr`` with one operand subtree dropped: every binary operation is replaced, in turn,
    by its left or its right operand. ``2*70 + (70 + 15)`` gives, among others, 155 (the ``2*`` dropped)."""
    tree = _parse(expr)
    if tree is None:
        return set()
    src = _normalize(expr)
    n_binops = sum(isinstance(n, ast.BinOp) for n in ast.walk(tree))
    out: set[Fraction] = set()
    for k in range(n_binops):
        for side in ("left", "right"):
            t = copy.deepcopy(tree)
            target = [n for n in ast.walk(t) if isinstance(n, ast.BinOp)][k]
            child = getattr(target, side)
            for parent in ast.walk(t):
                for field in ("body", "left", "right", "operand"):
                    if getattr(parent, field, None) is target:
                        setattr(parent, field, child)
            try:
                out.add(_value(t, src))
            except (ValueError, ZeroDivisionError):
                pass
    return out


def matches_dropped_term(pred, expr: str, tol: Fraction = Fraction(1, 200)) -> bool:
    """True when ``pred`` equals (within ``tol``) the value of ``expr`` with one operand subtree dropped."""
    if pred is None:
        return False
    try:
        p = Fraction(str(pred))
    except (ValueError, ZeroDivisionError):
        return False
    return any(abs(p - v) <= tol for v in dropped_term_values(expr))


def _terminates(x: Fraction) -> bool:
    d = x.denominator
    for f in (2, 5):
        while d % f == 0:
            d //= f
    return d == 1


def repeating_intermediate(expr: str) -> bool | None:
    """Whether any intermediate value of ``expr`` (in the scheduler's evaluation order) is a repeating
    decimal such as 100/3; None when the scheduler cannot split the expression."""
    try:
        steps = expression_steps(expr)
    except Unsupported:
        return None
    values: list[Fraction] = []

    def operand(x) -> Fraction:
        return values[x] if isinstance(x, int) else Fraction(_normalize(x).strip("() "))

    for a, op, b in steps:
        x, y = operand(a), operand(b)
        if op == "/" and y == 0:
            return None
        values.append({"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else Fraction(0)}[op])
    return any(not _terminates(v) for v in values)


def count_operations(text: str) -> int:
    """Number of binary arithmetic operations in a calculator input such as ``20 * 3 - 15``."""
    tree = _parse(text)
    if tree is not None:
        return sum(isinstance(n, ast.BinOp) for n in ast.walk(tree))
    return len(re.findall(r"(?<=[\d)])\s*[-+*/]\s*(?=[\d(])", _normalize(text)))


def number_multiset(text: str) -> Counter:
    return Counter(float(x) for x in _NUM_RE.findall(text.replace(",", "")))


def whole_expression_call(call: str, gold_expr: str) -> bool:
    """A calculator call that contains every number of a multi-operation gold expression and does at least
    two operations itself, so the calculator, not the model, kept track of the steps."""
    if count_operations(gold_expr) < 2 or count_operations(call) < 2:
        return False
    return not (number_multiset(gold_expr) - number_multiset(call))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
