"""Safe arithmetic evaluation of model-written expressions.

Model outputs are never passed to ``eval`` or ``sympy.sympify``. Expressions are
tokenized, normalized, parsed with :mod:`ast`, and evaluated by walking a small
whitelist of node types with exact :class:`fractions.Fraction` arithmetic.
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction
from typing import Iterable, Mapping

MAX_EXPRESSION_CHARS = 400
MAX_ABS_VALUE = Fraction(10) ** 30
MAX_EXPONENT = 12


class CalcError(ValueError):
    """Raised when an expression cannot be parsed or safely evaluated."""


_TOKEN_RE = re.compile(r"\s*(?:(\d+\.\d*|\.\d+|\d+)|([A-Za-z_]+)|(\*\*|//|[-+*/%()]))")


def _replace_symbols(text: str) -> str:
    text = text.strip().strip("`").strip()
    text = text.replace("\\left", "").replace("\\right", "")
    for latex, op in (("\\times", "*"), ("\\cdot", "*"), ("\\div", "/")):
        text = text.replace(latex, op)
    for cmd in ("\\dfrac", "\\tfrac"):
        text = text.replace(cmd, "\\frac")
    for spacing in ("\\,", "\\;", "\\!", "\\ "):
        text = text.replace(spacing, " ")
    while True:  # innermost \frac{a}{b} first, so nested fractions work
        new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)
        if new == text:
            break
        text = new
    text = text.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    text = text.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    text = text.replace("^", "**")
    text = text.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    text = text.replace("$", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # thousands separators: 1,600 -> 1600
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)  # 50% -> (50/100)
    return text.strip().rstrip(".").strip()


def _tokenize(text: str, variables: Iterable[str]) -> list[tuple[str, str]]:
    """Split an expression into (kind, value) tokens; kind is num, name or op."""
    allowed = set(variables)
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match or match.end() == pos:
            raise CalcError(f"unexpected character {text[pos]!r}")
        number, name, op = match.groups()
        if number is not None:
            tokens.append(("num", number))
        elif name is not None:
            if name in allowed:
                tokens.append(("name", name))
            elif name in ("x", "X") and not allowed:
                tokens.append(("op", "*"))  # "3 x 4" used as multiplication
            elif all(ch in allowed for ch in name):
                tokens.extend(("name", ch) for ch in name)  # "xy" -> x*y
            else:
                raise CalcError(f"unknown name {name!r}")
        else:
            tokens.append(("op", op))
        pos = match.end()
    return tokens


def _insert_implicit_multiplication(tokens: list[tuple[str, str]]) -> str:
    out: list[str] = []
    prev: tuple[str, str] | None = None
    for tok in tokens:
        if prev is not None:
            left_value = prev[0] in ("num", "name") or prev == ("op", ")")
            right_value = tok[0] in ("num", "name") or tok == ("op", "(")
            if left_value and right_value:
                if prev[0] == "num" and tok[0] == "num":
                    raise CalcError("two numbers without an operator")
                out.append("*")
        out.append(tok[1])
        prev = tok
    return " ".join(out)


def normalize_expression(text: str, variables: Iterable[str] = ()) -> str:
    """Return a Python-syntax arithmetic expression, or raise CalcError."""
    if text is None:
        raise CalcError("empty expression")
    text = _replace_symbols(str(text))
    if not text:
        raise CalcError("empty expression")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise CalcError("expression too long")
    return _insert_implicit_multiplication(_tokenize(text, variables))


def _check_size(value: Fraction) -> Fraction:
    if abs(value) > MAX_ABS_VALUE:
        raise CalcError("value too large")
    return value


def literal_value(node: ast.Constant, src: str) -> Fraction:
    """A number literal as written in ``src``, exactly: '0.1' is 1/10 and '9007199254740993.0' keeps its
    last digit (going through a Python float would round both)."""
    text = ast.get_source_segment(src, node) if src else None
    try:
        return Fraction(text.replace("_", "")) if text else Fraction(str(node.value))
    except ValueError:
        return Fraction(str(node.value))


def _eval_node(node: ast.AST, env: Mapping[str, Fraction], src: str = "") -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env, src)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return _check_size(literal_value(node, src))
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise CalcError(f"unbound variable {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand, env, src)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env, src)
        right = _eval_node(node.right, env, src)
        op = node.op
        if isinstance(op, ast.Add):
            return _check_size(left + right)
        if isinstance(op, ast.Sub):
            return _check_size(left - right)
        if isinstance(op, ast.Mult):
            return _check_size(left * right)
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if right == 0:
                raise CalcError("division by zero")
            if isinstance(op, ast.Div):
                return _check_size(left / right)
            if isinstance(op, ast.FloorDiv):
                return Fraction(left // right)
            return _check_size(left % right)
        if isinstance(op, ast.Pow):
            if right.denominator != 1 or abs(right) > MAX_EXPONENT:
                raise CalcError("unsupported exponent")
            if left == 0 and right < 0:
                raise CalcError("division by zero")
            return _check_size(left ** int(right))
    raise CalcError(f"disallowed syntax: {type(node).__name__}")


def evaluate_expression(text: str, variables: Mapping[str, Fraction | int | float] | None = None) -> Fraction:
    """Evaluate an arithmetic expression exactly.

    ``variables`` binds single-letter names for symbolic expressions. Text with ``=`` is accepted only
    if every side evaluates and all sides are equal (``(16 - 3 - 4) * 2 = 18``); an unresolved name
    (``x = 3 + 4``) or a contradiction (``2 + 3 = 6``) raises CalcError instead of being repaired.
    """
    env = {k: Fraction(str(v)) for k, v in (variables or {}).items()}
    if text is None or not str(text).strip():
        raise CalcError("empty expression")
    sides = str(text).split("=")
    if any(not s.strip() for s in sides):
        raise CalcError("empty side of an equation")
    values = []
    for side in sides:
        try:
            src = normalize_expression(side, env.keys())
            values.append(_eval_node(ast.parse(src, mode="eval"), env, src))
        except CalcError:
            raise
        except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
            raise CalcError(str(exc)) from exc
    if any(v != values[0] for v in values[1:]):
        raise CalcError("contradictory equation: sides differ")
    return values[0]


def to_number(text: str | int | float | Fraction) -> Fraction:
    """Parse a gold or predicted answer such as '1,600', '$18', '7.5' or '18.00'."""
    if isinstance(text, Fraction):
        return text
    if isinstance(text, (int, float)):
        if isinstance(text, float) and not math.isfinite(text):
            raise CalcError(f"not a finite number: {text!r}")
        return Fraction(str(text))
    cleaned = str(text).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError) as exc:
        raise CalcError(f"not a number: {text!r}") from exc
