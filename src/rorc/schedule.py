"""External operation tracking: the harness walks through an expression, the model does each operation.

This separates the two things a model must do to compute a multi-step expression such as
``(16 - 3 - 4) * 2``: keep track of which operation comes next on which values (tracking), and get
each operation right (arithmetic). The harness takes over tracking: it writes the operations one at
a time in evaluation order, ``16 - 3 =``, and the model writes only the value. The next operation
uses the value the model wrote (``13 - 4 =``), so the model's own errors carry forward, as they
would with any scheduler that executes a plan step by step.

    steps = expression_steps("(16 - 3 - 4) * 2")   # [("16", "-", "3"), (0, "-", "4"), (1, "*", "2")]
"""
from __future__ import annotations

import ast
import re
from fractions import Fraction
from math import gcd

from .stepcalc import _written_ok

_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
# The value the model writes, at the start of its reply: a number (1,300 or 2.5), a fraction written
# without spaces (200/3) or a LaTeX fraction (\frac{200}{3}), optionally after spaces, a dollar sign or an
# opening \( or \[.
_NUM_RE = r"-?\d[\d,]*(?:\.\d+)?"
_VALUE = re.compile(r"\s*(?:\\[(\[]\s*)?(?:\\?\$\s*)?(?:\\[dt]?frac\{\s*(?P<fn>" + _NUM_RE + r")\s*\}\{\s*(?P<fd>"
                    + _NUM_RE + r")\s*\}|(?P<n>" + _NUM_RE + r")(?:/(?P<d>" + _NUM_RE + r"))?)")
# What may not come right after the value. An exponent (5e2) or a '/' without a denominator (5/) means the
# value is incomplete; more arithmetic or an '=' on the same line means the reply restates or continues a
# calculation ('6 / 3 = 2', '5 + 100') instead of giving the value. Units and words may follow ('13 apples').
_EXPONENT = re.compile(r"[eE][+-]?\d")
_OPEN_FRACTION = re.compile(r"/")
_CONTINUES = re.compile(r"[ \t]*(?:=|(?:[-+*/×÷^]|\\times|\\div|\\cdot)[ \t]*[\d(.\\$]|x[ \t]*\d)")
STEP_TOKENS = 12  # default tokens the model may write per operation (run_eval.py --step-tokens)
# v3: strict reading (see parse_reply), and every step keeps its complete reply, token count and whether it
# used its whole token budget. v2 read the leading number whatever followed it ('6 / 3 = 2' gave the
# fraction 6/3, '5/0' gave 5) and kept only the reply's first line; v1 read plain numbers only.
SCHEDULER_VERSION = "v3"


class Unsupported(ValueError):
    """The expression has something other than numbers, + - * / and parentheses."""


def expression_steps(expr: str) -> list[tuple]:
    """The binary operations of ``expr`` in evaluation order (left before right, inner before outer).

    Each step is ``(left, op, right)``; an operand is either a number as written in the expression
    (a string) or an int ``k``, the value of step ``k``.
    """
    src = expr.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError as exc:
        raise Unsupported(str(exc)) from None
    steps: list[tuple] = []

    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ast.get_source_segment(src, node)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)):
            return "-" + ast.get_source_segment(src, node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = visit(node.left), visit(node.right)
            steps.append((left, _OPS[type(node.op)], right))
            return len(steps) - 1
        raise Unsupported(f"unsupported part {ast.dump(node)[:60]}")

    visit(tree)
    if not steps:
        raise Unsupported("no operation")
    return steps


def _number(s: str) -> Fraction:
    """A number as shown in an operation: '1,300', '2.5', '-3' or a fraction in parentheses '(200/3)'."""
    s = s.replace(",", "").strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    return Fraction(s)


def parse_reply(reply: str) -> tuple[str | None, str | None, int]:
    """Read the value at the start of the model's reply.

    Returns ``(value, why_not, end)``: the value as a plain string ('13', '2.5', '200/3') or None, the
    reason it was not accepted, and where the value ends in the reply. A fraction counts only as two
    integers in lowest terms ('200/3'; not '6/3', '2.5/3' or '5/0'), so restating a division is never
    read as its result.
    """
    m = _VALUE.match(reply)
    if not m:
        return None, "no number", 0
    end = m.end()
    if _EXPONENT.match(reply, end):
        return None, "exponent", end
    if _OPEN_FRACTION.match(reply, end):
        return None, "incomplete fraction", end
    if _CONTINUES.match(reply, end):
        return None, "continues the calculation", end
    num, den = (m.group("fn"), m.group("fd")) if m.group("fn") is not None else (m.group("n"), m.group("d"))
    num = num.replace(",", "")
    if den is None:
        return num, None, end
    den = den.replace(",", "")
    if "." in num or "." in den or den.startswith("-"):
        return None, "fraction of non-integers", end
    a, b = int(num), int(den)
    if b == 0:
        return None, "zero denominator", end
    if b == 1 or gcd(a, b) != 1:
        return None, "fraction not in lowest terms", end
    return f"{a}/{b}", None, end


def read_value(reply: str) -> str | None:
    """The value at the start of the model's reply, as a plain string ('13', '2.5', '200/3'), or None."""
    return parse_reply(reply)[0]


def shown(value: str) -> str:
    """How a written value appears as an operand of a later operation: fractions in parentheses."""
    return f"({value})" if "/" in value else value


def _apply(a: Fraction, op: str, b: Fraction) -> Fraction | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b if b != 0 else None


def run_schedule(prefixes: list[str], step_lists: list[list[tuple]], round_fn) -> list[dict]:
    """Run every schedule; ``round_fn(texts)`` continues each text (the model writes a value).

    ``round_fn`` returns per text either the reply, or a dict with the reply ('text'), its token count
    ('n_new_tokens') and whether it used the whole token budget ('hit_cap'). ``prefixes`` are the prompts
    up to where the assistant's answer starts. Returns per schedule the transcript; one record per step
    (operation shown, complete reply, tokens, value read or why none was, exact value, correct); whether
    every step was right; the final value; why it stopped early (``fail``) if it did; the tokens written;
    how many replies used their whole budget; and whether a value ran into the end of the budget
    (``value_at_cap``: it may have been cut off).
    """
    states = [{"text": "", "steps": [], "fail": None} for _ in prefixes]
    n_rounds = max((len(s) for s in step_lists), default=0)
    for k in range(n_rounds):
        active = [i for i, s in enumerate(states) if s["fail"] is None and k < len(step_lists[i])]
        if not active:
            break
        ops = {}
        for i in active:
            left, op, right = step_lists[i][k]
            done = states[i]["steps"]
            a = left if isinstance(left, str) else shown(done[left]["written"])
            b = right if isinstance(right, str) else shown(done[right]["written"])
            ops[i] = (a, op, b)
            states[i]["text"] += ("\n" if k else "") + f"{a} {op} {b} ="
        replies = round_fn([prefixes[i] + states[i]["text"] for i in active])
        for i, out in zip(active, replies):
            g = out if isinstance(out, dict) else {"text": out, "n_new_tokens": None, "hit_cap": None}
            reply, s = g["text"], states[i]
            written, why, end = parse_reply(reply)
            a, op, b = ops[i]
            step = {"operation": f"{a} {op} {b}", "reply": reply, "n_tokens": g["n_new_tokens"],
                    "hit_cap": g["hit_cap"], "value_at_cap": bool(g["hit_cap"]) and end > 0 and end >= len(reply.rstrip()),
                    "written": written, "rejected": why}
            if written is None:
                s["fail"] = f"step {k}: {why}"
                s["text"] += " " + reply.strip().split("\n")[0][:80]
                s["steps"].append({**step, "exact": None, "correct": False})
                continue
            s["text"] += " " + written
            exact = _apply(_number(a), op, _number(b))
            s["steps"].append({**step, "exact": None if exact is None else str(exact),
                               "correct": exact is not None and _written_ok(written, exact)})
    out = []
    for s, steps in zip(states, step_lists):
        complete = s["fail"] is None and len(s["steps"]) == len(steps) and all(x["written"] for x in s["steps"])
        tokens = [x["n_tokens"] for x in s["steps"]]
        out.append({"text": s["text"], "steps": s["steps"], "fail": s["fail"],
                    "all_steps_correct": complete and all(x["correct"] for x in s["steps"]),
                    "final": s["steps"][-1]["written"] if complete else None,
                    "n_new_tokens": sum(tokens) if None not in tokens else None,
                    "steps_at_cap": sum(bool(x["hit_cap"]) for x in s["steps"]),
                    "value_at_cap": any(x["value_at_cap"] for x in s["steps"])})
    return out


def reread(steps: list[dict], n_operations: int) -> tuple[str, list[dict], str | None]:
    """Read the saved replies of an earlier run again with this version's rule (``parse_reply``).

    Returns ``(status, steps, fail)``. 'same': every reply is read as before. 'rescored': a reply is
    now rejected, so the schedule stops there (as it would have, run with this rule; the later steps are
    dropped), or only the last value changes. 'regenerate': an earlier value changes, so later operations
    would have shown other numbers to the model; only a new run gives that schedule.
    """
    new: list[dict] = []
    for k, st in enumerate(steps):
        written, why, _ = parse_reply(st.get("reply") or "")
        old = st.get("written")
        if written is not None and old is not None and Fraction(written) == Fraction(old):
            new.append(st)
            continue
        if written is None and old is None:  # failed then too: the schedule stopped here
            new.append({**st, "rejected": why})
            return "same", new, f"step {k}: {why}"
        if written is None:  # now rejected: the schedule stops here
            new.append({**st, "written": None, "rejected": why, "correct": False})
            return "rescored", new, f"step {k}: {why}"
        if k == n_operations - 1:  # a new last value: nothing comes after it
            exact = Fraction(st["exact"]) if st.get("exact") is not None else None
            new.append({**st, "written": written, "rejected": None,
                        "correct": exact is not None and _written_ok(written, exact)})
            return "rescored", new, None
        return "regenerate", steps, None
    return "same", new, None
