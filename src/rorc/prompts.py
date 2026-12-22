"""Prompts for each experimental condition. Every condition is zero-shot (no worked examples).

'cot_loop' and 'cot_calc' use the 'cot' prompt unchanged: the model is not told about the calculator.

The four tasks follow Cheng et al. (2025): solve the original problem, write the expression only
(formulation), and compute a given expression (computation). Answers go in \\boxed{}, the format Qwen
models are trained to use for math; the parsers in rorc.parse also accept other formats.
"""
from __future__ import annotations

BOX = "put your final answer within \\boxed{}"

# condition name -> (max_new_tokens, short description)
CONDITIONS = {
    "cot": (512, "solve the word problem, reasoning step by step"),
    "cot_loop": (512, "same prompt as cot, generated in pauses at every '=' with nothing inserted (control)"),
    "cot_calc": (512, "same prompt as cot; at every '<arithmetic> =' a calculator writes the value"),
    "expr": (128, "write one arithmetic expression for the answer, without reasoning or computing"),
    "expr_cot": (512, "reason step by step without calculating, then give one expression for the answer"),
    "own_compute": (512, "compute the model's own expression from 'expr_cot', reasoning step by step"),
    "gold_compute": (512, "compute the gold expression, reasoning step by step"),
    "gold_compute_direct": (32, "compute the gold expression, final number only"),
    # Added for E8/E9 (see README): the same calculator in one generate() call, and the two halves of
    # computing an expression: the calculator does the arithmetic, or a scheduler does the tracking.
    "cot_calc_fast": (512, "same as cot_calc, with the calculator inside a single generate() call"),
    "gold_compute_calc": (512, "compute the gold expression step by step; a calculator writes every value"),
    "gold_sched": (12, "the harness writes the gold expression's operations one at a time; the model writes "
                       "each value (12 tokens per operation)"),
}


def cot(question: str) -> list[dict]:
    return [{"role": "user", "content": f"{question}\n\nPlease reason step by step, and {BOX}."}]


def expr(question: str) -> list[dict]:
    return [{"role": "user", "content": (
        f"{question}\n\nDo not solve the problem step by step and do not calculate anything. "
        "Write a single arithmetic expression, using only numbers, + - * / and parentheses, whose value "
        "is the answer to the question. Put only the expression within \\boxed{}.")}]


def expr_cot(question: str) -> list[dict]:
    return [{"role": "user", "content": (
        f"{question}\n\nThink step by step about how to solve the problem, but do not do any arithmetic: do not "
        "calculate any intermediate or final values. At the end, write a single arithmetic expression, using only "
        "numbers from the problem, + - * / and parentheses, whose value is the answer. Put only that expression "
        "within \\boxed{}.")}]


def compute(expression: str) -> list[dict]:
    return [{"role": "user", "content": f"What is the value of {expression}?\n\nPlease reason step by step, and {BOX}."}]


def compute_direct(expression: str) -> list[dict]:
    return [{"role": "user", "content": (
        f"What is the value of {expression}?\n\nAnswer with the final number only, within \\boxed{{}}, "
        "without any explanation.")}]
