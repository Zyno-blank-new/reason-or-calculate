"""Calculator calls inside chain-of-thought: the arithmetic parser, the step audit and the generation loop."""
import string
from fractions import Fraction

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from rorc.generate import generate, generate_with_calculator
from rorc.stepcalc import audit_steps, calculator_call, format_value, trailing_arithmetic


@pytest.mark.parametrize("text,expr,value", [
    ("Janet has \\[ 16 - 3 - 4 ", "16 - 3 - 4", 9),
    ("So \\( \\frac{60}{3} \\times 4 ", "\\frac{60}{3} \\times 4", 80),
    ("Step 2: 16 - 3 ", "16 - 3", 13),
    ("The total is 48/2 ", "48/2", 24),
    ("She pays \\$16 - \\$3 ", "\\$16 - \\$3", 13),
    ("In all 1,200 + 300 ", "1,200 + 300", 1500),
    ("Then 25\\% \\times 80 ", "25\\% \\times 80", 20),
    ("Area: 3^2 + 4 ", "3^2 + 4", 13),
    ("\\frac{1}{4} \\times (3 \\times 20) ", "\\frac{1}{4} \\times (3 \\times 20)", 15),
    ("He earns 12 × 5 ", "12 × 5", 60),
    ("Total = 3 + 4 ", "3 + 4", 7),
])
def test_trailing_arithmetic_on_qwen_formats(text, expr, value):
    assert trailing_arithmetic(text) == (expr, Fraction(value))


@pytest.mark.parametrize("text", [
    "There are 5 apples ",        # one number
    "x_{1} + 3 ",                 # subscript
    "2x + 3 ",                    # variable
    "The answer is 3 + ",         # incomplete
    "10 - 2 - ",
    "Let the price be p ",
    "",
])
def test_trailing_arithmetic_rejects_non_arithmetic(text):
    assert trailing_arithmetic(text) is None


def test_calculator_call_and_format():
    assert calculator_call("So \\[ 9 \\times 2 =") == {"expression": "9 \\times 2", "value": "18"}
    assert calculator_call("100 / 3 =")["value"] == "100/3"  # exact: no rounding fed back to the model
    assert calculator_call("x =") is None
    assert calculator_call("9 * 2") is None  # no '=' at the end
    assert format_value(Fraction(5, 2)) == "2.5"


@pytest.mark.parametrize("value,text", [
    (Fraction(18), "18"), (Fraction(-7, 4), "-1.75"), (Fraction(1, 1024), "0.0009765625"),
    (Fraction(12345678, 100), "123456.78"), (Fraction(100, 3), "100/3"), (Fraction(-1, 3), "-1/3"),
])
def test_format_value_is_exact(value, text):
    from rorc.calculator import evaluate_expression
    assert format_value(value) == text
    assert evaluate_expression(text) == value  # what the calculator writes reads back exactly


def test_audit_steps():
    text = ("Janet sells 16 - 3 - 4 = 8 eggs. So \\[ 8 \\times 2 = 16 \\] and 100 / 3 = 33.33. "
            "Then 2 + 1 = 3 \\times 4 = 12, and \\$16 - \\$3 = \\$13 and 1,000 + 200 = 1,200.")
    steps = audit_steps(text)
    assert [(s["expression"], s["written"], s["correct"]) for s in steps] == [
        ("16 - 3 - 4", "8", False),
        ("8 \\times 2", "16", True),
        ("100 / 3", "33.33", True),
        ("3 \\times 4", "12", True),          # '= 3 \\times 4' is a rewrite, not a result
        ("\\$16 - \\$3", "13", True),
        ("1,000 + 200", "1,200", True),
    ]
    assert not audit_steps("100 / 3 = 33")[0]["correct"]


# --- the loop, with a scripted "model" ---------------------------------------------------------

def scripted(segments_by_prompt):
    """round_fn that plays back segments; each segment is one round (tokens = characters)."""
    seen = []

    def round_fn(prompts, budgets):
        out = []
        for p, b in zip(prompts, budgets):
            seen.append(p)
            seg, stop = segments_by_prompt[p.split("|")[0]].pop(0)
            if len(seg) > b:
                seg, stop = seg[:b], "cap"
            out.append({"text": seg, "n_tokens": len(seg), "stop": stop})
        return out
    return round_fn, seen


def test_calculator_inserts_values_and_model_continues():
    segs = {"P": [("We have 16 - 3 - 4 =", "eq"), (" eggs. So 9 \\times 2 =", "eq"), (" \\boxed{18}", "eos")],
            "Q": [("Let x =", "eq"), (" 5, done", "eos")]}
    fn, seen = scripted(segs)
    out = generate_with_calculator(None, None, ["P|", "Q|"], 200, 8, inject=True, round_fn=fn)
    assert out[0]["text"] == "We have 16 - 3 - 4 = 9 eggs. So 9 \\times 2 = 18 \\boxed{18}"
    assert [c["value"] for c in out[0]["calls"]] == ["9", "18"] and out[0]["rounds"] == 3
    assert "P|We have 16 - 3 - 4 = 9" in seen  # the model resumed after the inserted value
    assert out[1]["text"] == "Let x = 5, done" and out[1]["calls"] == []  # nothing to compute
    assert out[0]["n_new_tokens"] == len("We have 16 - 3 - 4 =") + len(" eggs. So 9 \\times 2 =") + len(" \\boxed{18}")
    assert not out[0]["hit_cap"]


def test_control_inserts_nothing_and_budget_is_respected():
    segs = {"P": [("We have 16 - 3 - 4 =", "eq"), (" 8 eggs and more text", "eos")]}
    fn, _ = scripted(segs)
    out = generate_with_calculator(None, None, ["P|"], 25, 8, inject=False, round_fn=fn)[0]
    assert out["text"] == "We have 16 - 3 - 4 = 8 eg" and out["calls"] == []  # cut at 20 + 5 tokens
    assert out["hit_cap"] and out["n_new_tokens"] == 25


# --- the loop with a real (tiny) model: the control must equal plain generation ----------------

class CharTokenizer:
    """One token per character, so re-encoding the text is exact."""
    pad_token_id, eos_token_id = 0, 96

    def __init__(self, eq_id):
        chars = [c for c in string.printable if c not in "=\r\x0b\x0c"][:95]
        self.pieces = {0: "", 96: "", **{i + 1: c for i, c in enumerate(chars)}}
        self.pieces[eq_id] = "="
        self.ids = {c: i for i, c in self.pieces.items() if c}

    def __len__(self):
        return 97

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids)

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        rows = [[self.ids[c] for c in t] for t in texts]
        n = max(map(len, rows))
        ids = torch.tensor([[0] * (n - len(r)) + r for r in rows])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


def test_control_loop_equals_plain_greedy_generation():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, eos_token_id=96, pad_token_id=0,
        tie_word_embeddings=False)).eval()
    prompts = ["abc", "hello", "xyz12"]
    plain_ids = []
    for p in prompts:  # find a token the model often generates and call it '=' so the loop pauses
        tok = CharTokenizer(eq_id=95)
        enc = tok([p])
        g = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=0)
        plain_ids += g[0, enc["input_ids"].shape[1]:].tolist()
    prompt_ids = {i for p in prompts for i in CharTokenizer(95)([p])["input_ids"][0].tolist()}
    eq_id = max((i for i in set(plain_ids) if i not in prompt_ids | {0, 96}), key=plain_ids.count)

    tok = CharTokenizer(eq_id)
    plain = generate(model, tok, prompts, 40, batch_size=1)
    loop = generate_with_calculator(model, tok, prompts, 40, batch_size=1, inject=False)
    assert sum(p["text"].count("=") for p in plain) > 0  # the pause really happens
    for p, l in zip(plain, loop):
        assert l["text"] == p["text"] and l["n_new_tokens"] == p["n_new_tokens"]
        assert l["rounds"] >= 1 + min(p["text"].count("="), 1)


def test_parser_is_fast_on_degenerate_text():
    """Pruned models emit long digit runs; a backtracking pattern took hours on these."""
    import time
    t = time.perf_counter()
    assert trailing_arithmetic("1" * 5000 + "x") is None
    assert len(audit_steps(("0" * 400 + " so 3 + 4 = 7 ") * 40)) == 40
    assert time.perf_counter() - t < 1.0


def test_long_text_keeps_only_the_final_expression():
    assert trailing_arithmetic("word " * 200 + "So 12 + 30 ") == ("12 + 30", Fraction(42))


@pytest.mark.parametrize("text,value", [  # Qwen2.5-1.5B-Instruct writes units inside the math
    ("\\[ 3 \\text{ sprints} \\times 60 \\text{ meters/sprint} ", 180),
    ("\\[ 180 \\text{ meters/session} \\times 3 \\text{ sessions/week} ", 540),
    ("\\text{Total servings} = 1 \\text{ serving/night} \\times 60 \\text{ nights} ", 60),
    ("of cartons} = \\frac{60 \\text{ servings}}{15 \\text{ servings/carton}} ", 4),
    ("\\text{Total cost} = 4 \\text{ cartons} \\times \\$4.00/\\text{carton} ", 16),
    ("\\[ |      252 \\text{ eggs/day} \\times 14 \\text{ days/week} ", 3528),
    ("|      6 \\text{ months} \\times \\$140/\\text{month} ", 840),
    ("rate: |      \\[ |      10\\% \\text{ of } \\$140 ", 14),
    ("\\frac{2 \\text{ liters}}{10 \\text{ feet}} ", Fraction(1, 5)),
    ("\\[ 700 \\text{ bananas/month} \\times 2 \\text{ months} ", 1400),
])
def test_arithmetic_with_unit_labels(text, value):
    found = trailing_arithmetic(text.replace("|", "\n"))
    assert found is not None and found[1] == value


@pytest.mark.parametrize("text", [
    "\\text{Number of cats} = 2 \\times \\text{Number of dogs} ",  # words, not arithmetic
    "\\[ \\text{Total servings} ",
    "\\text{ 3 apples} + \\text{ 4 pears} ",                          # all numbers inside labels
])
def test_unit_labels_alone_are_not_arithmetic(text):
    assert trailing_arithmetic(text) is None


def test_audit_reads_results_with_units():
    steps = audit_steps("\\[ 3 \\text{ sprints} \\times 60 \\text{ meters/sprint} = 180 \\text{ meters} \\]")
    assert [(s["written"], s["correct"]) for s in steps] == [("180", True)]


def test_decimal_literals_are_exact():
    """Numbers are read from their text, never through a Python float (which keeps about 16 digits)."""
    from rorc.calculator import evaluate_expression
    assert evaluate_expression("9007199254740993.0 - 9007199254740992") == 1  # a float gives 0
    assert evaluate_expression("0.1 + 0.2") == Fraction(3, 10)
    assert evaluate_expression("3 * 0.33333333333333333333") == Fraction("0.99999999999999999999")
    assert calculator_call("7 \\times 0.99999999999999998 =")["value"] == "6.99999999999999986"  # a float gives 7
