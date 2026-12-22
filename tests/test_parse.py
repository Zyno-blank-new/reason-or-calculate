import json
from pathlib import Path

import pytest

from rorc.parse import extract_number_dhoka, gold_number, is_correct

DHOKA_DIR = Path(__file__).resolve().parents[1] / "data" / "external" / "dhoka"


@pytest.mark.parametrize("text,expected,how", [
    ("Step 1 ... so 3 + 4 = 7.\n#### 7", 7.0, "hash"),
    ("#### 1,234", 1234.0, "hash"),
    ("#### -5", -5.0, "hash"),
    ("So the answer is $18.", 18.0, "answer_is"),
    ("She has 3 apples and buys 4, giving 7.", 7.0, "last_number"),
    ("The total is 2.50.", 2.5, "last_number"),
    ("no numbers here", None, "none"),
])
def test_extract_number_dhoka(text, expected, how):
    assert extract_number_dhoka(text) == (expected, how)


def test_hash_wins_over_later_numbers():
    assert extract_number_dhoka("#### 12\nCheck: 3 * 4 = 12, and 99 is unrelated")[0] == 12.0


def test_gold_and_correct():
    assert gold_number("She sells 16 - 3 - 4 = 9 eggs ... #### 18") == 18.0
    assert gold_number("1,000") == 1000.0
    assert is_correct(18.0, 18.0)
    assert not is_correct(None, 18.0)
    assert not is_correct(18.5, 18.0)


@pytest.mark.skipif(not (DHOKA_DIR / "eval_base_test.json").exists(), reason="run scripts/fetch.py --no-model")
@pytest.mark.parametrize("name", ["eval_base_test.json", "eval_light_test.json", "eval_main_test.json"])
def test_parser_matches_dhoka_scores_on_their_outputs(name):
    """Re-scoring their saved responses with our parser must give exactly their per-problem scores."""
    items = {}
    for line in (DHOKA_DIR / "math_test.jsonl").read_text().splitlines():
        it = json.loads(line)
        items[it["id"]] = it
    recs = [r for r in json.loads((DHOKA_DIR / name).read_text())["records"] if r["cap"] == "math"]
    assert len(recs) == 200
    for r in recs:
        pred, _ = extract_number_dhoka(r["response"])
        assert float(is_correct(pred, gold_number(items[r["id"]]["meta"]["answer"]))) == r["score"], r["id"]


from rorc.parse import extract_answer, extract_expression, has_operator, last_boxed  # noqa: E402


@pytest.mark.parametrize("text,expected", [
    ("so \\boxed{18}", "18"),
    ("\\boxed{\\frac{3}{2}} done", "\\frac{3}{2}"),
    ("first \\boxed{1} then \\boxed{2}", "2"),
    ("cut off \\boxed{12", None),
    ("no box", None),
])
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize("text,value,how", [
    ("Therefore\n\\[\n\\boxed{52}\n\\]", 52.0, "boxed"),
    ("\\boxed{\\$1,600}", 1600.0, "boxed"),
    ("\\boxed{18 \\text{ dollars}}", 18.0, "boxed"),
    ("\\boxed{\\frac{3}{2}}", 1.5, "boxed"),
    ("\\boxed{50\\%}", 50.0, "boxed"),  # GSM8K percent answers are plain numbers
    ("Jordan changes **5** diapers per day.", 5.0, "last_number"),
    ("#### 7", 7.0, "hash"),
])
def test_extract_answer(text, value, how):
    assert extract_answer(text) == (value, how)


def test_extract_expression_and_operator():
    assert extract_expression("The expression is \\boxed{(16 - 3 - 4) \\times 2}.") == ("(16 - 3 - 4) \\times 2", "boxed")
    assert extract_expression("#### (16-3-4)*2\nmore text") == ("(16-3-4)*2", "hash")
    assert extract_expression("I think it is 18") == (None, "none")
    assert has_operator("(16 - 3 - 4) * 2") and has_operator("3 \\times 4") and has_operator("\\frac{1}{2}")
    assert not has_operator("18") and not has_operator("-5") and not has_operator("1,600")


@pytest.mark.parametrize("text,value,how", [
    ("\\boxed{120 + 30}", None, "boxed_invalid"),        # arithmetic in the box is not evaluated
    ("\\boxed{x = 5}", None, "boxed_invalid"),           # equation with an unresolved variable
    ("\\boxed{2 + 3 = 6}", None, "boxed_invalid"),       # contradictory equation: no number pulled out
    ("\\boxed{5 \\text{ and } 7}", None, "boxed_invalid"),
    ("\\boxed{18 dollars}", 18.0, "boxed"),
    ("\\boxed{3/2}", 1.5, "boxed"),
    ("\\boxed{-1,600.50}", -1600.5, "boxed"),
    ("so 3 + 4 = 7. \\boxed{}", None, "boxed_invalid"),
])
def test_boxed_answer_must_be_one_number(text, value, how):
    assert extract_answer(text) == (value, how)


def test_answer_correct_is_exact():
    from fractions import Fraction
    from rorc.parse import answer_correct
    assert answer_correct(74363508.0, 74363508.0)
    assert not answer_correct(74364308.0, 74363508.0)      # was accepted by the old 1e-4 relative tolerance
    assert not answer_correct(18.0001, 18.0)
    assert not answer_correct(None, 18.0)
    assert answer_correct(14053029.67, 14053029.666666666)   # non-integer gold: two decimals
    assert not answer_correct(14053029.6, 14053029.666666666)
    assert answer_correct(Fraction(100, 3), 33.333333333333336)
    assert not answer_correct(float("inf"), 5.0) and not answer_correct(float("nan"), 5.0)


def test_huge_numbers_are_no_answer_not_a_crash():
    from rorc.parse import answer_correct, extract_answer
    big = "9" * 400
    assert extract_answer(f"\\boxed{{{big}}}")[0] is None
    assert extract_number_dhoka(f"the answer is {big}")[0] is None
    assert not answer_correct(float("inf"), 5.0)


@pytest.mark.parametrize("text,expr,how,value", [
    ("\\(\\frac{60}{3} \\times 4\\)", "\\frac{60}{3} \\times 4", "latex", 80.0),
    ("Reasoning...\nSo the expression is \\[ (16-3-4) \\times 2 \\]", "(16-3-4) \\times 2", "latex", 18.0),
    ("$12 \\div 4$", "12 \\div 4", "latex", 3.0),
    ("(16 - 3 - 4) * 2", "(16 - 3 - 4) * 2", "whole", 18.0),
    ("\\(\\frac{\\frac{1}{2}}{4}\\)", "\\frac{\\frac{1}{2}}{4}", "latex", 0.125),
    ("\\(\\dfrac{3}{2} \\cdot 400\\)", "\\dfrac{3}{2} \\cdot 400", "latex", 600.0),
])
def test_expression_fallbacks_on_real_qwen_formats(text, expr, how, value):
    from rorc.calculator import evaluate_expression
    got, got_how = extract_expression(text)
    assert (got, got_how) == (expr, how)
    assert float(evaluate_expression(got)) == value


def test_equations_are_not_repaired():
    from rorc.calculator import CalcError, evaluate_expression
    assert evaluate_expression("(16 - 3 - 4) * 2 = 18") == 18           # consistent sides
    assert evaluate_expression("3 x 4") == 12                           # 'x' between numbers is times
    for bad in ("2 + 3 = 6", "x = 3 + 4", "Total = 3 + 4", "3 + 4 =", "= 7"):
        with pytest.raises(CalcError):
            evaluate_expression(bad)
