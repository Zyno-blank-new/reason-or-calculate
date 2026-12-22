"""The external scheduler of E9 (rorc.schedule): step order, carrying the model's values forward, checking."""
import pytest

from rorc.schedule import Unsupported, expression_steps, parse_reply, read_value, reread, run_schedule


def test_steps_follow_evaluation_order():
    assert expression_steps("(16 - 3 - 4) * 2") == [("16", "-", "3"), (0, "-", "4"), (1, "*", "2")]
    assert expression_steps("2*70 + (70 + 15)") == [("2", "*", "70"), ("70", "+", "15"), (0, "+", 1)]
    # numbers keep the form they have in the expression; unicode minus and unary minus are handled
    assert expression_steps("52*(1.00 + 3.00)") == [("1.00", "+", "3.00"), ("52", "*", 0)]
    assert expression_steps("5 \u2212 4/5") == [("4", "/", "5"), ("5", "-", 0)]
    assert expression_steps("-3 + 5") == [("-3", "+", "5")]


@pytest.mark.parametrize("bad", ["2**3", "x + 1", "5", "(1 + 2", "True + 1"])
def test_unsupported_expressions(bad):
    with pytest.raises(Unsupported):
        expression_steps(bad)


def scripted(values):
    """A fake model: answers each operation (the last line of the text) from a dict, else computes it."""
    def round_fn(texts):
        out = []
        for t in texts:
            op = t.split("\n")[-1].removesuffix(" =")
            out.append(values.get(op, " " + str(eval(op))) + "\nmore text")
        return out
    return round_fn


def test_all_steps_right():
    [r] = run_schedule(["P:\n"], [expression_steps("(16 - 3 - 4) * 2")], scripted({}))
    assert r["all_steps_correct"] and r["final"] == "18" and r["fail"] is None
    assert r["text"] == "16 - 3 = 13\n13 - 4 = 9\n9 * 2 = 18"


def test_wrong_value_is_carried_forward():
    [r] = run_schedule(["P:\n"], [expression_steps("(16 - 3 - 4) * 2")], scripted({"16 - 3": " 12"}))
    assert [s["operation"] for s in r["steps"]] == ["16 - 3", "12 - 4", "8 * 2"]
    assert [s["correct"] for s in r["steps"]] == [False, True, True]
    assert not r["all_steps_correct"] and r["final"] == "16"


def test_rounded_value_counts_as_right_and_missing_number_fails():
    [r] = run_schedule(["P:\n"], [expression_steps("200 / 3 * 3")], scripted({"200 / 3": " 66.67", "66.67 * 3": " 200.01"}))
    assert r["all_steps_correct"] and r["final"] == "200.01"
    [r] = run_schedule(["P:\n"], [expression_steps("1 + 2 + 3")], scripted({"3 + 3": " six"}))
    assert r["fail"] == "step 1: no number" and not r["all_steps_correct"] and r["final"] is None


def test_schedules_of_different_lengths_run_together():
    rows = run_schedule(["A:\n", "B:\n"], [expression_steps("1 + 2"), expression_steps("(1 + 2) * (3 + 4)")],
                        scripted({}))
    assert [r["final"] for r in rows] == ["3", "21"]
    assert all(r["all_steps_correct"] for r in rows)


@pytest.mark.parametrize("reply,value", [
    (" 13\nmore", "13"), ("$1,300 in total", "1300"), (" 2.5", "2.5"), (" 200/3", "200/3"), (" -5/3", "-5/3"),
    (" \\frac{200}{3}", "200/3"), ("\\( 13 \\)", "13"), (" -7.25,", "-7.25"), (" 13 apples", "13"), (" 13.", "13"),
    (" 13\n+ 5 on the next line", "13"), (" 13 - that is all", "13"),
    (" thirteen", None), (" **13**", None)])
def test_read_value(reply, value):
    assert read_value(reply) == value


@pytest.mark.parametrize("reply,why", [
    (" 5/0", "zero denominator"), (" 5/", "incomplete fraction"), (" 5/x", "incomplete fraction"),
    (" 5e2", "exponent"), (" 5E+2", "exponent"),
    (" 5 + 100", "continues the calculation"), (" 6 / 3 = 2", "continues the calculation"),
    (" 13 = 13", "continues the calculation"), (" 3 \\times 4", "continues the calculation"),
    (" 12 x 3", "continues the calculation"), (" 3 * (4 + 1)", "continues the calculation"),
    (" 4/2", "fraction not in lowest terms"), (" 60/3 = 20", "continues the calculation"),
    (" \\frac{6}{3}", "fraction not in lowest terms"), (" 7/1", "fraction not in lowest terms"),
    (" 2.5/3", "fraction of non-integers"), (" six", "no number")])
def test_rejected_replies_say_why(reply, why):
    value, reason, _ = parse_reply(reply)
    assert value is None and reason == why


def test_fraction_values_are_exact_and_carried_in_parentheses():
    [r] = run_schedule(["P:\n"], [expression_steps("200 / 3 * 9")], scripted({"200 / 3": " \\frac{200}{3}"}))
    assert [s["operation"] for s in r["steps"]] == ["200 / 3", "(200/3) * 9"]
    assert r["steps"][0]["written"] == "200/3" and r["steps"][0]["reply"] == " \\frac{200}{3}\nmore text"
    assert r["all_steps_correct"] and float(r["final"]) == 600  # the fake model writes '600.0'
    [r] = run_schedule(["P:\n"], [expression_steps("200 / 3 * 9")], scripted({"200 / 3": " 67"}))
    assert not r["steps"][0]["correct"]  # an integer must be exact


def test_failed_step_keeps_the_reply():
    [r] = run_schedule(["P:\n"], [expression_steps("1 + 2 + 3")], scripted({"3 + 3": " six"}))
    assert r["steps"][-1] == {"operation": "3 + 3", "reply": " six\nmore text", "n_tokens": None, "hit_cap": None,
                              "value_at_cap": False, "written": None, "rejected": "no number", "exact": None,
                              "correct": False}


def test_restated_division_is_not_read_as_its_result():
    # v2 read '6 / 3' as the fraction 6/3 = 2: right, whatever the model wrote after it
    [r] = run_schedule(["P:\n"], [expression_steps("6 / 3 + 1")], scripted({"6 / 3": " 6 / 3 = 2"}))
    assert r["fail"] == "step 0: continues the calculation" and r["final"] is None and len(r["steps"]) == 1


def test_tokens_and_budget_are_kept_per_step_and_per_problem():
    budget = 4

    def round_fn(texts):
        out = []
        for t in texts:
            op = t.split("\n")[-1].removesuffix(" =")
            value = {"10 * 10": "1000000"}.get(op, str(eval(op)))  # a value cut off by the budget
            out.append({"text": value, "n_new_tokens": min(len(value), budget), "hit_cap": len(value) >= budget})
        return out
    rows = run_schedule(["A:\n", "B:\n"], [expression_steps("1 + 2"), expression_steps("10 * 10 + 1")], round_fn)
    assert rows[0]["n_new_tokens"] == 1 and rows[0]["steps_at_cap"] == 0 and not rows[0]["value_at_cap"]
    assert rows[1]["n_new_tokens"] == 4 + 4 and rows[1]["steps_at_cap"] == 2 and rows[1]["value_at_cap"]
    assert [s["n_tokens"] for s in rows[1]["steps"]] == [4, 4]


def test_reread_tells_rescoring_from_regeneration():
    ok = {"operation": "6 / 3", "reply": "2", "written": "2", "exact": "2", "correct": True}
    restated = {"operation": "6 / 3", "reply": "6 / 3 = 2", "written": "2", "exact": "2", "correct": True}
    last = {"operation": "2 + 1", "reply": "3", "written": "3", "exact": "3", "correct": True}
    assert reread([ok, last], 2)[0] == "same"
    status, steps, fail = reread([restated, last], 2)  # now rejected at step 0: the schedule stops there
    assert status == "rescored" and len(steps) == 1 and steps[0]["written"] is None and fail.startswith("step 0")
    # an earlier value read differently: later operations would have shown other numbers
    changed = {"operation": "8 / 4", "reply": "4/2", "written": "4", "exact": "2", "correct": False}
    assert reread([changed, last], 2)[0] == "rescored"  # '4/2' is now rejected, not re-read
    other = {"operation": "1 + 1", "reply": "2", "written": "3", "exact": "2", "correct": False}
    assert reread([other, last], 2)[0] == "regenerate"
    assert reread([ok, {**last, "written": "4", "correct": False}], 2)[0:1] == ("rescored",)
