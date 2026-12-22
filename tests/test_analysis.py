from fractions import Fraction

import pytest

from rorc.analysis import (count_operations, dropped_term_values, holm, matches_dropped_term,
                           repeating_intermediate, whole_expression_call)


def test_dropped_term_values_examples_from_the_outputs():
    # 2*70 + (70 + 15): dropping the "2*" gives 70 + 85 = 155
    assert Fraction(155) in dropped_term_values("2*70 + (70 + 15)")
    # 52*(1.00+3.00+2*3.00): dropping the "2*3.00" term gives 52 * 4 = 208
    assert Fraction(208) in dropped_term_values("52*(1.00+3.00+2*3.00)")
    # the full value is not a dropped-term value here
    assert Fraction(225) not in dropped_term_values("2*70 + (70 + 15)")


def test_dropped_term_values_single_operation_and_bad_input():
    assert dropped_term_values("16 - 3") == {Fraction(16), Fraction(3)}
    assert dropped_term_values("not an expression") == set()
    assert dropped_term_values("5") == set()


def test_matches_dropped_term_tolerance_and_none():
    assert matches_dropped_term(155.0, "2*70 + (70 + 15)")
    assert matches_dropped_term(155.004, "2*70 + (70 + 15)")
    assert not matches_dropped_term(156, "2*70 + (70 + 15)")
    assert not matches_dropped_term(None, "2*70 + (70 + 15)")


@pytest.mark.parametrize("expr, expected", [
    ("(16 - 3 - 4) * 2", False),
    ("2 + (1/2)*2", False),          # 0.5 terminates
    ("100/3*3", True),               # 33.333... on the way
    ("(10/4) * 3", False),
])
def test_repeating_intermediate(expr, expected):
    assert repeating_intermediate(expr) is expected


def test_repeating_intermediate_unsupported():
    assert repeating_intermediate("5") is None


@pytest.mark.parametrize("text, n", [("16 - 3", 1), ("20*3 - 15 - 25", 3), ("5", 0), ("(150/100)*800", 2),
                                     ("2 × 3 + 1", 2), ("1,000 - 1", 1)])
def test_count_operations(text, n):
    assert count_operations(text) == n


def test_whole_expression_call():
    gold = "20 * 3 - 15 - 25"
    assert whole_expression_call("20*3-15-25", gold)
    assert whole_expression_call("(20 * 3) - 15 - 25", gold)
    assert not whole_expression_call("60 - 15", gold)          # one step of the work
    assert not whole_expression_call("20 * 3 - 15", gold)      # misses the 25
    assert not whole_expression_call("16 - 3", "16 - 3")       # single-operation gold expressions never count


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([0.2, 0.9]) == pytest.approx([0.4, 0.9])
    assert holm([]) == []


def test_dropped_term_values_read_literals_exactly():
    values = dropped_term_values("9007199254740993.0 - 9007199254740992 + 1")
    assert Fraction(1) in values and Fraction(9007199254740994) in values  # through a float: 0 and ...992
