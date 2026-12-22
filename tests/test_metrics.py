import pytest

from rorc.metrics import bootstrap_ci, paired_diff_ci


def test_bootstrap_ci_brackets_mean():
    scores = [1] * 30 + [0] * 70
    mean, lo, hi = bootstrap_ci(scores)
    assert mean == pytest.approx(0.3)
    assert lo < 0.3 < hi
    assert 0.18 < lo and hi < 0.42  # about +/- 9 points for n = 100


def test_constant_scores_have_zero_width():
    assert bootstrap_ci([1, 1, 1]) == (1.0, 1.0, 1.0)


def test_paired_diff():
    a = [1, 1, 1, 0] * 25
    b = [1, 0, 1, 0] * 25
    d, lo, hi = paired_diff_ci(a, b)
    assert d == pytest.approx(0.25)
    assert lo > 0


def test_paired_diff_needs_same_length():
    with pytest.raises(ValueError):
        paired_diff_ci([1, 0], [1])
