import pytest

from solution import calculate


def test_precision():
    assert calculate("10/4") == 2.5
    assert calculate("7/2") == 3.5


def test_exact_divisions_still_work():
    assert calculate("9/3") == 3.0
    assert calculate("2*4/2") == 4.0


def test_other_operators_untouched():
    assert calculate("1+2") == 3.0
    assert calculate("2+3*4") == 14.0
    assert calculate("(2+3)*4") == 20.0


def test_fraction():
    assert calculate("1/3") == pytest.approx(0.333333333, abs=1e-6)
