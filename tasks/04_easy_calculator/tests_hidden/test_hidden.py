import pytest

from solution import calculate


def test_simple():
    assert calculate("1+2") == 3.0
    assert calculate("5-2") == 3.0


def test_precedence():
    assert calculate("2+3*4") == 14.0
    assert calculate("(2+3)*4") == 20.0


def test_division_and_floats():
    assert calculate("10/4") == 2.5
    assert calculate("2.5*2") == 5.0


def test_unary_minus():
    assert calculate("-3+5") == 2.0
    assert calculate("-(2+3)") == -5.0
