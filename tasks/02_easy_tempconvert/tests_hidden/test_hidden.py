import pytest

from solution import c_to_f, f_to_c


def test_boiling_freezing():
    assert c_to_f(0) == 32.0
    assert c_to_f(100) == 212.0
    assert f_to_c(32) == 0.0
    assert f_to_c(212) == 100.0


def test_minus_40():
    assert c_to_f(-40) == -40.0
    assert f_to_c(-40) == -40.0


def test_body_temperature():
    assert c_to_f(37) == pytest.approx(98.6)


def test_roundtrip():
    for c in (0.0, 3.7, -12.25, 1234.5):
        assert f_to_c(c_to_f(c)) == pytest.approx(c)
