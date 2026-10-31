import pytest

from solution import transpose, matrix_multiply


def test_transpose():
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert transpose([[7]]) == [[7]]


def test_multiply_square():
    assert matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]


def test_multiply_rectangular():
    a = [[1, 2, 3], [4, 5, 6]]           # 2x3
    b = [[7, 8], [9, 10], [11, 12]]      # 3x2
    assert matrix_multiply(a, b) == [[58, 64], [139, 154]]


def test_dimension_mismatch():
    with pytest.raises(ValueError):
        matrix_multiply([[1, 2]], [[1, 2]])
