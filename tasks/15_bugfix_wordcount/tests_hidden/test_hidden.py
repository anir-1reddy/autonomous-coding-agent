from solution import word_count


def test_double_space_is_one_separator():
    assert word_count("a  b") == 2


def test_leading_trailing_whitespace():
    assert word_count("  x  ") == 1


def test_empty():
    assert word_count("") == 0
    assert word_count("   ") == 0


def test_normal_text():
    assert word_count("one two three") == 3
    assert word_count("a\nb\tc") == 3
