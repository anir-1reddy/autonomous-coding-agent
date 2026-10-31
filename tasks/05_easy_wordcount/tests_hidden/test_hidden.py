from solution import word_count


def test_basic():
    assert word_count("hello world") == 2
    assert word_count("one") == 1


def test_whitespace_is_a_separator():
    assert word_count("  a  b  ") == 2
    assert word_count("a\nb\tc") == 3


def test_empty():
    assert word_count("") == 0
    assert word_count("   ") == 0
