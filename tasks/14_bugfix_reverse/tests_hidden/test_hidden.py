from solution import reverse_words


def test_basic():
    assert reverse_words("hello world") == "olleh dlrow"
    assert reverse_words("hello") == "olleh"


def test_word_order_kept():
    assert reverse_words("ab cd ef") == "ba dc fe"


def test_edges():
    assert reverse_words("") == ""
    assert reverse_words("a") == "a"
    assert reverse_words("a b c") == "a b c"
