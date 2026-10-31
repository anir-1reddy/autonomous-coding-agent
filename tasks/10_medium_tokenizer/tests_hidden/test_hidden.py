from solution import tokenize


def test_words_and_punctuation():
    assert tokenize("Hello, world!") == ["Hello", ",", "world", "!"]


def test_symbols_between_numbers():
    assert tokenize("x=1+2;") == ["x", "=", "1", "+", "2", ";"]


def test_edges():
    assert tokenize("") == []
    assert tokenize("abc123def") == ["abc123def"]
    assert tokenize("a b") == ["a", "b"]


def test_no_lowercase():
    assert tokenize("Bad, OK.") == ["Bad", ",", "OK", "."]
