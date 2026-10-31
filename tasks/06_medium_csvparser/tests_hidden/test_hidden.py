from solution import parse_csv


def test_basic():
    rows = parse_csv("name,age\nAda,36\n")
    assert rows == [{"name": "Ada", "age": "36"}]


def test_empty_value_and_multiple_rows():
    rows = parse_csv("name,age\nAda,\nBob,2\n")
    assert rows[0]["age"] == ""
    assert rows[1] == {"name": "Bob", "age": "2"}


def test_quoted_fields():
    rows = parse_csv('name,note\n"Smith, John","met ""twice"" \u00e5"\n')
    assert rows[0]["name"] == "Smith, John"
    assert rows[0]["note"] == 'met "twice" \u00e5'


def test_empty_input():
    assert parse_csv("") == []
