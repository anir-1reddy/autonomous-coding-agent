## CSV parser (medium)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import parse_csv
```

### What to implement
`parse_csv(text: str) -> list[dict]` parses CSV text held IN MEMORY (the
first line is the header) and returns a list of dictionaries, one per data
row, mapping column name -> value as strings. The text may contain quoted
fields (double quotes), including escaped double quotes inside a quoted
field. An empty string input returns [].

### Examples
parse_csv("name,age\nAda,36\n") == [{"name": "Ada", "age": "36"}]
parse_csv("") == []

 The standard library `csv` and `io` modules may be used.
