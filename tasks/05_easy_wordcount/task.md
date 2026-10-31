## Word count (easy)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import word_count
```

### What to implement
`word_count(text: str) -> int` returns how many whitespace-separated words
the text contains. Any run of one or more spaces, tabs or newlines counts
as one separator; leading and trailing whitespace does not create words.

### Examples
word_count("hello world") == 2
word_count("  a  b  ") == 2
word_count("a\nb\tc") == 3
word_count("") == 0
