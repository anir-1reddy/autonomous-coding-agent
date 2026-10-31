## Simple tokenizer (medium)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import tokenize
```

### What to implement
`tokenize(text: str) -> list[str]` splits text into tokens:

- A word is a maximal run of ASCII letters and/or digits and is kept
  EXACTLY as written (no lowercasing).
- Every punctuation or symbol character that is not a space is its own
  single-character token.
- Whitespace only separates other tokens and never appears in the output.
- The empty string yields an empty list.

### Examples
tokenize("Hello, world!") == ["Hello", ",", "world", "!"]
tokenize("x=1+2;") == ["x", "=", "1", "+", "2", ";"]
tokenize("") == []
tokenize("abc123def") == ["abc123def"]
