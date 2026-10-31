## Reverse words in place (easy)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import reverse_words
```

### What to implement
`reverse_words(sentence: str) -> str` reverses the characters of EACH word
while keeping the word order and single spaces unchanged.

### Examples
reverse_words("hello world") == "olleh dlrow"
reverse_words("hello") == "olleh"
reverse_words("") == ""
reverse_words("a b c") == "a b c"

Words are separated by single spaces; there are never double spaces in the
test inputs.
