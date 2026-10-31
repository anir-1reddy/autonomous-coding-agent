## Bug fix: whole sentence gets mirrored (bug fix)

### Where your code is
/workspace/solution.py ALREADY EXISTS in the sandbox and CONTAINS A BUG.
Fix the bug in place; do not change the function name. Hidden tests
import:

```python
from solution import reverse_words
```

### The reported symptom
reverse_words("hello world") returns "dlrow olleh" (the whole sentence
was mirrored) but it must return "olleh dlrow": each word reversed,
words in the same order.

### Signature to keep
def reverse_words(sentence: str) -> str
