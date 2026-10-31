## Bug fix: word count overcounts (bug fix)

### Where your code is
/workspace/solution.py ALREADY EXISTS in the sandbox and CONTAINS A BUG.
Fix the bug in place; do not change the function name. Hidden tests
import:

```python
from solution import word_count
```

### The reported symptom
word_count overcounts: runs of spaces are counted as words.
word_count("a  b") returns 3 instead of 2, word_count("  x  ") returns
6 instead of 1, and word_count("") returns 1 instead of 0.

### Signature to keep
def word_count(text: str) -> int
