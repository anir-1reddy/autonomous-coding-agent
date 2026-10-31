## Bug fix: division loses precision (bug fix)

### Where your code is
/workspace/solution.py ALREADY EXISTS in the sandbox and CONTAINS A BUG.
Fix the bug in place; do not change the function name. Hidden tests
import:

```python
from solution import calculate
```

### The reported symptom
Every division result is an integer: calculate("10/4") returns 2.0
instead of 2.5, calculate("7/2") returns 3.0 instead of 3.5.
Addition, subtraction and multiplication behave correctly.

### Signature to keep
def calculate(expression: str) -> float
