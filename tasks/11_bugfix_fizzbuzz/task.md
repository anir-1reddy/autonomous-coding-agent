## Bug fix: FizzBuzz never says FizzBuzz (bug fix)

### Where your code is
/workspace/solution.py ALREADY EXISTS in the sandbox and CONTAINS A BUG.
Fix the bug in place; do not change the function name. Hidden tests
import:

```python
from solution import fizzbuzz
```

### The reported symptom
For numbers divisible by both 3 and 5 the output never contains
"FizzBuzz": e.g. fizzbuzz(15)[14] returns "Fizz" instead of "FizzBuzz".
Everything else (plain Fizz / Buzz / numbers) looks correct.

### Signature to keep
def fizzbuzz(n: int) -> list[str]
