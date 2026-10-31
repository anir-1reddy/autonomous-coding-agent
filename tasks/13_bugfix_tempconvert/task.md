## Bug fix: F-to-C conversion is wrong (bug fix)

### Where your code is
/workspace/solution.py ALREADY EXISTS in the sandbox and CONTAINS A BUG.
Fix the bug in place; do not rename the functions. Hidden tests import:

```python
from solution import c_to_f, f_to_c
```

### The reported symptom
c_to_f looks correct. f_to_c converts incorrectly:
f_to_c(212) should be 100.0 but returns about 85.78, and
f_to_c(32) should be 0.0 but returns about -14.22.

### Signatures to keep
def c_to_f(c: float) -> float
def f_to_c(f: float) -> float
