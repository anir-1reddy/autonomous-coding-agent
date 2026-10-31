## Temperature conversion (easy)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import c_to_f, f_to_c
```

### What to implement
Two conversion functions between Celsius and Fahrenheit:

- `c_to_f(c: float) -> float`  (degrees Celsius to Fahrenheit)
- `f_to_c(f: float) -> float`  (degrees Fahrenheit to Celsius)

Use the exact standard formulas. Do NOT round.

### Examples
c_to_f(0) == 32.0
c_to_f(100) == 212.0
f_to_c(32) == 0.0
f_to_c(212) == 100.0
c_to_f(-40) == -40.0
