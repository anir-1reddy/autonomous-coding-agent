## Arithmetic calculator (easy)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import calculate
```

### What to implement
`calculate(expression: str) -> float` evaluates an arithmetic expression
string and returns the result as a float. Supported: integers and decimal
numbers, the operators + - * /, parentheses, and unary minus.
Standard operator precedence applies.

### Examples
calculate("1+2") == 3.0
calculate("2+3*4") == 14.0
calculate("(2+3)*4") == 20.0
calculate("10/4") == 2.5
calculate("-3+5") == 2.0

 Division by zero never appears in the tests.
