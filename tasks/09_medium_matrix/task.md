## Matrix operations (medium)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import transpose, matrix_multiply
```

### What to implement
- `transpose(matrix: list[list[int]]) -> list[list[int]]` returns the
  transpose of a non-empty rectangular matrix.
- `matrix_multiply(a, b)` returns the matrix product a x b using the
  usual nested-list layout. If the inner dimensions do not match
  (len(b) != len(a[0])), raise ValueError.

### Examples
transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
