## FizzBuzz (easy)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden pytest tests will be
copied into /workspace only at verification time, and they import your
module exactly like this:

```python
from solution import fizzbuzz
```

### What to implement
`fizzbuzz(n: int) -> list[str]` returns the strings for the numbers 1..n,
where multiples of 3 are replaced with "Fizz", multiples of 5 with "Buzz",
and multiples of both with "FizzBuzz". Every other number becomes its
decimal string, e.g. "7". n >= 1.

### Examples
fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]
fizzbuzz(15)[14] == "FizzBuzz"
