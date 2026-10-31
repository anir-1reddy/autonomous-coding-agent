## LRU cache (medium)

### Where to put your code
Create or overwrite /workspace/solution.py. Hidden tests import:

```python
from solution import LRUCache
```

### What to implement
Class `LRUCache(capacity: int)`:

- `put(key, value)` inserts or updates key.
- `get(key)` returns the value, or -1 if the key is missing.
- When capacity is exceeded by put, the LEAST RECENTLY USED entry is
  evicted. A get() or a put() that updates an existing key counts as use
  of that key and makes it most recently used.
- keys and values are ints; capacity >= 1.

### Examples
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
c.get(1) == 1
c.put(3, 3)   # evicts key 2 (least recently used)
c.get(2) == -1
