from solution import LRUCache


def test_basic_flow():
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)          # evicts key 2
    assert cache.get(2) == -1
    cache.put(4, 4)          # evicts key 1
    assert cache.get(1) == -1
    assert cache.get(3) == 3
    assert cache.get(4) == 4


def test_get_refreshes_recency():
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(2) == 2  # key 2 becomes most recent
    cache.put(3, 3)           # evicts key 1, not key 2
    assert cache.get(1) == -1
    assert cache.get(2) == 2


def test_put_update_refreshes_recency():
    cache = LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    cache.put(1, 10)          # update keeps key 1 recent AND new value
    cache.put(3, 3)           # evicts key 2
    assert cache.get(1) == 10
    assert cache.get(2) == -1


def test_single_capacity():
    cache = LRUCache(1)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == -1
    assert cache.get(2) == 2
