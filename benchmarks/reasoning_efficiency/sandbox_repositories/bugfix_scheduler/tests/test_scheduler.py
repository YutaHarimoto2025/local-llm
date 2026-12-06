from scheduler import PoolFull, allocate


def test_first_slot_is_zero():
    assert allocate([], 4) == 0


def test_next_free_slot():
    assert allocate([0], 4) == 1
    assert allocate([0, 2], 4) == 1


def test_full_pool_raises():
    try:
        allocate([0, 1, 2, 3], 4)
    except PoolFull:
        return
    raise AssertionError("expected PoolFull")
