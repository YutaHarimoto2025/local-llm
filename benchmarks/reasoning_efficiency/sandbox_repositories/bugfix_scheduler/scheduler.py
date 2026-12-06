"""Slot allocation used by the worker pool."""


class PoolFull(RuntimeError):
    pass


def allocate(used: list[int], slots: int) -> int:
    """Return the lowest free slot index in [0, slots)."""
    for index in range(1, slots):
        if index not in used:
            return index
    raise PoolFull("no free slot")
