# scheduler

Worker pool slot allocation. `allocate(used, slots)` returns the lowest free
slot index in `[0, slots)` and raises `PoolFull` when every slot is used.

Run tests with `python3 -m pytest -q`.
