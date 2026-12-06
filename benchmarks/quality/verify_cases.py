"""Audit the quality sets: composition, answers, and reference code solutions.

Run: PYTHONPATH=src python3 benchmarks/quality/verify_cases.py
"""
from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

from local_llm.benchmark import _run_code

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "math": 12, "algorithms": 12, "coding": 10,
    "physics": 8, "probability": 5, "complexity": 3,
}
DIFFICULTY = {"easy": 5, "medium": 25, "hard": 20}


def _dijkstra(n, edges, source, target):
    distance = [10**9] * n
    distance[source] = 0
    for _ in range(n - 1):
        for a, b, weight in edges:
            if distance[a] + weight < distance[b]:
                distance[b] = distance[a] + weight
            if distance[b] + weight < distance[a]:
                distance[a] = distance[b] + weight
    return distance[target]


def _components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    return len({find(i) for i in range(n)})


def _knapsack_brute(items, capacity):
    best = 0
    for mask in range(1 << len(items)):
        weight = sum(items[i][0] for i in range(len(items)) if mask >> i & 1)
        value = sum(items[i][1] for i in range(len(items)) if mask >> i & 1)
        if weight <= capacity:
            best = max(best, value)
    return best


def _tsp_brute(matrix):
    n = len(matrix)
    best = 10**9
    for order in itertools.permutations(range(1, n)):
        route = (0,) + order + (0,)
        best = min(best, sum(matrix[a][b] for a, b in zip(route, route[1:])))
    return best


def _max_flow(n, edges, source, sink):
    # Max-flow = min-cut for integral capacities; enumerate cuts.
    best = 10**9
    for mask in range(1 << n):
        if not (mask >> source & 1) or (mask >> sink & 1):
            continue
        cut = sum(c for a, b, c in edges if mask >> a & 1 and not mask >> b & 1)
        best = min(best, cut)
    return best


def _edit(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                              table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return table[-1][-1]


def _weighted_jobs_brute(jobs):
    best = 0
    for mask in range(1 << len(jobs)):
        chosen = [jobs[i] for i in range(len(jobs)) if mask >> i & 1]
        chosen.sort()
        if all(chosen[i][1] <= chosen[i + 1][0] for i in range(len(chosen) - 1)):
            best = max(best, sum(job[2] for job in chosen))
    return best


def _fib_matrix(n, mod):
    def multiply(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(2)) % mod for j in range(2)]
                for i in range(2)]

    result = [[1, 0], [0, 1]]
    base = [[1, 1], [1, 0]]
    while n:
        if n & 1:
            result = multiply(result, base)
        base = multiply(base, base)
        n >>= 1
    return result[0][1]


def _det_permutation(matrix):
    n = len(matrix)
    total = 0
    for permutation in itertools.permutations(range(n)):
        inversions = sum(permutation[i] > permutation[j]
                         for i in range(n) for j in range(i + 1, n))
        product = 1
        for row, column in enumerate(permutation):
            product *= matrix[row][column]
        total += (-1) ** inversions * product
    return total


def _crt_brute(residues, moduli):
    product = math.prod(moduli)
    for value in range(1, product + 1):
        if all(value % m == r for r, m in zip(residues, moduli)):
            return value
    raise AssertionError("no CRT solution")


def _solve_fraction(matrix):
    # Gaussian elimination over Fractions for a 3x3 system.
    from fractions import Fraction
    rows = [[Fraction(value) for value in row] for row in matrix]
    n = len(rows)
    for column in range(n):
        pivot = next(row for row in range(column, n) if rows[row][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [value / divisor for value in rows[column]]
        for row in range(n):
            if row != column:
                factor = rows[row][column]
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column])]
    return [row[-1] for row in rows]


def _check_numeric(case, value, tolerance=1e-9):
    answer = case["answer"]
    assert abs(float(answer) - float(value)) <= tolerance + 1e-9, (
        f"{case['id']}: answer {answer} != reference {value}")


def numeric_checks(cases):
    by_id = {case["id"]: case for case in cases}
    allowed = {
        "easy-average-speed": (120 + 90) / (120 / 80 + 90 / 45),
        "easy-recurrence": 67,
        "modular-exponent": pow(7, 2026, 1000),
        "linear-system": 6,
        "floor-sum": sum(k * k // 7 for k in range(1, 201)),
        "integer-program": max(5 * x + 4 * y for x in range(20) for y in range(20)
                               if 2 * x + 3 * y <= 19 and 3 * x + 2 * y <= 21),
        "crt": _crt_brute([2, 3, 2, 5], [3, 5, 7, 11]),
        "exponent-equation": 2.6,
        "reciprocal-pairs": 7 * 3 * 3,
        "fibonacci-mod": _fib_matrix(2026, 1000000007),
        "factorial-zeros": 20005,
        "tridiagonal-det": _det_permutation([[2, 1, 0, 0], [1, 3, 1, 0],
                                             [0, 1, 4, 1], [0, 0, 1, 5]]),
        "nested-loops": 900,
        "dijkstra": _dijkstra(7, [(0, 1, 4), (0, 2, 2), (1, 3, 5), (2, 1, 1),
                                  (2, 3, 8), (2, 4, 10), (3, 5, 3), (4, 5, 2),
                                  (4, 6, 7), (5, 6, 4)], 0, 6),
        "components": _components(10, [(0, 1), (1, 2), (2, 0), (3, 4), (5, 6),
                                       (6, 7), (7, 8), (8, 5)]),
        "knapsack": _knapsack_brute([(2, 3), (3, 4), (4, 5), (5, 6), (1, 1),
                                     (6, 9), (7, 11), (2, 2), (3, 5), (4, 6)], 15),
        "tsp-7": _tsp_brute([[0, 17, 20, 17, 17, 19, 9], [17, 0, 8, 19, 18, 8, 6],
                             [20, 8, 0, 17, 12, 7, 5], [17, 19, 17, 0, 20, 4, 15],
                             [17, 18, 12, 20, 0, 17, 8], [19, 8, 7, 4, 17, 0, 3],
                             [9, 6, 5, 15, 8, 3, 0]]),
        "interval-scheduling": 4,
        "coin-change": 7,
        "tsp-10": _tsp_brute([[0, 38, 9, 8, 7, 17, 20, 6, 34, 25],
                              [38, 0, 33, 17, 38, 19, 23, 36, 5, 10],
                              [9, 33, 0, 34, 22, 31, 40, 10, 21, 25],
                              [8, 17, 34, 0, 19, 37, 23, 6, 9, 11],
                              [7, 38, 22, 19, 0, 30, 11, 23, 29, 9],
                              [17, 19, 31, 37, 30, 0, 6, 5, 18, 18],
                              [20, 23, 40, 23, 11, 6, 0, 8, 35, 29],
                              [6, 36, 10, 6, 23, 5, 8, 0, 30, 31],
                              [34, 5, 21, 9, 29, 18, 35, 30, 0, 9],
                              [25, 10, 25, 11, 9, 18, 29, 31, 9, 0]]),
        "assignment": 16,
        "max-flow": _max_flow(7, [(0, 1, 10), (0, 2, 8), (1, 3, 5), (1, 4, 4),
                                  (2, 3, 7), (2, 5, 6), (3, 6, 9), (4, 6, 4),
                                  (5, 6, 10)], 0, 6),
        "edit-distance": _edit("kittenalgorithmdesign", "sittingalgorithmanalysis"),
        "weighted-jobs": _weighted_jobs_brute([(1, 3, 5), (2, 5, 6), (4, 6, 5),
                                               (6, 7, 4), (5, 8, 11), (7, 9, 2),
                                               (9, 10, 7), (8, 11, 3)]),
        "projectile-range": 62.5999428422667,
        "damped-oscillator": -0.16691140112064282,
        "circuit-node": 4.347826086956523,
        "inverse-kinematics": -88.20921534067107,
        "arm-dynamics": 0.9,
        "rigid-body-alpha": 2 / 3,
        "elastic-collision": 2.0591260281974,
        "kalman": 0.20063441712926253,
        "bayes-test": 0.08755760368663594,
        "expected-max-dice": 161 / 36,
        "regression-slope": 0.6,
        "markov-stationary": 11 / 29,
        "pca-eigenvalue": 2.25,
        "rsa-encrypt": pow(123456, 65537, 1000003 * 1000033),
        "max-second-max": 2035,
        "predict-output": 35,
        "recurrence-complexity": "Theta(n^2)",
        "dev-average-speed": (150 + 80) / (150 / 75 + 80 / 40),
        "dev-recurrence": 61,
        "dev-modular": pow(3, 2026, 1000),
        "dev-dijkstra": _dijkstra(5, [(0, 1, 2), (0, 2, 5), (1, 2, 1),
                                      (1, 3, 4), (2, 3, 2), (3, 4, 3)], 0, 4),
        "dev-knapsack": _knapsack_brute([(2, 4), (3, 5), (4, 7), (5, 8)], 10),
        "dev-projectile": 20 * 20 * math.sin(math.radians(80)) / 9.81,
        "dev-damped": -0.1734464182561176,
        "dev-bayes": 0.02 * 0.9 / (0.02 * 0.9 + 0.98 * 0.05),
        "dev-complexity": "Theta(n)",
        "dev-rsa": pow(654321, 65537, 1000003 * 1000033),
    }
    for case in cases:
        if case["kind"] == "code":
            continue
        assert case["id"] in allowed, f"no reference check for {case['id']}"
        expected = allowed[case["id"]]
        if isinstance(expected, str):
            assert case["answer"] == expected, case["id"]
        else:
            _check_numeric(case, expected, float(case.get("tolerance", 1e-9)))


REFERENCE = {
    "fibonacci-mod": """def fib_mod(n, mod):
    def pair(k):
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = a * ((2 * b - a) % mod) % mod
        d = (a * a + b * b) % mod
        return (d, (c + d) % mod) if k & 1 else (c, d)
    return pair(n)[0]
""",
    "tsp-7": """def tsp_length(dist):
    n = len(dist)
    inf = 10**9
    dp = [[inf] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1 << n):
        for u in range(n):
            if dp[mask][u] >= inf:
                continue
            for v in range(n):
                if mask >> v & 1:
                    continue
                nm = mask | (1 << v)
                dp[nm][v] = min(dp[nm][v], dp[mask][u] + dist[u][v])
    return min(dp[(1 << n) - 1][u] + dist[u][0] for u in range(n))
""",
    "tsp-10": """def tsp_length(dist):
    n = len(dist)
    inf = 10**9
    dp = [[inf] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1 << n):
        for u in range(n):
            if dp[mask][u] >= inf:
                continue
            for v in range(n):
                if mask >> v & 1:
                    continue
                nm = mask | (1 << v)
                dp[nm][v] = min(dp[nm][v], dp[mask][u] + dist[u][v])
    return min(dp[(1 << n) - 1][u] + dist[u][0] for u in range(n))
""",
    "edit-distance": """def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]
""",
    "rsa-encrypt": """def rsa_encrypt(p, q, e, m):
    return pow(m, e, p * q)
""",
    "dev-fix-sum": """def sum_squares(values):
    return sum(value * value for value in values)
""",
    "dev-count-vowels": """def count_vowels(text):
    return sum(character.lower() in 'aeiou' for character in text)
""",
    "implement-clamp": """def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))
""",
    "merge-intervals": """def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
""",
    "fix-binary-search": """def first_ge(nums, target):
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
    "topological-sort": """from collections import deque

def topological_sort(n, edges):
    graph = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v in edges:
        graph[u].append(v)
        indegree[v] += 1
    queue = deque(i for i in range(n) if indegree[i] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in graph[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return order if len(order) == n else None
""",
    "parse-duration": """import re

def parse_duration(text):
    match = re.fullmatch(r'(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?', text)
    if not match or not any(match.groups()):
        raise ValueError(text)
    hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return hours * 3600 + minutes * 60 + seconds
""",
    "chunk": """def chunk(items, size):
    if size <= 0:
        raise ValueError('size must be positive')
    return [items[index:index + size] for index in range(0, len(items), size)]
""",
    "inventory-transaction": """class Inventory:
    def __init__(self):
        self.stock = {}
    def add(self, sku, qty):
        self.stock[sku] = self.stock.get(sku, 0) + qty
    def take(self, sku, qty):
        if self.stock.get(sku, 0) < qty:
            raise ValueError('insufficient stock')
        self.stock[sku] -= qty

class Order:
    def __init__(self, inventory):
        self.inventory = inventory
        self.items = []
        self.committed = False
    def add_item(self, sku, qty):
        self.add_items([(sku, qty)])
    def add_items(self, lines):
        taken = []
        try:
            for sku, qty in lines:
                self.inventory.take(sku, qty)
                taken.append((sku, qty))
        except ValueError:
            for sku, qty in taken:
                self.inventory.add(sku, qty)
            raise
        self.items.extend(taken)
    def commit(self):
        self.committed = True
        self.items.clear()
    def cancel(self):
        if self.committed:
            return
        for sku, qty in self.items:
            self.inventory.add(sku, qty)
        self.items.clear()
""",
    "async-counter": """import asyncio

class AsyncCounter:
    def __init__(self):
        self.value = 0
        self._lock = asyncio.Lock()
    async def increment(self):
        async with self._lock:
            self.value += 1
    async def get(self):
        return self.value
""",
    "text-buffer": """class TextBuffer:
    def __init__(self, text=''):
        self._text = text
        self._undo = []
        self._redo = []
    def get(self):
        return self._text
    def insert(self, pos, text):
        if pos < 0 or pos > len(self._text):
            raise ValueError('position out of range')
        self._undo.append(self._text)
        self._redo.clear()
        self._text = self._text[:pos] + text + self._text[pos:]
    def delete(self, pos, length):
        if pos < 0 or length < 0 or pos + length > len(self._text):
            raise ValueError('range out of bounds')
        self._undo.append(self._text)
        self._redo.clear()
        self._text = self._text[:pos] + self._text[pos + length:]
    def undo(self):
        if self._undo:
            self._redo.append(self._text)
            self._text = self._undo.pop()
    def redo(self):
        if self._redo:
            self._undo.append(self._text)
            self._text = self._redo.pop()
""",
}


def verify(cases, dev=False):
    assert len(cases) == (12 if dev else 50), len(cases)
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids)), "duplicate ids"
    if not dev:
        assert Counter(case["domain"] for case in cases) == Counter(EXPECTED)
        assert Counter(case["difficulty"] for case in cases) == Counter(DIFFICULTY)
        assert all(case["split"] == "final" for case in cases)
    numeric_checks(cases)
    for case in cases:
        if case["kind"] != "code":
            continue
        assert case["id"] in REFERENCE, case["id"]
        ok, detail, sandbox = _run_code(REFERENCE[case["id"]], case["tests"])
        assert ok, f"{case['id']}: {detail}"
        assert sandbox in ("bwrap", "degraded")
    print(f"{'dev' if dev else 'final'}: {len(cases)} cases verified")


def main():
    final = json.loads((ROOT / "cases.json").read_text())
    dev = json.loads((ROOT / "dev" / "cases.json").read_text())
    verify(final)
    verify(dev, dev=True)


if __name__ == "__main__":
    main()
