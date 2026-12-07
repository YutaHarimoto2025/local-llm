"""Build the fixed 50-question quality set and the separate development set.

The JSON files are the artifacts. This script recomputes every answer from a
reference calculation so the answers cannot drift from the prompt data.
Run: python3 benchmarks/quality/build_cases.py
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "1.1"


def _case(id: str, domain: str, difficulty: str, prompt: str, answer, **extra):
    case = {
        "id": id,
        "domain": domain,
        "difficulty": difficulty,
        "split": "final",
        "kind": "numeric",
        "answer": answer,
        "prompt": prompt,
        **extra,
    }
    return case


def _dijkstra(n: int, edges, source: int, target: int) -> int:
    graph: dict[int, list[tuple[int, int]]] = {index: [] for index in range(n)}
    for a, b, weight in edges:
        graph[a].append((b, weight))
        graph[b].append((a, weight))
    distance = [10**9] * n
    distance[source] = 0
    queue = [(0, source)]
    while queue:
        current, node = __import__("heapq").heappop(queue)
        if current != distance[node]:
            continue
        for neighbour, weight in graph[node]:
            candidate = current + weight
            if candidate < distance[neighbour]:
                distance[neighbour] = candidate
                __import__("heapq").heappush(queue, (candidate, neighbour))
    return distance[target]


def _knapsack(items, capacity: int) -> int:
    best = [0] * (capacity + 1)
    for weight, value in items:
        for room in range(capacity, weight - 1, -1):
            best[room] = max(best[room], best[room - weight] + value)
    return best[capacity]


def _tsp(matrix) -> int:
    n = len(matrix)
    full = 1 << n
    infinity = 10**9
    dp = [[infinity] * n for _ in range(full)]
    dp[1][0] = 0
    for mask in range(full):
        for node in range(n):
            if dp[mask][node] >= infinity:
                continue
            for nxt in range(n):
                if mask >> nxt & 1:
                    continue
                candidate = dp[mask][node] + matrix[node][nxt]
                if candidate < dp[mask | 1 << nxt][nxt]:
                    dp[mask | 1 << nxt][nxt] = candidate
    return min(dp[full - 1][node] + matrix[node][0] for node in range(n))


def _assignment(cost) -> int:
    n = len(cost)
    return min(
        sum(cost[row][column] for row, column in enumerate(permutation))
        for permutation in itertools.permutations(range(n))
    )


def _max_flow(capacity, source: int, sink: int) -> int:
    n = len(capacity)
    graph = [row[:] for row in capacity]

    def reachable() -> list[int] | None:
        parent = [-1] * n
        parent[source] = source
        queue = [source]
        while queue:
            node = queue.pop(0)
            for nxt in range(n):
                if parent[nxt] < 0 and graph[node][nxt] > 0:
                    parent[nxt] = node
                    queue.append(nxt)
        if parent[sink] < 0:
            return None
        path = [sink]
        while path[-1] != source:
            path.append(parent[path[-1]])
        return list(reversed(path))

    total = 0
    while (path := reachable()) is not None:
        push = min(graph[a][b] for a, b in zip(path, path[1:]))
        for a, b in zip(path, path[1:]):
            graph[a][b] -= push
            graph[b][a] += push
        total += push
    return total


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def _weighted_jobs(jobs) -> int:
    ordered = sorted(jobs, key=lambda item: item[1])
    count = len(ordered)
    previous = [0] * count
    for index in range(count):
        for earlier in range(index - 1, -1, -1):
            if ordered[earlier][1] <= ordered[index][0]:
                previous[index] = earlier + 1
                break
    best = [0] * (count + 1)
    for index in range(1, count + 1):
        best[index] = max(best[index - 1],
                          ordered[index - 1][2] + best[previous[index - 1]])
    return best[count]


def _fibonacci_mod(index: int, mod: int) -> int:
    def pair(k: int) -> tuple[int, int]:
        if k == 0:
            return 0, 1
        a, b = pair(k >> 1)
        c = a * ((2 * b - a) % mod) % mod
        d = (a * a + b * b) % mod
        return (d, (c + d) % mod) if k & 1 else (c, d)

    return pair(index)[0]


def _trailing_zeros(n: int) -> int:
    total, power = 0, 5
    while power <= n:
        total += n // power
        power *= 5
    return total


def _smallest_factorial_with_zeros(target: int) -> int:
    low, high = 1, target * 5
    while low < high:
        middle = (low + high) // 2
        if _trailing_zeros(middle) >= target:
            high = middle
        else:
            low = middle + 1
    return low


def _crt(residues, moduli) -> int:
    product = 1
    for modulus in moduli:
        product *= modulus
    total = 0
    for residue, modulus in zip(residues, moduli):
        partial = product // modulus
        total += residue * partial * pow(partial, -1, modulus)
    return total % product


def _tridiagonal_determinant(diagonal, off_diagonal) -> int:
    values = [diagonal[0]]
    if len(diagonal) > 1:
        values.append(diagonal[0] * diagonal[1] - off_diagonal[0] ** 2)
    for index in range(2, len(diagonal)):
        values.append(diagonal[index] * values[-1]
                      - off_diagonal[index - 1] ** 2 * values[-2])
    return values[-1]


def _projectile_range(speed: float, angle_deg: float, height: float, g: float) -> float:
    angle = math.radians(angle_deg)
    a = -0.5 * g
    b = speed * math.sin(angle)
    c = height
    root = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return speed * math.cos(angle) * root


def _damped_position(m: float, c: float, k: float, x0: float, v0: float, t: float) -> float:
    alpha = c / (2 * m)
    omega0 = math.sqrt(k / m)
    omega = math.sqrt(omega0 * omega0 - alpha * alpha)
    a = x0
    b = (v0 + alpha * x0) / omega
    return math.exp(-alpha * t) * (a * math.cos(omega * t) + b * math.sin(omega * t))


def _node_voltage(source: float, r1: float, r2: float, r3: float, r4: float) -> tuple[float, float]:
    # Node A and B; solve the 2x2 conductance system without numpy.
    g11 = 1 / r1 + 1 / r2 + 1 / r3
    g12 = -1 / r3
    g22 = 1 / r3 + 1 / r4
    rhs1 = source / r1
    determinant = g11 * g22 - g12 * g12
    va = (rhs1 * g22) / determinant
    vb = (g11 * 0 - g12 * rhs1) / determinant
    return va, vb


def _inverse_kinematics(l1: float, l2: float, x: float, y: float) -> tuple[float, float]:
    cosine = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    sine = -math.sqrt(max(0.0, 1 - cosine * cosine))
    theta2 = math.atan2(sine, cosine)
    theta1 = math.atan2(y, x) - math.atan2(l2 * sine, l1 + l2 * cosine)
    return math.degrees(theta1), math.degrees(theta2)


def _linear_solve2(a, b) -> tuple[float, float]:
    determinant = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    return ((b[0] * a[1][1] - a[0][1] * b[1]) / determinant,
            (a[0][0] * b[1] - b[0] * a[1][0]) / determinant)


def _cross(left, right):
    return (left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0])


def _stationary(matrix):
    # Power iteration on the transpose converges for this positive matrix.
    vector = [1 / len(matrix)] * len(matrix)
    for _ in range(10000):
        nxt = [sum(matrix[row][column] * vector[row] for row in range(len(matrix)))
               for column in range(len(matrix))]
        total = sum(nxt)
        vector = [value / total for value in nxt]
    return vector


def _pca_largest(points):
    n = len(points)
    mean_x = sum(point[0] for point in points) / n
    mean_y = sum(point[1] for point in points) / n
    cxx = sum((point[0] - mean_x) ** 2 for point in points) / n
    cyy = sum((point[1] - mean_y) ** 2 for point in points) / n
    cxy = sum((point[0] - mean_x) * (point[1] - mean_y) for point in points) / n
    middle = (cxx + cyy) / 2
    spread = math.sqrt(((cxx - cyy) / 2) ** 2 + cxy * cxy)
    return middle + spread


def final_cases():
    cases = []

    # --- mathematics (12: 2 easy, 6 medium, 4 hard) -------------------
    cases.append(_case(
        "easy-average-speed", "math", "easy",
        "A train travels 120 km at 80 km/h, then 90 km at 45 km/h. "
        "What is the average speed in km/h? End with ANSWER: <number>.", 60))
    cases.append(_case(
        "easy-recurrence", "math", "easy",
        "A sequence has a1=2 and a(n+1)=3*a(n)+1. What is a4? "
        "End with ANSWER: <number>.", 67))
    cases.append(_case(
        "modular-exponent", "math", "medium",
        "Compute 7^2026 mod 1000. End with ANSWER: <number>.", pow(7, 2026, 1000)))
    cases.append(_case(
        "linear-system", "math", "medium",
        "Solve the system 2x+3y-z=12, 4x-y+2z=7, -x+2y+3z=7. "
        "Give x+y+z. End with ANSWER: <number>.", 6))
    cases.append(_case(
        "floor-sum", "math", "medium",
        "Compute sum_{k=1}^{200} floor(k^2/7). End with ANSWER: <number>.",
        sum(k * k // 7 for k in range(1, 201))))
    cases.append(_case(
        "integer-program", "math", "medium",
        "Maximize 5x+4y over nonnegative integers x,y subject to "
        "2x+3y <= 19 and 3x+2y <= 21. Give the maximum value. "
        "End with ANSWER: <number>.",
        max(5 * x + 4 * y for x in range(20) for y in range(20)
            if 2 * x + 3 * y <= 19 and 3 * x + 2 * y <= 21)))
    cases.append(_case(
        "crt", "math", "medium",
        "Find the smallest positive integer n with n = 2 (mod 3), n = 3 (mod 5), "
        "n = 2 (mod 7), and n = 5 (mod 11). End with ANSWER: <number>.",
        _crt([2, 3, 2, 5], [3, 5, 7, 11])))
    cases.append(_case(
        "exponent-equation", "math", "medium",
        "Find the real x satisfying 4^x * 8^(x-1) = 2^10. "
        "End with ANSWER: <number>.", 2.6, tolerance=1e-9))
    cases.append(_case(
        "reciprocal-pairs", "math", "hard",
        "Count ordered pairs (x,y) of positive integers satisfying "
        "1/x + 1/y = 1/2024. End with ANSWER: <number>.",
        2 * sum(1 for x in range(2025, 4049) if (x * 2024) % (x - 2024) == 0) - 1))
    cases.append(_case(
        "fibonacci-mod", "math", "hard",
        "Write a Python function fib_mod(n, mod) that returns F_n modulo mod, "
        "where F_1=1, F_2=1, and F_n=F_(n-1)+F_(n-2). It must handle n up to "
        "1,000,000. Output only code, no markdown fences.", None,
        kind="code", entry="fib_mod",
        tests="""assert fib_mod(1, 1000) == 1
assert fib_mod(2, 1000) == 1
assert fib_mod(10, 1000) == 55
assert fib_mod(2026, 1000000007) == 545793858
assert fib_mod(1000000, 97) == 21"""))
    cases.append(_case(
        "factorial-zeros", "math", "hard",
        "Find the smallest positive integer n such that n! has at least 5000 "
        "trailing zeros. End with ANSWER: <number>.",
        _smallest_factorial_with_zeros(5000)))
    cases.append(_case(
        "tridiagonal-det", "math", "hard",
        "Compute the determinant of the 4x4 matrix "
        "[[2,1,0,0],[1,3,1,0],[0,1,4,1],[0,0,1,5]]. "
        "End with ANSWER: <number>.",
        _tridiagonal_determinant([2, 3, 4, 5], [1, 1, 1])))

    # --- algorithms (12: 1 easy, 6 medium, 5 hard) --------------------
    cases.append(_case(
        "nested-loops", "algorithms", "easy",
        "A nested loop runs for i in range(30): for j in range(30). "
        "How many times is the inner loop body executed? "
        "End with ANSWER: <number>.", 900))
    dijkstra_edges = [(0, 1, 4), (0, 2, 2), (1, 3, 5), (2, 1, 1), (2, 3, 8),
                      (2, 4, 10), (3, 5, 3), (4, 5, 2), (4, 6, 7), (5, 6, 4)]
    cases.append(_case(
        "dijkstra", "algorithms", "medium",
        "An undirected weighted graph has nodes 0..6 and edges (u,v,w): "
        + ", ".join(f"({a},{b},{w})" for a, b, w in dijkstra_edges)
        + ". Find the shortest path distance from node 0 to node 6. "
        "End with ANSWER: <number>.", _dijkstra(7, dijkstra_edges, 0, 6)))
    component_edges = [(0, 1), (1, 2), (2, 0), (3, 4), (5, 6), (6, 7), (7, 8), (8, 5)]
    cases.append(_case(
        "components", "algorithms", "medium",
        "An undirected graph has nodes 0..9 and edges "
        + ", ".join(f"({a},{b})" for a, b in component_edges)
        + ". How many connected components does it have? "
        "End with ANSWER: <number>.", 4))
    knapsack_items = [(2, 3), (3, 4), (4, 5), (5, 6), (1, 1),
                      (6, 9), (7, 11), (2, 2), (3, 5), (4, 6)]
    cases.append(_case(
        "knapsack", "algorithms", "medium",
        "0/1 knapsack with capacity 15 and items (weight,value): "
        + ", ".join(f"({w},{v})" for w, v in knapsack_items)
        + ". Give the maximum total value. End with ANSWER: <number>.",
        _knapsack(knapsack_items, 15)))
    matrix7 = [[0, 17, 20, 17, 17, 19, 9], [17, 0, 8, 19, 18, 8, 6],
               [20, 8, 0, 17, 12, 7, 5], [17, 19, 17, 0, 20, 4, 15],
               [17, 18, 12, 20, 0, 17, 8], [19, 8, 7, 4, 17, 0, 3],
               [9, 6, 5, 15, 8, 3, 0]]
    cases.append(_case(
        "tsp-7", "algorithms", "medium",
        "Write a Python function tsp_length(dist) that returns the minimum tour "
        "length starting and ending at city 0 and visiting every city exactly "
        "once. dist is a symmetric integer matrix. Output only code, no markdown "
        "fences.", None, kind="code", entry="tsp_length",
        tests="m7 = " + json.dumps(matrix7) + """
assert tsp_length(m7) == 66
assert tsp_length([[0,2,9,10],[2,0,6,4],[9,6,0,8],[10,4,8,0]]) == 23
assert tsp_length([[0,1],[1,0]]) == 2"""))
    intervals = [(1, 4), (2, 5), (5, 7), (6, 9), (8, 10), (9, 11), (11, 13), (3, 8)]
    cases.append(_case(
        "interval-scheduling", "algorithms", "medium",
        "For half-open intervals [start,end): "
        + ", ".join(f"[{a},{b})" for a, b in intervals)
        + ", what is the maximum number of pairwise non-overlapping intervals? "
        "End with ANSWER: <number>.", 4))
    coins = [1, 3, 4, 7, 11, 17]
    amount = 97
    coin_best = [0] + [10**9] * amount
    for value in range(1, amount + 1):
        coin_best[value] = min(coin_best[value - coin] + 1
                               for coin in coins if coin <= value)
    cases.append(_case(
        "coin-change", "algorithms", "medium",
        "Coin denominations are 1, 3, 4, 7, 11, and 17. What is the minimum "
        "number of coins needed to make 97? End with ANSWER: <number>.",
        coin_best[amount]))
    matrix10 = [[0, 38, 9, 8, 7, 17, 20, 6, 34, 25],
                [38, 0, 33, 17, 38, 19, 23, 36, 5, 10],
                [9, 33, 0, 34, 22, 31, 40, 10, 21, 25],
                [8, 17, 34, 0, 19, 37, 23, 6, 9, 11],
                [7, 38, 22, 19, 0, 30, 11, 23, 29, 9],
                [17, 19, 31, 37, 30, 0, 6, 5, 18, 18],
                [20, 23, 40, 23, 11, 6, 0, 8, 35, 29],
                [6, 36, 10, 6, 23, 5, 8, 0, 30, 31],
                [34, 5, 21, 9, 29, 18, 35, 30, 0, 9],
                [25, 10, 25, 11, 9, 18, 29, 31, 9, 0]]
    cases.append(_case(
        "tsp-10", "algorithms", "hard",
        "Write a Python function tsp_length(dist) that returns the minimum tour "
        "length starting and ending at city 0 and visiting every city exactly "
        "once. dist is a symmetric integer matrix with at most 12 cities. Output "
        "only code, no markdown fences.", None, kind="code", entry="tsp_length",
        tests="m10 = " + json.dumps(matrix10) + """
assert tsp_length(m10) == 82
assert tsp_length([[0,3,4,2,7],[3,0,4,6,3],[4,4,0,5,8],[2,6,5,0,6],[7,3,8,6,0]]) == 19"""))
    assignment_cost = [[9, 2, 7, 8, 6, 9], [6, 4, 3, 7, 8, 5],
                       [5, 8, 1, 8, 9, 3], [7, 6, 9, 4, 2, 8],
                       [8, 5, 4, 3, 6, 7], [3, 7, 8, 6, 5, 4]]
    cases.append(_case(
        "assignment", "algorithms", "hard",
        "Assign workers 0..5 to distinct tasks 0..5. The cost of worker i doing "
        "task j is row i of " + json.dumps(assignment_cost)
        + ". Give the minimum total cost. End with ANSWER: <number>.",
        _assignment(assignment_cost)))
    flow_edges = [(0, 1, 10), (0, 2, 8), (1, 3, 5), (1, 4, 4), (2, 3, 7),
                  (2, 5, 6), (3, 6, 9), (4, 6, 4), (5, 6, 10)]
    flow_capacity = [[0] * 7 for _ in range(7)]
    for a, b, capacity in flow_edges:
        flow_capacity[a][b] += capacity
    cases.append(_case(
        "max-flow", "algorithms", "hard",
        "A directed flow network has nodes 0..6, source 0, sink 6, and edges "
        "(u,v,capacity): " + ", ".join(f"({a},{b},{c})" for a, b, c in flow_edges)
        + ". Give the maximum flow value. End with ANSWER: <number>.",
        _max_flow(flow_capacity, 0, 6)))
    left, right = "kittenalgorithmdesign", "sittingalgorithmanalysis"
    cases.append(_case(
        "edit-distance", "algorithms", "hard",
        "Write a Python function edit_distance(a, b) that returns the Levenshtein "
        "distance with unit insertion, deletion, and substitution costs. Output "
        "only code, no markdown fences.", None, kind="code", entry="edit_distance",
        tests=f"""assert edit_distance("{left}", "{right}") == {_edit_distance(left, right)}
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("", "abc") == 3
assert edit_distance("same", "same") == 0"""))
    jobs = [(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4),
            (5, 8, 11), (7, 9, 2), (9, 10, 7), (8, 11, 3)]
    cases.append(_case(
        "weighted-jobs", "algorithms", "hard",
        "Jobs are (start,end,profit): "
        + ", ".join(f"({a},{b},{p})" for a, b, p in jobs)
        + ". Choose non-overlapping jobs (a job may start when another ends) to "
        "maximize total profit. End with ANSWER: <number>.", _weighted_jobs(jobs)))

    # --- coding (10: 2 easy, 5 medium, 3 hard) ------------------------
    cases.append(_case(
        "predict-output", "coding", "easy",
        "What is the output of this Python code? Print only the number.\n\n"
        "total = 0\nfor i in range(1, 6):\n    if i % 2 == 0:\n        continue\n"
        "    total += i * i\nprint(total)",
        35, kind="text", expect_all=["35"]))
    cases.append(_case(
        "implement-clamp", "coding", "easy",
        "Write a Python function clamp(value, low, high) that returns value limited "
        "to [low, high]. Use type hints. Output only code, no markdown fences.",
        None, kind="code", entry="clamp",
        tests="assert clamp(5, 1, 10) == 5\nassert clamp(-3, 0, 10) == 0\n"
              "assert clamp(99, 0, 10) == 10"))
    cases.append(_case(
        "merge-intervals", "coding", "medium",
        "Write a Python function merge_intervals(intervals) that takes a list of "
        "(start, end) integer tuples and returns a sorted list of merged "
        "overlapping or touching intervals. Do not mutate the input. "
        "Output only code, no markdown fences.", None, kind="code",
        entry="merge_intervals",
        tests="case = [(1,3),(2,6),(8,10),(15,18)]\n"
              "assert merge_intervals(case) == [(1,6),(8,10),(15,18)]\n"
              "assert case == [(1,3),(2,6),(8,10),(15,18)]\n"
              "assert merge_intervals([]) == []\n"
              "assert merge_intervals([(1,4),(4,5)]) == [(1,5)]\n"
              "assert merge_intervals([(5,6),(1,2)]) == [(1,2),(5,6)]\n"
              "assert merge_intervals([(1,10),(2,3)]) == [(1,10)]"))
    cases.append(_case(
        "fix-binary-search", "coding", "medium",
        "Fix this Python function so it returns the first index i with "
        "nums[i] >= target, or len(nums) if there is none. Output only the "
        "corrected code, no markdown fences.\n\n"
        "def first_ge(nums, target):\n"
        "    lo, hi = 0, len(nums)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] < target:\n"
        "            hi = mid\n"
        "        else:\n"
        "            lo = mid + 1\n"
        "    return lo\n", None, kind="code", entry="first_ge",
        tests="assert first_ge([1,3,3,5,8], 3) == 1\n"
              "assert first_ge([1,2], 3) == 2\n"
              "assert first_ge([], 1) == 0\n"
              "assert first_ge([5,5,5], 5) == 0\n"
              "assert first_ge([1,2,3], 2) == 1"))
    cases.append(_case(
        "topological-sort", "coding", "medium",
        "Write a Python function topological_sort(n, edges) where edges is a list "
        "of (u, v) meaning u must come before v. Return a list containing every "
        "node 0..n-1 in a valid order, or None if the graph has a cycle. "
        "Output only code, no markdown fences.", None, kind="code",
        entry="topological_sort",
        tests="def valid(n, edges, order):\n"
              "    if order is None or sorted(order) != list(range(n)):\n"
              "        return False\n"
              "    pos = {node: i for i, node in enumerate(order)}\n"
              "    return all(pos[u] < pos[v] for u, v in edges)\n"
              "e = [(0,1),(1,2),(0,2),(3,2)]\n"
              "assert valid(4, e, topological_sort(4, e))\n"
              "assert topological_sort(1, []) == [0]\n"
              "assert topological_sort(3, [(0,1),(1,2),(2,0)]) is None\n"
              "assert valid(4, [], topological_sort(4, []))"))
    cases.append(_case(
        "parse-duration", "coding", "medium",
        "Write a Python function parse_duration(text) that parses strings such as "
        "'1h30m', '45s', '2h', '90m', and '1h2m3s' into seconds. Hours, minutes, "
        "and seconds must appear in that order; at least one part is required. "
        "Raise ValueError for any invalid input. Output only code, no markdown "
        "fences.", None, kind="code", entry="parse_duration",
        tests="assert parse_duration('1h30m') == 5400\n"
              "assert parse_duration('45s') == 45\n"
              "assert parse_duration('2h') == 7200\n"
              "assert parse_duration('90m') == 5400\n"
              "assert parse_duration('1h2m3s') == 3723\n"
              "for bad in ('', '1h30', 'abc', '30m1h', '1s2m'):\n"
              "    try:\n        parse_duration(bad)\n    except ValueError:\n"
              "        pass\n    else:\n        raise AssertionError(bad)"))
    cases.append(_case(
        "chunk", "coding", "medium",
        "Write a Python function chunk(items, size) that splits a list into a list "
        "of consecutive sublists of length size, with the last sublist possibly "
        "shorter. Raise ValueError when size <= 0. Output only code, no markdown "
        "fences.", None, kind="code", entry="chunk",
        tests="assert chunk([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\n"
              "assert chunk([], 3) == []\n"
              "assert chunk([1,2], 5) == [[1,2]]\n"
              "try:\n    chunk([1], 0)\nexcept ValueError:\n    pass\n"
              "else:\n    raise AssertionError('size 0')"))
    cases.append(_case(
        "inventory-transaction", "coding", "hard",
        "Fix this code so that (1) cancel() is idempotent, (2) add_items() is "
        "atomic: if any line fails, no stock changes and no items are recorded, "
        "and (3) after commit(), cancel() does nothing. Output only the corrected "
        "code, no markdown fences.\n\n"
        "class Inventory:\n"
        "    def __init__(self):\n"
        "        self.stock = {}\n"
        "    def add(self, sku, qty):\n"
        "        self.stock[sku] = self.stock.get(sku, 0) + qty\n"
        "    def take(self, sku, qty):\n"
        "        if self.stock.get(sku, 0) < qty:\n"
        "            raise ValueError('insufficient stock')\n"
        "        self.stock[sku] -= qty\n\n"
        "class Order:\n"
        "    def __init__(self, inventory):\n"
        "        self.inventory = inventory\n"
        "        self.items = []\n"
        "        self.committed = False\n"
        "    def add_item(self, sku, qty):\n"
        "        self.inventory.take(sku, qty)\n"
        "        self.items.append((sku, qty))\n"
        "    def add_items(self, lines):\n"
        "        for sku, qty in lines:\n"
        "            self.add_item(sku, qty)\n"
        "    def commit(self):\n"
        "        self.committed = True\n"
        "    def cancel(self):\n"
        "        for sku, qty in self.items:\n"
        "            self.inventory.add(sku, qty)\n",
        None, kind="code", entry="Inventory",
        tests="inv = Inventory()\ninv.add('a', 10)\n"
              "o = Order(inv)\no.add_item('a', 3)\no.cancel()\n"
              "assert inv.stock['a'] == 10\n"
              "o.cancel()\nassert inv.stock['a'] == 10\n"
              "inv.add('b', 1)\n"
              "try:\n    o.add_items([('a', 2), ('b', 5)])\n"
              "except ValueError:\n    pass\nelse:\n    raise AssertionError('atomic')\n"
              "assert inv.stock['a'] == 10 and inv.stock['b'] == 1\n"
              "o.add_items([('a', 4), ('b', 1)])\n"
              "assert inv.stock['a'] == 6 and inv.stock['b'] == 0\n"
              "o.commit()\no.cancel()\n"
              "assert inv.stock['a'] == 6 and inv.stock['b'] == 0"))
    cases.append(_case(
        "async-counter", "coding", "hard",
        "Fix this class so concurrent increment() calls never lose an update, "
        "then add an async get() method that returns the current value. Output "
        "only the corrected code, no markdown fences.\n\n"
        "class AsyncCounter:\n"
        "    def __init__(self):\n"
        "        self.value = 0\n"
        "    async def increment(self):\n"
        "        current = self.value\n"
        "        await asyncio.sleep(0)\n"
        "        self.value = current + 1\n",
        None, kind="code", entry="AsyncCounter",
        tests="import asyncio\nasync def main():\n"
              "    c = AsyncCounter()\n"
              "    await asyncio.gather(*(c.increment() for _ in range(200)))\n"
              "    assert await c.get() == 200\n"
              "    assert c.value == 200\n"
              "asyncio.run(main())"))
    cases.append(_case(
        "text-buffer", "coding", "hard",
        "Implement a TextBuffer class. The constructor TextBuffer(initial_text='') "
        "stores the initial text. Provide insert(pos, text), delete(pos, length), "
        "undo(), redo(), and get(). insert and delete raise ValueError for invalid "
        "ranges. undo() restores the previous state; redo() reapplies an undone "
        "edit; a new edit clears the redo history; undo/redo on an empty history "
        "do nothing. Output only code, no markdown fences.",
        None, kind="code", entry="TextBuffer",
        tests="b = TextBuffer('abc')\nassert b.get() == 'abc'\n"
              "b.insert(1, 'XY')\nassert b.get() == 'aXYbc'\n"
              "b.delete(1, 2)\nassert b.get() == 'abc'\n"
              "b.undo()\nassert b.get() == 'aXYbc'\n"
              "b.undo()\nassert b.get() == 'abc'\n"
              "b.redo()\nassert b.get() == 'aXYbc'\n"
              "b.insert(0, 'Z')\nassert b.get() == 'ZaXYbc'\n"
              "b.redo()\nassert b.get() == 'ZaXYbc'\n"
              "try:\n    b.insert(99, 'x')\nexcept ValueError:\n    pass\n"
              "else:\n    raise AssertionError('range')"))

    # --- physics / dynamics / control (8: 4 medium, 4 hard) -----------
    cases.append(_case(
        "projectile-range", "physics", "medium",
        "A projectile is launched from height 2 m with speed 25 m/s at 35 degrees "
        "above horizontal. Ignore air resistance and use g=9.81 m/s^2. Find the "
        "horizontal distance traveled when it hits the ground (y=0), to 3 decimal "
        "places. End with ANSWER: <number>.",
        _projectile_range(25, 35, 2, 9.81), tolerance=0.001))
    cases.append(_case(
        "damped-oscillator", "physics", "medium",
        "A mass-spring-damper has m=2 kg, c=3 N*s/m, k=5 N/m, x(0)=1 m, and "
        "v(0)=0. Find x(2 s) to 4 decimal places. End with ANSWER: <number>.",
        _damped_position(2, 3, 5, 1, 0, 2), tolerance=0.0001))
    voltage_a, voltage_b = _node_voltage(5, 100, 200, 300, 400)
    cases.append(_case(
        "circuit-node", "physics", "medium",
        "A 5 V source connects through R1=100 ohm to node A. Node A connects to "
        "ground through R2=200 ohm and to node B through R3=300 ohm. Node B "
        "connects to ground through R4=400 ohm. Find the current through R4 in mA "
        "to 4 decimal places. End with ANSWER: <number>.",
        voltage_b / 400 * 1000, tolerance=0.0001))
    _, theta2 = _inverse_kinematics(1.0, 0.8, 1.2, 0.5)
    cases.append(_case(
        "inverse-kinematics", "physics", "medium",
        "A planar 2-link arm has L1=1.0 m and L2=0.8 m. The end effector is at "
        "(1.2, 0.5) m. Choose the solution with theta2 in (-180, 0) degrees and "
        "report theta2 in degrees to 3 decimal places. "
        "End with ANSWER: <number>.", theta2, tolerance=0.001))
    _, acceleration2 = _linear_solve2([[2, 1], [1, 1.5]], [3 - 0.4 - 1.2, 2 + 0.2 - 0.6])
    cases.append(_case(
        "arm-dynamics", "physics", "hard",
        "A 2-link arm has M=[[2,1],[1,1.5]], C(q,qd)qd=[0.4,-0.2], g(q)=[1.2,0.6], "
        "and tau=[3,2]. Solve M*qdd + C*qd + g = tau for qdd2. "
        "End with ANSWER: <number>.", acceleration2, tolerance=1e-9))
    inertia = (4, 5, 6)
    omega = (1, 2, 2)
    torque = (2, 0, 6)
    angular_momentum = tuple(inertia[i] * omega[i] for i in range(3))
    gyroscopic = _cross(omega, angular_momentum)
    alpha = tuple((torque[i] - gyroscopic[i]) / inertia[i] for i in range(3))
    cases.append(_case(
        "rigid-body-alpha", "physics", "hard",
        "A rigid body has inertia tensor diag(4,5,6) kg*m^2, angular velocity "
        "omega=(1,2,2) rad/s, and torque tau=(2,0,6) N*m. Compute alpha_z from "
        "I*alpha = tau - omega x (I*omega). End with ANSWER: <number>.",
        alpha[2], tolerance=0.001))
    m1, m2 = 2.0, 3.0
    v1, v2 = (3.0, 1.0), (-1.0, 2.0)
    relative = v1[0] - v2[0]
    v1_after = (v1[0] - 2 * m2 / (m1 + m2) * relative, v1[1])
    cases.append(_case(
        "elastic-collision", "physics", "hard",
        "Puck 1 (m=2 kg, v=(3,1) m/s) and puck 2 (m=3 kg, v=(-1,2) m/s) collide "
        "elastically. The contact normal is the x-axis, so the y components do not "
        "change. Find the speed of puck 1 after the collision to 4 decimal places. "
        "End with ANSWER: <number>.",
        math.hypot(*v1_after), tolerance=0.0001))
    estimate, variance = 0.0, 1.0
    for measurement in (2.0, 3.0, 2.5):
        variance += 0.1
        gain = variance / (variance + 0.5)
        estimate += gain * (measurement - estimate)
        variance *= 1 - gain
    cases.append(_case(
        "kalman", "physics", "hard",
        "A 1D Kalman filter starts with x=0 and P=1, with Q=0.1 and R=0.5. It "
        "processes measurements 2.0, 3.0, 2.5; each step predicts P=P+Q, then "
        "updates. Find the final P to 4 decimal places. "
        "End with ANSWER: <number>.", variance, tolerance=0.0001))

    # --- probability / statistics / ML (5: 3 medium, 2 hard) ----------
    posterior = 0.01 * 0.95 / (0.01 * 0.95 + 0.99 * 0.10)
    cases.append(_case(
        "bayes-test", "probability", "medium",
        "A disease has prevalence 1%. A test has sensitivity 95% and specificity "
        "90%. Given a positive test, find P(disease) to 4 decimal places. "
        "End with ANSWER: <number>.", posterior, tolerance=0.0001))
    cases.append(_case(
        "expected-max-dice", "probability", "medium",
        "Two fair six-sided dice are rolled and you win the larger value. What is "
        "the expected winning to 4 decimal places? End with ANSWER: <number>.",
        sum(max(a, b) for a in range(1, 7) for b in range(1, 7)) / 36,
        tolerance=0.0001))
    points = [(1, 2), (2, 4), (3, 5), (4, 4), (5, 5)]
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sum((x - mean_x) ** 2 for x, _ in points)
    cases.append(_case(
        "regression-slope", "probability", "medium",
        "Find the ordinary least-squares slope for the points (1,2), (2,4), (3,5), "
        "(4,4), (5,5) to 2 decimal places. End with ANSWER: <number>.",
        slope, tolerance=0.005))
    transition = [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]
    stationary = _stationary(transition)
    cases.append(_case(
        "markov-stationary", "probability", "hard",
        "A 3-state Markov chain has transition matrix "
        + json.dumps(transition)
        + " with rows as current states and columns as next states. Find the "
        "stationary probability of state 1 (the second state) to 4 decimal places. "
        "End with ANSWER: <number>.", stationary[1], tolerance=0.0001))
    pca_points = [(1, 1), (2, 3), (3, 2), (4, 4)]
    cases.append(_case(
        "pca-eigenvalue", "probability", "hard",
        "For the points (1,1), (2,3), (3,2), (4,4), compute the population "
        "covariance matrix (divide by n) and report its largest eigenvalue to 2 "
        "decimal places. End with ANSWER: <number>.",
        _pca_largest(pca_points), tolerance=0.005))

    # --- complexity theory / cryptography (3: 1 medium, 2 hard) -------
    cases.append(_case(
        "recurrence-complexity", "complexity", "medium",
        "For n>1, T(n)=2*T(n/2)+n^2, with T(1)=1. Which is the tight bound? "
        "Choose exactly one: Theta(n), Theta(n log n), Theta(n^2), Theta(n^3). "
        "End with ANSWER: <option>.", "Theta(n^2)", kind="choice"))
    p, q, e, message = 1000003, 1000033, 65537, 123456
    modulus = p * q
    cases.append(_case(
        "rsa-encrypt", "complexity", "hard",
        "Write a Python function rsa_encrypt(p, q, e, m) that returns "
        "m^e mod (p*q). Output only code, no markdown fences.", None,
        kind="code", entry="rsa_encrypt",
        tests=f"assert rsa_encrypt({p}, {q}, {e}, {message}) == {pow(message, e, modulus)}\n"
              "assert rsa_encrypt(1009, 1013, 17, 123) == 297673\n"
              "assert rsa_encrypt(61, 53, 17, 65) == 2790"))
    cases.append(_case(
        "max-second-max", "complexity", "hard",
        "Find the minimum number of comparisons needed in the worst case to find "
        "both the maximum and the second maximum of 2026 distinct numbers. "
        "End with ANSWER: <number>.", 2026 + 11 - 2))
    return cases


def dev_cases():
    cases = []

    def dev(id, domain, difficulty, prompt, answer, **extra):
        case = _case(id, domain, difficulty, prompt, answer, **extra)
        case["split"] = "dev"
        return case

    cases.append(dev(
        "dev-average-speed", "math", "easy",
        "A car travels 150 km at 75 km/h, then 80 km at 40 km/h. What is the "
        "average speed in km/h? End with ANSWER: <number>.", 230 / (2 + 2)))
    cases.append(dev(
        "dev-recurrence", "math", "easy",
        "A sequence has a1=1 and a(n+1)=2*a(n)+3. What is a5? "
        "End with ANSWER: <number>.", 61))
    cases.append(dev(
        "dev-modular", "math", "medium",
        "Compute 3^2026 mod 1000. End with ANSWER: <number>.", pow(3, 2026, 1000)))
    cases.append(dev(
        "dev-dijkstra", "algorithms", "medium",
        "An undirected weighted graph has nodes 0..4 and edges "
        "(0,1,2), (0,2,5), (1,2,1), (1,3,4), (2,3,2), (3,4,3). "
        "Find the shortest distance from 0 to 4. End with ANSWER: <number>.",
        _dijkstra(5, [(0, 1, 2), (0, 2, 5), (1, 2, 1), (1, 3, 4),
                      (2, 3, 2), (3, 4, 3)], 0, 4)))
    cases.append(dev(
        "dev-knapsack", "algorithms", "medium",
        "0/1 knapsack with capacity 10 and items (weight,value): "
        "(2,4), (3,5), (4,7), (5,8). Give the maximum total value. "
        "End with ANSWER: <number>.",
        _knapsack([(2, 4), (3, 5), (4, 7), (5, 8)], 10)))
    cases.append(dev(
        "dev-fix-sum", "coding", "medium",
        "Fix this Python function so it returns the sum of squares of a list. "
        "Output only the corrected code, no markdown fences.\n\n"
        "def sum_squares(values):\n    return sum(value for value in values)\n",
        None, kind="code", entry="sum_squares",
        tests="assert sum_squares([1,2,3]) == 14\nassert sum_squares([]) == 0"))
    cases.append(dev(
        "dev-count-vowels", "coding", "medium",
        "Write a Python function count_vowels(text) that returns the number of "
        "vowels (a,e,i,o,u, case-insensitive). Output only code, no markdown "
        "fences.", None, kind="code", entry="count_vowels",
        tests="assert count_vowels('Hello World') == 3\n"
              "assert count_vowels('XYZ') == 0\nassert count_vowels('AEIOU') == 5"))
    cases.append(dev(
        "dev-projectile", "physics", "medium",
        "A projectile is launched from ground level with speed 20 m/s at 40 "
        "degrees above horizontal. Ignore air resistance and use g=9.81 m/s^2. "
        "Find the horizontal range to 3 decimal places. "
        "End with ANSWER: <number>.", _projectile_range(20, 40, 0, 9.81),
        tolerance=0.001))
    cases.append(dev(
        "dev-damped", "physics", "medium",
        "A mass-spring-damper has m=1 kg, c=2 N*s/m, k=10 N/m, x(0)=0.5 m, and "
        "v(0)=0. Find x(1 s) to 4 decimal places. End with ANSWER: <number>.",
        _damped_position(1, 2, 10, 0.5, 0, 1), tolerance=0.0001))
    cases.append(dev(
        "dev-bayes", "probability", "medium",
        "A disease has prevalence 2%. A test has sensitivity 90% and specificity "
        "95%. Given a positive test, find P(disease) to 4 decimal places. "
        "End with ANSWER: <number>.",
        0.02 * 0.9 / (0.02 * 0.9 + 0.98 * 0.05), tolerance=0.0001))
    cases.append(dev(
        "dev-complexity", "complexity", "medium",
        "For n>1, T(n)=T(n/2)+n, with T(1)=1. Which is the tight bound? Choose "
        "exactly one: Theta(log n), Theta(n), Theta(n log n), Theta(n^2). "
        "End with ANSWER: <option>.", "Theta(n)", kind="choice"))
    cases.append(dev(
        "dev-rsa", "complexity", "hard",
        "RSA parameters are p=1000003, q=1000033, e=65537. Encrypt the plaintext "
        "m=654321 with c = m^e mod (p*q). End with ANSWER: <number>.",
        pow(654321, 65537, 1000003 * 1000033)))
    return cases


def main() -> None:
    import hashlib

    final = final_cases()
    dev = dev_cases()
    assert len(final) == 50, len(final)
    payload = json.dumps(final, ensure_ascii=False, indent=1) + "\n"
    (ROOT / "cases.json").write_text(payload)
    (ROOT / "dev").mkdir(exist_ok=True)
    (ROOT / "dev" / "cases.json").write_text(json.dumps(dev, ensure_ascii=False, indent=1) + "\n")
    manifest = {
        "version": VERSION,
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "n": len(final),
        "frozen": "2026-12-07",
        "note": "v1.1: text-buffer のコンストラクタ仕様を問題文に明記",
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {len(final)} final, {len(dev)} dev (version {VERSION}, {manifest['sha256'][:12]})")


if __name__ == "__main__":
    main()
