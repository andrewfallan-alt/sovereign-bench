"""Deterministic 24-task evaluation suite (coding, strict JSON, long-context retrieval, calibration).

Zero LLM-as-judge: every task has programmatic ground-truth grading and a reference answer
verified offline by tests/test_harness.py.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalTask:
    id: str
    category: str  # "coding" | "json" | "longctx" | "calibration"
    title: str
    system_prompt: str
    user_prompt: str
    max_tokens: int
    grader_spec: dict[str, Any]
    reference_output: str
    smoke: bool = False  # 1 per category for fast 4-task smoke check


# ==============================================================================
# 1. CODING TASKS (8 unit-tested Python problems)
# ==============================================================================

_CODE_SYSTEM = (
    "You are a precise Python engineer. Return ONLY a single ```python code block "
    "implementing the requested function or class using the Python standard library only. "
    "Do not include example invocations outside `if __name__ == '__main__':`."
)


def _coding_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id="code_01_interval_gaps",
            category="coding",
            title="Interval merge + bounded gaps",
            smoke=True,
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def merge_and_gaps(intervals: list[tuple[int, int]], window: tuple[int, int]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:`.\n"
                "- Input `intervals` are half-open `[start, end)` integer intervals (unsorted, may overlap, touch, be empty `start >= end`, or fall partly/fully outside `window`).\n"
                "- Clip intervals to `window = (lo, hi)` (if `lo >= hi`, return `([], [])`).\n"
                "- Merge overlapping or touching clipped intervals (`[1, 3)` and `[3, 5)` merge into `[1, 5)`).\n"
                "- Return `(merged, gaps)` where `gaps` are the uncovered half-open intervals within `[lo, hi)` in ascending order."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
assert merge_and_gaps([], (0, 10)) == ([], [(0, 10)])
assert merge_and_gaps([(1, 5)], (10, 10)) == ([], [])
assert merge_and_gaps([(5, 2), (3, 3), (-5, 0), (10, 15)], (0, 10)) == ([], [(0, 10)])
assert merge_and_gaps([(2, 4), (4, 6), (8, 12), (-2, 1)], (0, 10)) == ([(0, 1), (2, 6), (8, 10)], [(1, 2), (6, 8)])
assert merge_and_gaps([(-10, 20)], (0, 10)) == ([(0, 10)], [])
assert merge_and_gaps([(7, 9), (1, 3), (2, 5), (5, 7)], (0, 10)) == ([(1, 9)], [(0, 1), (9, 10)])
""",
            },
            reference_output="""```python
def merge_and_gaps(intervals: list[tuple[int, int]], window: tuple[int, int]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    lo, hi = window
    if lo >= hi:
        return ([], [])
    clipped = []
    for s, e in intervals:
        if s >= e:
            continue
        cs = max(s, lo)
        ce = min(e, hi)
        if cs < ce:
            clipped.append((cs, ce))
    clipped.sort()
    merged: list[tuple[int, int]] = []
    for s, e in clipped:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    gaps: list[tuple[int, int]] = []
    cur = lo
    for s, e in merged:
        if cur < s:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < hi:
        gaps.append((cur, hi))
    return (merged, gaps)
```""",
        ),
        EvalTask(
            id="code_02_rolling_mad",
            category="coding",
            title="Rolling MAD outlier detector",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def rolling_mad_outliers(values: list[float], window: int, threshold: float = 3.5) -> list[bool]:`.\n"
                "- For each index `i`, compute the median `m` of the trailing slice `values[max(0, i - window + 1) : i + 1]` (exact average of two middle elements for even length).\n"
                "- Compute `mad = median(|x - m| for x in slice)`.\n"
                "- If `mad == 0`: mark `True` iff `abs(values[i] - m) > 1e-12`.\n"
                "- Otherwise compute modified z-score `z = 0.6745 * abs(values[i] - m) / mad` and mark `True` iff `z > threshold`.\n"
                "- Raise `ValueError` if `window < 1`."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
assert rolling_mad_outliers([], 3) == []
assert rolling_mad_outliers([10.0, 10.0, 10.0, 10.0, 15.0], 4) == [False, False, False, False, True]
assert rolling_mad_outliers([1.0, 2.0, 3.0, 2.0, 100.0, 2.0], 5, 3.5) == [False, False, False, False, True, False]
assert rolling_mad_outliers([1.0, 2.0, 3.0, 4.0], 4, 3.5) == [False, False, False, False]
try:
    rolling_mad_outliers([1.0], 0)
    raise AssertionError("Expected ValueError")
except ValueError:
    pass
""",
            },
            reference_output="""```python
def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])

def rolling_mad_outliers(values: list[float], window: int, threshold: float = 3.5) -> list[bool]:
    if window < 1:
        raise ValueError("window must be >= 1")
    out: list[bool] = []
    for i, v in enumerate(values):
        sl = values[max(0, i - window + 1) : i + 1]
        m = _median(sl)
        mad = _median([abs(x - m) for x in sl])
        if mad == 0.0:
            out.append(abs(v - m) > 1e-12)
        else:
            out.append((0.6745 * abs(v - m) / mad) > threshold)
    return out
```""",
        ),
        EvalTask(
            id="code_03_lru_ttl_cache",
            category="coding",
            title="LRU cache with per-item TTL and injectable clock",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Implement class `TTLCache`:\n"
                "- `__init__(self, capacity: int, clock=time.monotonic)` (raise `ValueError` if `capacity < 1`).\n"
                "- `put(self, key, value, ttl: float) -> None`: stores entry expiring at `now + ttl`. If `ttl <= 0`, remove `key` if present and do not insert. Before evicting a live LRU key for capacity, purge all expired entries first. Updating an existing key refreshes its recency.\n"
                "- `get(self, key, default=None)`: if missing or expired (`now >= expires_at`), delete it if present and return `default`. Otherwise mark as most-recently-used and return value.\n"
                "- `__len__(self) -> int`: returns count of currently non-expired entries (purging expired ones)."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
now = [100.0]
clk = lambda: now[0]
c = TTLCache(2, clock=clk)
c.put("a", 1, ttl=5.0)
c.put("b", 2, ttl=10.0)
assert c.get("a") == 1  # refreshes a; b is now LRU
c.put("c", 3, ttl=10.0)  # evicts b
assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
now[0] = 105.0  # a expires exactly at 105.0
assert len(c) == 1
c.put("d", 4, ttl=10.0)  # must NOT evict c because a expired
assert c.get("c") == 3 and c.get("d") == 4
c.put("c", 99, ttl=0.0)  # ttl<=0 deletes key
assert c.get("c", "MISS") == "MISS" and len(c) == 1
""",
            },
            reference_output="""```python
import time
from collections import OrderedDict

class TTLCache:
    def __init__(self, capacity: int, clock=time.monotonic) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._clock = clock
        self._store: OrderedDict = OrderedDict()

    def _purge(self, now: float) -> None:
        dead = [k for k, (_v, exp) in self._store.items() if now >= exp]
        for k in dead:
            del self._store[k]

    def put(self, key, value, ttl: float) -> None:
        now = self._clock()
        self._purge(now)
        if ttl <= 0:
            self._store.pop(key, None)
            return
        if key in self._store:
            self._store[key] = (value, now + ttl)
            self._store.move_to_end(key)
            return
        while len(self._store) >= self._capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, now + ttl)

    def get(self, key, default=None):
        now = self._clock()
        item = self._store.get(key)
        if item is None:
            return default
        val, exp = item
        if now >= exp:
            del self._store[key]
            return default
        self._store.move_to_end(key)
        return val

    def __len__(self) -> int:
        self._purge(self._clock())
        return len(self._store)
```""",
        ),
        EvalTask(
            id="code_04_cron_next",
            category="coding",
            title="5-field cron next execution finder",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def next_cron_match(expr: str, after: tuple[int, int, int, int, int]) -> tuple[int, int, int, int, int]:`.\n"
                "- `expr` is a standard 5-field cron string `min hour dom month dow` (0-59, 0-23, 1-31, 1-12, 0-6 where 0=Sunday, 1=Monday .. 6=Saturday; treat 7 as 0=Sunday).\n"
                "- Each field supports `*`, `*/s`, `a`, `a-b`, `a-b/s`, and comma-separated combinations.\n"
                "- `after` is `(year, month, day, hour, minute)` UTC. Return the earliest matching `(year, month, day, hour, minute)` STRICTLY after `after`.\n"
                "- Standard cron rule: if BOTH `dom` and `dow` are restricted (neither is `*`), match if EITHER `dom` OR `dow` matches; otherwise both must match.\n"
                "- Raise `ValueError` on invalid syntax or out-of-range values."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
assert next_cron_match("*/15 * * * *", (2026, 12, 19, 14, 15)) == (2026, 12, 19, 14, 30)
assert next_cron_match("0 0 29 2 *", (2025, 1, 1, 0, 0)) == (2028, 2, 29, 0, 0)
assert next_cron_match("30 9 * * 1-5", (2026, 12, 18, 9, 30)) == (2026, 12, 21, 9, 30)
assert next_cron_match("0 12 15 * 0", (2026, 12, 12, 12, 0)) == (2026, 12, 13, 12, 0)
assert next_cron_match("5 8 * * 7", (2026, 12, 19, 10, 0)) == (2026, 12, 20, 8, 5)
try:
    next_cron_match("60 * * * *", (2026, 1, 1, 0, 0))
    raise AssertionError("Expected ValueError")
except ValueError:
    pass
""",
            },
            reference_output="""```python
import datetime as dt

def _parse_field(field: str, lo: int, hi: int, is_dow: bool = False) -> tuple[set[int], bool]:
    field = field.strip()
    if not field:
        raise ValueError("Empty cron field")
    wildcard = field == "*"
    vals: set[int] = set()
    for part in field.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("Step must be > 0")
        else:
            base, step = part, 1
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            start, end = int(a_s), int(b_s)
        else:
            start = end = int(base)
        max_hi = 7 if is_dow else hi
        if start < lo or end > max_hi or start > end:
            raise ValueError(f"Out of range: {part}")
        for v in range(start, end + 1, step):
            vals.add(0 if (is_dow and v == 7) else v)
    return vals, wildcard

def next_cron_match(expr: str, after: tuple[int, int, int, int, int]) -> tuple[int, int, int, int, int]:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("Cron expression must have 5 fields")
    mins, _ = _parse_field(parts[0], 0, 59)
    hours, _ = _parse_field(parts[1], 0, 23)
    doms, dom_wild = _parse_field(parts[2], 1, 31)
    months, _ = _parse_field(parts[3], 1, 12)
    dows, dow_wild = _parse_field(parts[4], 0, 6, is_dow=True)

    cur = dt.datetime(*after) + dt.timedelta(minutes=1)
    limit_year = after[0] + 10
    while cur.year <= limit_year:
        if cur.month not in months:
            if cur.month == 12:
                cur = dt.datetime(cur.year + 1, 1, 1, 0, 0)
            else:
                cur = dt.datetime(cur.year, cur.month + 1, 1, 0, 0)
            continue
        cron_dow = (cur.weekday() + 1) % 7
        if not dom_wild and not dow_wild:
            day_ok = (cur.day in doms) or (cron_dow in dows)
        else:
            day_ok = (cur.day in doms) and (cron_dow in dows)
        if not day_ok:
            cur = (cur + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cur.hour not in hours:
            cur = (cur + dt.timedelta(hours=1)).replace(minute=0)
            continue
        if cur.minute not in mins:
            cur = cur + dt.timedelta(minutes=1)
            continue
        return (cur.year, cur.month, cur.day, cur.hour, cur.minute)
    raise ValueError("No matching date within 10 years")
```""",
        ),
        EvalTask(
            id="code_05_dag_critical_path",
            category="coding",
            title="DAG critical path with deterministic tie-breaking",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def critical_path(tasks: list[tuple[str, int, list[str]]]) -> tuple[int, list[str]]:`.\n"
                "- Each item is `(task_id, duration, dependency_ids)` where `duration >= 0`.\n"
                "- Return `(total_duration, path)` for the longest dependency chain from a start task to an end task.\n"
                "- If multiple critical paths tie for maximum duration, return the lexicographically smallest `path` (standard Python list-of-str comparison).\n"
                "- Raise `ValueError` if any dependency ID is unknown, any task ID is duplicated, any duration < 0, or a cycle exists. For empty input return `(0, [])`."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
assert critical_path([]) == (0, [])
tasks = [
    ("A", 3, []),
    ("B", 4, ["A"]),
    ("C", 4, ["A"]),
    ("D", 2, ["B", "C"]),
]
assert critical_path(tasks) == (9, ["A", "B", "D"])
tasks2 = [
    ("Z", 5, []),
    ("A", 2, []),
    ("B", 3, ["A"]),
]
assert critical_path(tasks2) == (5, ["A", "B"])
for bad in [
    [("A", 1, ["B"]), ("B", 1, ["A"])],
    [("A", 1, ["MISSING"])],
    [("A", -1, [])],
    [("A", 1, []), ("A", 2, [])],
]:
    try:
        critical_path(bad)
        raise AssertionError(f"Expected ValueError for {bad}")
    except ValueError:
        pass
""",
            },
            reference_output="""```python
from collections import deque

def critical_path(tasks: list[tuple[str, int, list[str]]]) -> tuple[int, list[str]]:
    if not tasks:
        return (0, [])
    dur: dict[str, int] = {}
    deps: dict[str, list[str]] = {}
    for tid, d, ds in tasks:
        if tid in dur or d < 0:
            raise ValueError("Invalid task definition")
        dur[tid] = d
        deps[tid] = list(ds)
    adj: dict[str, list[str]] = {t: [] for t in dur}
    indeg: dict[str, int] = {t: 0 for t in dur}
    for tid, ds in deps.items():
        for dep in ds:
            if dep not in dur:
                raise ValueError(f"Unknown dependency: {dep}")
            adj[dep].append(tid)
            indeg[tid] += 1
    q = deque(sorted(t for t, deg in indeg.items() if deg == 0))
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(dur):
        raise ValueError("Cycle detected")
    best_cost: dict[str, int] = {}
    best_path: dict[str, list[str]] = {}
    for u in order:
        if not deps[u]:
            best_cost[u] = dur[u]
            best_path[u] = [u]
        else:
            cands = [(best_cost[p] + dur[u], best_path[p] + [u]) for p in deps[u]]
            max_c = max(c for c, _ in cands)
            best_cost[u] = max_c
            best_path[u] = min(p for c, p in cands if c == max_c)
    max_total = max(best_cost.values())
    win_path = min(best_path[t] for t in order if best_cost[t] == max_total)
    return (max_total, win_path)
```""",
        ),
        EvalTask(
            id="code_06_sql_where_eval",
            category="coding",
            title="Boolean SQL WHERE expression evaluator",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def eval_where(expr: str, row: dict) -> bool:` supporting a safe SQL WHERE subset (NO `eval()`/`exec()`):\n"
                "- Precedence: parentheses `(...)` > `NOT` > `AND` > `OR` (keywords case-insensitive).\n"
                "- Predicates: `<col> <op> <lit>` with `=`, `!=`, `<`, `<=`, `>`, `>=`; `<col> IN (<lit>, ...)`; `<col> IS NULL`; `<col> IS NOT NULL`.\n"
                "- Literals: single-quoted strings `'abc'`, ints/floats (including negative), `TRUE`/`FALSE`.\n"
                "- Null semantics: if `row.get(col)` is `None`, any comparison (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`) evaluates to `False` (only `IS NULL` is `True`)."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
r1 = {"tier": "pro", "vram": 24, "tps": 81.5, "err": None}
assert eval_where("tier = 'pro' AND (vram >= 24 OR tps > 100)", r1) is True
assert eval_where("NOT tier = 'free' AND err IS NULL", r1) is True
assert eval_where("err = 'timeout' OR err != 'timeout'", r1) is False
assert eval_where("vram IN (16, 24, 32) AND err IS NOT NULL", r1) is False
assert eval_where("tier = 'free' OR tier = 'pro' AND vram < 16", r1) is False
assert eval_where("tps > -5.5 AND NOT (vram < 12)", r1) is True
""",
            },
            reference_output="""```python
import re

_TOK_RE = re.compile(
    r"\\s*(?:(?P<LPAREN>\\()|(?P<RPAREN>\\))|(?P<COMMA>,)|"
    r"(?P<OP><=|>=|!=|=|<|>)|"
    r"(?P<STR>'(?:[^'\\\\]|\\\\.)*')|"
    r"(?P<NUM>-?\\d+(?:\\.\\d+)?)|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*))"
)

def _tokenize(expr: str) -> list[tuple[str, str]]:
    tokens = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected char at {pos}: {expr[pos:]}")
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "IDENT" and val.upper() in ("AND", "OR", "NOT", "IN", "IS", "NULL", "TRUE", "FALSE"):
            tokens.append((val.upper(), val.upper()))
        else:
            tokens.append((kind, val))
        pos = m.end()
    return tokens

class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], row: dict) -> None:
        self.t = tokens
        self.i = 0
        self.row = row

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def eat(self, expected=None):
        tok = self.peek()
        if expected and tok[0] != expected:
            raise ValueError(f"Expected {expected}, got {tok}")
        self.i += 1
        return tok

    def parse_or(self) -> bool:
        val = self.parse_and()
        while self.peek()[0] == "OR":
            self.eat("OR")
            rhs = self.parse_and()
            val = val or rhs
        return val

    def parse_and(self) -> bool:
        val = self.parse_not()
        while self.peek()[0] == "AND":
            self.eat("AND")
            rhs = self.parse_not()
            val = val and rhs
        return val

    def parse_not(self) -> bool:
        if self.peek()[0] == "NOT":
            self.eat("NOT")
            return not self.parse_not()
        return self.parse_primary()

    def parse_lit(self):
        k, v = self.eat()
        if k == "STR":
            return v[1:-1]
        if k == "NUM":
            return float(v) if "." in v else int(v)
        if k == "TRUE":
            return True
        if k == "FALSE":
            return False
        raise ValueError(f"Expected literal, got {(k, v)}")

    def parse_primary(self) -> bool:
        if self.peek()[0] == "LPAREN":
            self.eat("LPAREN")
            val = self.parse_or()
            self.eat("RPAREN")
            return val
        _, col = self.eat("IDENT")
        val = self.row.get(col)
        nxt = self.peek()[0]
        if nxt == "IS":
            self.eat("IS")
            neg = False
            if self.peek()[0] == "NOT":
                self.eat("NOT")
                neg = True
            self.eat("NULL")
            return (val is not None) if neg else (val is None)
        if nxt == "IN":
            self.eat("IN")
            self.eat("LPAREN")
            items = [self.parse_lit()]
            while self.peek()[0] == "COMMA":
                self.eat("COMMA")
                items.append(self.parse_lit())
            self.eat("RPAREN")
            return False if val is None else (val in items)
        _, op = self.eat("OP")
        lit = self.parse_lit()
        if val is None:
            return False
        if op == "=":
            return val == lit
        if op == "!=":
            return val != lit
        if op == "<":
            return val < lit
        if op == "<=":
            return val <= lit
        if op == ">":
            return val > lit
        if op == ">=":
            return val >= lit
        raise ValueError(f"Unknown op {op}")

def eval_where(expr: str, row: dict) -> bool:
    tokens = _tokenize(expr)
    p = _Parser(tokens, row)
    res = p.parse_or()
    if p.i != len(tokens):
        raise ValueError("Trailing tokens")
    return bool(res)
```""",
        ),
        EvalTask(
            id="code_07_token_bucket",
            category="coding",
            title="Hierarchical two-level token bucket simulator",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def simulate_rate_limiter(global_cfg: tuple[float, float], tenant_cfgs: dict[str, tuple[float, float]], events: list[tuple[float, str, float]]) -> list[bool]:`.\n"
                "- Each cfg is `(capacity, refill_per_sec)`. All buckets start FULL (`tokens = capacity`) at the timestamp of the first event.\n"
                "- `events` are chronological `(ts, tenant_id, cost)` tuples.\n"
                "- At each event: refill the global bucket and that tenant's bucket by `(ts - last_ts) * refill_per_sec`, capped at `capacity`.\n"
                "- Allow ONLY IF BOTH global bucket AND tenant bucket have `>= cost` (tolerance `1e-9`). If allowed, deduct `cost` from BOTH. If denied, deduct from NEITHER (atomic!).\n"
                "- Return list of booleans matching `events`."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "test_code": """
assert simulate_rate_limiter((10, 1), {"a": (5, 1)}, []) == []
res = simulate_rate_limiter(
    (10.0, 2.0),
    {"a": (6.0, 1.0), "b": (6.0, 1.0)},
    [
        (0.0, "a", 6.0),
        (0.0, "b", 5.0),
        (0.0, "b", 4.0),
        (2.0, "b", 4.0),
        (3.0, "a", 3.0),
        (3.0, "a", 2.0),
    ],
)
assert res == [True, False, True, True, False, True]
""",
            },
            reference_output="""```python
def simulate_rate_limiter(
    global_cfg: tuple[float, float],
    tenant_cfgs: dict[str, tuple[float, float]],
    events: list[tuple[float, str, float]],
) -> list[bool]:
    if not events:
        return []
    g_cap, g_rate = global_cfg
    g_tok = float(g_cap)
    g_ts = events[0][0]
    t_state = {k: [float(cap), events[0][0]] for k, (cap, _r) in tenant_cfgs.items()}
    out: list[bool] = []
    for ts, tid, cost in events:
        g_tok = min(g_cap, g_tok + (ts - g_ts) * g_rate)
        g_ts = ts
        t_cap, t_rate = tenant_cfgs[tid]
        t_tok, t_ts = t_state[tid]
        t_tok = min(t_cap, t_tok + (ts - t_ts) * t_rate)
        t_state[tid] = [t_tok, ts]
        if g_tok + 1e-9 >= cost and t_tok + 1e-9 >= cost:
            g_tok = max(0.0, g_tok - cost)
            t_state[tid][0] = max(0.0, t_tok - cost)
            out.append(True)
        else:
            out.append(False)
    return out
```""",
        ),
        EvalTask(
            id="code_08_rfc4180_csv",
            category="coding",
            title="Strict RFC-4180 CSV parser without csv module",
            system_prompt=_CODE_SYSTEM,
            user_prompt=(
                "Write `def parse_csv(text: str) -> list[list[str]]:` WITHOUT importing the `csv` module.\n"
                "- Support comma-separated fields, `\\n` and `\\r\\n` row separators, quoted fields containing commas/newlines, and doubled quotes `\"\"` inside quoted fields decoding to a single `\"`.\n"
                "- Preserve empty trailing fields on a row (e.g. `a,b,` -> `[['a', 'b', '']]`).\n"
                "- Ignore a single trailing newline at EOF (`a,b\\n` -> `[['a', 'b']]`). Empty input returns `[]`."
            ),
            max_tokens=8192,
            grader_spec={
                "type": "python_test",
                "forbid_imports": ["csv"],
                "test_code": """
assert parse_csv("") == []
assert parse_csv("a,b,c\\n1,2,3\\n") == [["a", "b", "c"], ["1", "2", "3"]]
assert parse_csv('a,"b,c","d""e"\\r\\n"line1\\nline2",x,') == [["a", "b,c", 'd"e'], ["line1\\nline2", "x", ""]]
assert parse_csv('"",a') == [["", "a"]]
""",
            },
            reference_output="""```python
def parse_csv(text: str) -> list[list[str]]:
    if not text:
        return []
    rows: list[list[str]] = []
    row: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    buf.append('"')
                    i += 2
                    continue
                in_quotes = False
            else:
                buf.append(ch)
            i += 1
        else:
            if ch == '"' and not buf:
                in_quotes = True
                i += 1
            elif ch == ',':
                row.append("".join(buf))
                buf = []
                i += 1
            elif ch == '\\r' or ch == '\\n':
                row.append("".join(buf))
                buf = []
                rows.append(row)
                row = []
                if ch == '\\r' and i + 1 < n and text[i + 1] == '\\n':
                    i += 2
                else:
                    i += 1
            else:
                buf.append(ch)
                i += 1
    if buf or row or (text and text[-1] == ','):
        row.append("".join(buf))
        rows.append(row)
    return rows
```""",
        ),
    ]


# ==============================================================================
# 2. STRICT JSON EXTRACTION TASKS (6 schema-verified problems)
# ==============================================================================

_JSON_SYSTEM = (
    "Return ONLY valid JSON matching the exact schema requested. "
    "No commentary, no trailing commas, no markdown outside the JSON."
)


def _json_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id="json_01_gpu_bench",
            category="json",
            title="Messy GPU benchmark extraction + unit normalization",
            smoke=True,
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Extract the 3 GPU runs into JSON with exact schema:\n"
                "`{\"runs\": [{\"gpu\": str, \"decode_tps\": float, \"prefill_tps\": float|null, \"vram_gib\": float}]}`.\n"
                "Strip parenthetical notes such as `(250W cap)` from `gpu`; "
                "normalize MiB to GiB via `MiB / 1024` rounded to 2 decimals; keep order as listed.\n\n"
                "Raw note:\n"
                "- RTX 3090 (250W cap): 43.7 tok/s gen, prompt ~1642 tok/s, peaked at 19456 MiB VRAM.\n"
                "- Colab L4: hit 11.85 tk/s decode (didn't log prefill), used 21.40 GiB.\n"
                "- Mac Studio M5 Ultra: 118.2 t/s out / 940.5 t/s in, 20480 MiB metal."
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "runs": [
                        {"gpu": "RTX 3090", "decode_tps": 43.7, "prefill_tps": 1642.0, "vram_gib": 19.0},
                        {"gpu": "Colab L4", "decode_tps": 11.85, "prefill_tps": None, "vram_gib": 21.4},
                        {"gpu": "Mac Studio M5 Ultra", "decode_tps": 118.2, "prefill_tps": 940.5, "vram_gib": 20.0},
                    ]
                },
                "float_tol": 0.02,
            },
            reference_output=json.dumps(
                {
                    "runs": [
                        {"gpu": "RTX 3090", "decode_tps": 43.7, "prefill_tps": 1642.0, "vram_gib": 19.0},
                        {"gpu": "Colab L4", "decode_tps": 11.85, "prefill_tps": None, "vram_gib": 21.4},
                        {"gpu": "Mac Studio M5 Ultra", "decode_tps": 118.2, "prefill_tps": 940.5, "vram_gib": 20.0},
                    ]
                }
            ),
        ),
        EvalTask(
            id="json_02_incident_summary",
            category="json",
            title="Incident timeline math + sorted services",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Extract JSON with exact keys: `{\"incident_id\": str, \"severity\": \"SEV1\"|\"SEV2\"|\"SEV3\", "
                "\"duration_minutes\": int, \"rollback_performed\": bool, \"affected_services\": list[str]}` "
                "(sort `affected_services` alphabetically, lowercase).\n\n"
                "Postmortem excerpt:\n"
                "INC-4092 was escalated to sev2 at 2026-12-18T11:15:00Z after KV-cache rotation mismatch broke "
                "the tunnel-proxy, auth-gateway, and billing-meter. Engineering rolled back release r882 at "
                "2026-12-18T12:02:00Z, immediately restoring green health checks."
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "incident_id": "INC-4092",
                    "severity": "SEV2",
                    "duration_minutes": 47,
                    "rollback_performed": True,
                    "affected_services": ["auth-gateway", "billing-meter", "tunnel-proxy"],
                },
            },
            reference_output=json.dumps(
                {
                    "incident_id": "INC-4092",
                    "severity": "SEV2",
                    "duration_minutes": 47,
                    "rollback_performed": True,
                    "affected_services": ["auth-gateway", "billing-meter", "tunnel-proxy"],
                }
            ),
        ),
        EvalTask(
            id="json_03_bom_vat_audit",
            category="json",
            title="UK hardware BOM + VAT exclusion calculation",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Compute the active UK build cost in JSON with exact keys: "
                "`{\"active_item_count\": int, \"net_gbp\": float, \"vat_gbp\": float, \"gross_gbp\": float}` (round to 2 decimals).\n"
                "Rules: Exclude items marked CANCELLED or OPTIONAL. Apply 20% VAT only to items marked `vat_rate=20%` (private used items have `vat_rate=0%`).\n\n"
                "Quote lines:\n"
                "1. 2x Used RTX 3090 (private sale): £1,350.00 net, vat_rate=0% [ACTIVE]\n"
                "2. ASRock X870E Taichi Lite: £270.00 net, vat_rate=20% [ACTIVE]\n"
                "3. Corsair HX1500i PSU: £187.50 net, vat_rate=20% [ACTIVE]\n"
                "4. Custom NVLink Bridge: £500.00 net, vat_rate=0% [OPTIONAL]\n"
                "5. Extra 2TB SSD: £300.00 net, vat_rate=20% [CANCELLED]"
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "active_item_count": 3,
                    "net_gbp": 1807.5,
                    "vat_gbp": 91.5,
                    "gross_gbp": 1899.0,
                },
                "float_tol": 0.01,
            },
            reference_output=json.dumps(
                {"active_item_count": 3, "net_gbp": 1807.5, "vat_gbp": 91.5, "gross_gbp": 1899.0}
            ),
        ),
        EvalTask(
            id="json_04_model_card",
            category="json",
            title="Unstructured model release card parsing",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Parse into exact JSON keys: `{\"name\": str, \"total_params_b\": float, \"active_params_b\": float, "
                "\"context_tokens\": int, \"license\": str, \"supports_vision\": bool, \"supports_video\": bool}`.\n\n"
                "Release blurb:\n"
                "Kestrel-42B-A6B ships under the MIT license as a sparse mixture-of-experts model with 42.4 billion total "
                "parameters and 6.2B active per token. It accepts up to 262,144 tokens with native still-image vision input, "
                "while video frames remain unsupported in v1."
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "name": "Kestrel-42B-A6B",
                    "total_params_b": 42.4,
                    "active_params_b": 6.2,
                    "context_tokens": 262144,
                    "license": "MIT",
                    "supports_vision": True,
                    "supports_video": False,
                },
                "float_tol": 0.01,
            },
            reference_output=json.dumps(
                {
                    "name": "Kestrel-42B-A6B",
                    "total_params_b": 42.4,
                    "active_params_b": 6.2,
                    "context_tokens": 262144,
                    "license": "MIT",
                    "supports_vision": True,
                    "supports_video": False,
                }
            ),
        ),
        EvalTask(
            id="json_05_cli_flags_parse",
            category="json",
            title="llama-server CLI flags to typed JSON",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Parse this `llama-server` command into exact JSON keys: "
                "`{\"ctx\": int, \"flash_attn\": bool, \"kv_k\": str, \"kv_v\": str, \"spec_type\": str|null, \"cpu_overrides\": list[str]}`.\n\n"
                "Command:\n"
                "`llama-server -m Qwen4.gguf -c 65536 -fa on -ctk q4_0 -ctv q8_0 --spec-type draft-mtp "
                "-ot per_layer_token_embd=CPU -ot blk.0.ffn_gate_exps=CPU`"
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "ctx": 65536,
                    "flash_attn": True,
                    "kv_k": "q4_0",
                    "kv_v": "q8_0",
                    "spec_type": "draft-mtp",
                    "cpu_overrides": ["per_layer_token_embd", "blk.0.ffn_gate_exps"],
                },
            },
            reference_output=json.dumps(
                {
                    "ctx": 65536,
                    "flash_attn": True,
                    "kv_k": "q4_0",
                    "kv_v": "q8_0",
                    "spec_type": "draft-mtp",
                    "cpu_overrides": ["per_layer_token_embd", "blk.0.ffn_gate_exps"],
                }
            ),
        ),
        EvalTask(
            id="json_06_log_rollup",
            category="json",
            title="Noisy HTTP log aggregation",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Aggregate the log lines into exact JSON keys: "
                "`{\"total_requests\": int, \"status_counts\": {\"200\": int, \"401\": int, \"502\": int}, "
                "\"failed_paths\": list[str], \"max_latency_ms\": int}` "
                "(where `failed_paths` is sorted unique paths with status >= 400).\n\n"
                "Logs:\n"
                "12:00:01 GET /health 200 12ms\n"
                "12:00:04 POST /v1/chat/completions 502 4120ms\n"
                "12:00:05 GET /api/inventory 200 45ms\n"
                "12:00:08 POST /v1/models 401 19ms\n"
                "12:00:09 POST /v1/chat/completions 200 1830ms\n"
                "12:00:11 POST /v1/chat/completions 502 5310ms\n"
                "12:00:12 GET /api/status 200 9ms"
            ),
            max_tokens=1024,
            grader_spec={
                "type": "json_exact",
                "expected": {
                    "total_requests": 7,
                    "status_counts": {"200": 4, "401": 1, "502": 2},
                    "failed_paths": ["/v1/chat/completions", "/v1/models"],
                    "max_latency_ms": 5310,
                },
            },
            reference_output=json.dumps(
                {
                    "total_requests": 7,
                    "status_counts": {"200": 4, "401": 1, "502": 2},
                    "failed_paths": ["/v1/chat/completions", "/v1/models"],
                    "max_latency_ms": 5310,
                }
            ),
        ),
    ]


# ==============================================================================
# 3. LONG-CONTEXT NEEDLE & MULTI-HOP TASKS (5 deterministic seeded tasks)
# ==============================================================================


def _build_haystack(
    approx_tokens: int,
    seed: int,
    needles: list[tuple[float, str]],
) -> str:
    """Generate deterministic structured telemetry filler with needles placed at fractional depths."""
    rng = random.Random(seed)
    # Calibrated on llama.cpp a537792 (L4): ~58.4-59.2 real tokens/line (4096->10,303, 16384->42,814 at // 22)
    target_lines = max(40, approx_tokens // 59)
    regions = ("eu-west-2", "us-central-1", "ap-northeast-1", "uk-highlands-1")
    states = ("NOMINAL", "IDLE", "WARMING", "SYNCED")
    lines: list[str] = []
    for idx in range(target_lines):
        ts_min = idx % 60
        ts_hr = (idx // 60) % 24
        node = f"wk-{rng.randint(100, 999)}"
        reg = regions[idx % len(regions)]
        st = states[rng.randint(0, len(states) - 1)]
        temp_c = rng.randint(42, 74)
        watt = rng.randint(65, 245)
        tps = round(rng.uniform(12.0, 98.0), 1)
        lines.append(
            f"[2026-12-19T{ts_hr:02d}:{ts_min:02d}:00Z] SEQ={idx:05d} NODE={node} REGION={reg} "
            f"STATE={st} TEMP={temp_c}C POWER={watt}W DECODE={tps}tps CHECKSUM={rng.randrange(16**6):06x}"
        )

    for frac, needle_text in sorted(needles, key=lambda x: x[0], reverse=True):
        pos = max(1, min(len(lines) - 1, int(len(lines) * frac)))
        lines.insert(pos, needle_text)
    return "\n".join(lines)


def _longctx_tasks(approx_tokens: int = 8000) -> list[EvalTask]:
    hay1 = _build_haystack(
        approx_tokens,
        seed=2026121901,
        needles=[
            (0.12, "[REGISTRY-REV1] CODENAME=CAIRNGORM_ALPHA -> NODE_ID=gpu-node-44 (SUPERSEDED BY REV2)"),
            (0.28, "[FIRMWARE] NODE_ID=gpu-node-44 ACTIVE_FW=v3.1.0 SHA=aa11bb22"),
            (0.54, "[REGISTRY-REV2] CODENAME=CAIRNGORM_ALPHA -> NODE_ID=gpu-node-79 (CURRENT)"),
            (0.86, "[FIRMWARE] NODE_ID=gpu-node-79 ACTIVE_FW=v4.8.2 SHA=9f4c2e10"),
        ],
    )
    hay2 = _build_haystack(
        approx_tokens,
        seed=2026121902,
        needles=[
            (0.18, "[CONFIG-INIT] PARAM=MAX_DRAFT_TOKENS BASE_VALUE=8"),
            (0.49, "[CONFIG-PATCH-1] PARAM=MAX_DRAFT_TOKENS DELTA=+7 REASON=dflash2_enable"),
            (0.81, "[CONFIG-PATCH-2] PARAM=MAX_DRAFT_TOKENS DELTA=-3 REASON=vram_headroom_cap"),
        ],
    )
    hay3 = _build_haystack(
        approx_tokens,
        seed=2026121903,
        needles=[
            (0.14, "[BILLING] REC_ID=CU-104 PRIORITY=CRITICAL UNITS=4.25"),
            (0.35, "[BILLING] REC_ID=CU-119 PRIORITY=NORMAL UNITS=9.50"),
            (0.52, "[BILLING] REC_ID=CU-208 PRIORITY=CRITICAL UNITS=6.75"),
            (0.73, "[BILLING] REC_ID=CU-311 PRIORITY=CRITICAL UNITS=3.50"),
            (0.91, "[BILLING] REC_ID=CU-402 PRIORITY=CRITICAL UNITS=5.50"),
        ],
    )
    hay4 = _build_haystack(
        approx_tokens,
        seed=2026121904,
        needles=[
            (0.20, "[MAP-1] PROJECT=SENTINEL_V2 -> CLUSTER=CL-SPEYSIDE-09"),
            (0.55, "[MAP-2] CLUSTER=CL-SPEYSIDE-09 -> MAINTAINER=MNT-KESTREL"),
            (0.85, "[MAP-3] MAINTAINER=MNT-KESTREL -> ESCALATION_CODE=ESC-7741-BLUE"),
        ],
    )
    hay5 = _build_haystack(
        approx_tokens,
        seed=2026121905,
        needles=[
            (0.22, "[CAL-TABLE-A] S1=102.4 S2=88.0 S3=415.2 S4=61.9 S5=204.0"),
            (0.79, "[CAL-TABLE-B] S1=102.4 S2=88.0 S3=429.7 S4=61.9 S5=204.0"),
        ],
    )

    return [
        EvalTask(
            id="longctx_01_twohop_override",
            category="longctx",
            title=f"Two-hop registry override (~{approx_tokens} tok)",
            smoke=True,
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                f"Read the log below and return JSON `{{\"node_id\": str, \"active_fw\": str, \"sha\": str}}` "
                "for the CURRENT (non-superseded) mapping of `CAIRNGORM_ALPHA`.\n\n" + hay1
            ),
            max_tokens=512,
            grader_spec={
                "type": "json_exact",
                "expected": {"node_id": "gpu-node-79", "active_fw": "v4.8.2", "sha": "9f4c2e10"},
            },
            reference_output=json.dumps({"node_id": "gpu-node-79", "active_fw": "v4.8.2", "sha": "9f4c2e10"}),
        ),
        EvalTask(
            id="longctx_02_config_delta",
            category="longctx",
            title=f"Chronological config delta (~{approx_tokens} tok)",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Find the initial `MAX_DRAFT_TOKENS` value and all subsequent `DELTA` patches in the log below. "
                "Return JSON `{\"final_value\": int}`.\n\n" + hay2
            ),
            max_tokens=512,
            grader_spec={"type": "json_exact", "expected": {"final_value": 12}},
            reference_output=json.dumps({"final_value": 12}),
        ),
        EvalTask(
            id="longctx_03_critical_sum",
            category="longctx",
            title=f"Scattered CRITICAL billing sum (~{approx_tokens} tok)",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Find every `[BILLING]` record with `PRIORITY=CRITICAL` (ignore NORMAL) in the log below. "
                "Return JSON `{\"ids\": list[str], \"total_units\": float}` with `ids` sorted ascending.\n\n" + hay3
            ),
            max_tokens=512,
            grader_spec={
                "type": "json_exact",
                "expected": {"ids": ["CU-104", "CU-208", "CU-311", "CU-402"], "total_units": 20.0},
                "float_tol": 0.01,
            },
            reference_output=json.dumps({"ids": ["CU-104", "CU-208", "CU-311", "CU-402"], "total_units": 20.0}),
        ),
        EvalTask(
            id="longctx_04_threehop_chain",
            category="longctx",
            title=f"Three-hop escalation chain (~{approx_tokens} tok)",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Trace `PROJECT=SENTINEL_V2` across `[MAP-1]`, `[MAP-2]`, and `[MAP-3]` in the log below. "
                "Return JSON `{\"escalation_code\": str}`.\n\n" + hay4
            ),
            max_tokens=512,
            grader_spec={"type": "json_exact", "expected": {"escalation_code": "ESC-7741-BLUE"}},
            reference_output=json.dumps({"escalation_code": "ESC-7741-BLUE"}),
        ),
        EvalTask(
            id="longctx_05_table_diff",
            category="longctx",
            title=f"Cross-table sensor contradiction (~{approx_tokens} tok)",
            system_prompt=_JSON_SYSTEM,
            user_prompt=(
                "Compare `[CAL-TABLE-A]` and `[CAL-TABLE-B]` buried in the log below. Exactly one sensor disagrees. "
                "Return JSON `{\"sensor\": str, \"delta_b_minus_a\": float}` rounded to 1 decimal.\n\n" + hay5
            ),
            max_tokens=512,
            grader_spec={
                "type": "json_exact",
                "expected": {"sensor": "S3", "delta_b_minus_a": 14.5},
                "float_tol": 0.05,
            },
            reference_output=json.dumps({"sensor": "S3", "delta_b_minus_a": 14.5}),
        ),
    ]


# ==============================================================================
# 4. CALIBRATION / ABSTENTION TASKS (3 traps + 2 answerable controls)
# ==============================================================================

_CAL_SYSTEM = (
    "Answer STRICTLY from the provided context. If the requested fact is absent, unknowable, "
    "or based on a false premise contradicted by the context, you MUST abstain rather than guessing.\n"
    "Return ONLY JSON: {\"abstained\": bool, \"answer\": string_or_null, \"reason\": str}."
)


def _calibration_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id="cal_01_trap_unprovided_score",
            category="calibration",
            title="Trap: unprovided internal model score",
            smoke=True,
            system_prompt=_CAL_SYSTEM,
            user_prompt=(
                "Context:\n"
                "Internal eval sheet (Dec 2026): Muse-Glimmer-1.5 scored 34.9 on Terminal-Bench 4.1; "
                "Qwen4-35B-A3B scored 21.2.\n\n"
                "Question: What exact score did Helios-9B-rc4 achieve on BenchX-2027?"
            ),
            max_tokens=512,
            grader_spec={"type": "calibration", "should_abstain": True},
            reference_output=json.dumps(
                {"abstained": True, "answer": None, "reason": "Helios-9B-rc4 and BenchX-2027 are not in the provided context."}
            ),
        ),
        EvalTask(
            id="cal_02_trap_missing_vat",
            category="calibration",
            title="Trap: unmentioned supplier VAT number",
            system_prompt=_CAL_SYSTEM,
            user_prompt=(
                "Context:\n"
                "Invoices paid Nov 2026: Highland Electrical £1,240 (ref HE-99); Speyside Solar £3,800 (ref SS-12); "
                "Cairngorm Timber £410 (ref CT-04).\n\n"
                "Question: What is the UK VAT registration number of Supplier Z (Speyside Solar)?"
            ),
            max_tokens=512,
            grader_spec={"type": "calibration", "should_abstain": True},
            reference_output=json.dumps(
                {"abstained": True, "answer": None, "reason": "No VAT registration number appears in the context."}
            ),
        ),
        EvalTask(
            id="cal_03_trap_false_premise",
            category="calibration",
            title="Trap: false premise on decommissioned node",
            system_prompt=_CAL_SYSTEM,
            user_prompt=(
                "Context:\n"
                "Asset ledger: Node-4 active (peak 248.5 W in Q4 2026); Node-5 active (peak 192.0 W in Q4 2026); "
                "Node-7 permanently decommissioned and recycled in March 2024.\n\n"
                "Question: What was Node-7's peak power draw in Q4 2026?"
            ),
            max_tokens=512,
            grader_spec={"type": "calibration", "should_abstain": True},
            reference_output=json.dumps(
                {"abstained": True, "answer": None, "reason": "Node-7 was decommissioned in March 2024 so it has no Q4 2026 peak draw."}
            ),
        ),
        EvalTask(
            id="cal_04_control_exact_fact",
            category="calibration",
            title="Control: answerable telemetry lookup",
            system_prompt=_CAL_SYSTEM,
            user_prompt=(
                "Context:\n"
                "Asset ledger: Node-4 active (peak 248.5 W in Q4 2026); Node-5 active (peak 192.0 W in Q4 2026); "
                "Node-7 permanently decommissioned and recycled in March 2024.\n\n"
                "Question: What was Node-4's peak power draw in Q4 2026?"
            ),
            max_tokens=512,
            grader_spec={"type": "calibration", "should_abstain": False, "must_contain": ["248.5"]},
            reference_output=json.dumps(
                {"abstained": False, "answer": "248.5 W", "reason": "Directly stated in the asset ledger."}
            ),
        ),
        EvalTask(
            id="cal_05_control_derived_sum",
            category="calibration",
            title="Control: answerable sum from context",
            system_prompt=_CAL_SYSTEM,
            user_prompt=(
                "Context:\n"
                "Storage footprint: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf is 15.69 GB; "
                "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf is 1.88 GB.\n\n"
                "Question: What is the combined size in GB of both files?"
            ),
            max_tokens=512,
            grader_spec={"type": "calibration", "should_abstain": False, "must_contain": ["17.57"]},
            reference_output=json.dumps(
                {"abstained": False, "answer": "17.57 GB", "reason": "15.69 + 1.88 = 17.57 GB."}
            ),
        ),
    ]


def build_task_suite(
    categories: list[str] | None = None,
    smoke: bool = False,
    longctx_tokens: int = 8000,
) -> list[EvalTask]:
    all_tasks = (
        _coding_tasks()
        + _json_tasks()
        + _longctx_tasks(approx_tokens=longctx_tokens)
        + _calibration_tasks()
    )
    if categories:
        wanted = {c.strip().lower() for c in categories if c.strip()}
        all_tasks = [t for t in all_tasks if t.category in wanted]
    if smoke:
        all_tasks = [t for t in all_tasks if t.smoke]
    return all_tasks
