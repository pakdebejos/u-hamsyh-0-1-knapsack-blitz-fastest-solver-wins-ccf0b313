"""Variant C: calibrated cost model + bounded-loop DP cores + MITM hybrid.

Strategy
--------
Per case, after dropping unusable (weight > W) and zero-value items and taking
the all-fit fast path (total usable weight <= W -> total value), pick the
method by ESTIMATED WALL TIME, not raw cell counts, using constants measured
on this machine (bench.py, single CPU, CPython 3.12):
  * capacity DP: ~74 ns/cell with the bounded descending loop below; the loop
    only runs w = min(W, running total weight) .. wt, because dp[w] above the
    running total weight is already the total value so far. Items are sorted
    by weight ascending so the running total grows as slowly as possible.
    Estimated cells = sum_k min(W, k * avg_weight).
  * value DP: same shape over values (~74 ns/cell), items sorted by value
    ascending, loop v = min(V, running total value) .. val.
  * meet-in-the-middle (n <= 34): ~0.7 us per enumerated subset; halves are
    enumerated with list doubling, the right half is pruned with
    itertools.accumulate running-max (dedup equal weights first, keeping the
    largest value), then the left half is combined with bisect.
  * Pareto-frontier fallback (estimated n * min(W, V) * 150 ns) when no bound
    applies; the spec guarantees one does, this is only a safety net.

DP cores are explicit descending range loops with local-variable binding --
deliberately different from variant A's comprehension cores. The bounded loop
is correct because after processing k items dp[w] is exact for every
w <= min(W, total weight of the first k items), and every later read stays
inside that exact prefix (all-fit cases never reach the DP).

Pure standard library. Fast startup: imports only os, sys, bisect, accumulate.
Reads /input/<id>.in, writes /output/<id>.out (grader layout); with two argv
arguments reads/writes those paths instead (local testing only).
"""
import os
import sys
from bisect import bisect_right
from itertools import accumulate

CAP_LIMIT = 2000000
VAL_LIMIT = 2000000
# measured per-cell / per-subset costs, nanoseconds (bench.py, 1 CPU)
NS_PER_CELL = 74
NS_PER_SUBSET = 700
NS_PER_FRONTIER_STEP = 150


def dp_capacity(items, W):
    items = sorted(items)  # by weight, then value: slowest-growing running total
    dp = [0] * (W + 1)
    run_w = 0
    run_v = 0
    for wt, val in items:
        lo = run_w  # total weight of the items before this one
        run_w += wt
        hi = W if run_w > W else run_w
        # Fill the gap (lo, hi] with run_v BEFORE the descending loop: for
        # w above the previous total weight every earlier item fits, so the
        # true dp[w] there is run_v -- but those cells were never written and
        # still hold 0, which would corrupt max(dp[w], dp[w-wt]+val).
        # The filled intervals are disjoint, so total fill work is O(W).
        if hi > lo:
            dp[lo + 1:hi + 1] = [run_v] * (hi - lo)
        run_v += val
        for w in range(hi, wt - 1, -1):
            nv = dp[w - wt] + val
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def dp_value(items, V, W):
    items = sorted(items, key=lambda p: (p[1], p[0]))  # by value ascending
    INF = W + 1
    dp = [INF] * (V + 1)
    dp[0] = 0
    run_v = 0
    for wt, val in items:
        run_v += val
        hi = V if run_v > V else run_v
        for v in range(hi, val - 1, -1):
            nw = dp[v - val] + wt
            if nw < dp[v]:
                dp[v] = nw
    for v in range(V, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _enum_halves(part, W):
    pairs = [(0, 0)]
    for wt, val in part:
        pairs += [(w + wt, v + val) for w, v in pairs if w + wt <= W]
    return pairs


def mitm(items, W):
    h = len(items) // 2
    left = _enum_halves(items[:h], W)
    right = _enum_halves(items[h:], W)
    right.sort()
    # dedup equal weights, keeping the largest value (sort puts it last)
    rw = []
    rv = []
    for w, v in right:
        if rw and rw[-1] == w:
            rv[-1] = v
        else:
            rw.append(w)
            rv.append(v)
    # prune dominated pairs via running max of values (accumulate, C loop)
    runmax = list(accumulate(rv, max))
    keep = [v > p for v, p in zip(rv, [-1] + runmax[:-1])]
    rw = [w for w, k in zip(rw, keep) if k]
    rv = [v for v, k in zip(rv, keep) if k]
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + rv[i]
            if t > ans:
                ans = t
    return ans


def _prune(merged):
    """Pareto-prune a weight-sorted list of (weight, value) pairs.

    `merged` must be sorted by weight ascending, value ascending within equal
    weights (plain tuple sort). Returns the frontier: at most one pair per
    weight (its largest value), values strictly increasing with weight.
    Dropping the smaller values of an equal weight is REQUIRED, not cosmetic:
    without it the frontier keeps every dominated same-weight pair and grows
    linearly with the item count, turning the per-item merge quadratic
    (measured: 60 s for 1,000 items of N=20000/W=60 before this fix).
    """
    out = []
    best = -1
    i = 0
    m = len(merged)
    while i < m:
        w = merged[i][0]
        v = merged[i][1]
        i += 1
        while i < m and merged[i][0] == w:
            v = merged[i][1]
            i += 1
        if v > best:
            out.append((w, v))
            best = v
    return out


def frontier(items, W):
    pairs = [(0, 0)]
    for wt, val in items:
        new = [(w + wt, v + val) for w, v in pairs if w + wt <= W]
        pairs = _prune(sorted(pairs + new))
    return pairs[-1][1] if pairs else 0


def _bounded_cells(n, limit, avg):
    """sum_k min(limit, k*avg) for k=1..n -- work of a bounded loop."""
    if avg <= 0:
        return 0.0
    k0 = limit / avg
    if k0 >= n:
        return avg * n * (n + 1) / 2.0
    return avg * k0 * (k0 + 1) / 2.0 + (n - k0) * limit


def solve_case(items, W, tot_w, tot_v):
    n = len(items)
    if n == 0:
        return 0
    if tot_w <= W:
        return tot_v
    best = None
    method = None
    if n * W <= CAP_LIMIT:
        cells = _bounded_cells(n, W + 1, tot_w / n)
        cost = cells * NS_PER_CELL
        best, method = cost, 0
    if n * tot_v <= VAL_LIMIT:
        cells = _bounded_cells(n, tot_v + 1, tot_v / n)
        cost = cells * NS_PER_CELL
        if best is None or cost < best:
            best, method = cost, 1
    if n <= 34:
        subs = (1 << (n // 2)) + (1 << ((n + 1) // 2))
        cost = subs * NS_PER_SUBSET
        if best is None or cost < best:
            best, method = cost, 2
    # frontier fallback estimate (only reached if no bound applies)
    if method is None:
        cost = n * min(W, tot_v) * NS_PER_FRONTIER_STEP
        if best is None or cost < best:
            best, method = cost, 3
    if method == 0:
        return dp_capacity(items, W)
    if method == 1:
        return dp_value(items, tot_v, W)
    if method == 2:
        return mitm(items, W)
    return frontier(items, W)


def solve_all(data):
    nums = list(map(int, data.split()))
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if N:
            ws = nums[idx:idx + 2 * N:2]
            vs = nums[idx + 1:idx + 2 * N:2]
            idx += 2 * N
            usable = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
        else:
            usable = []
        if not usable:
            out.append(0)
            continue
        tot_w = sum(w for w, _ in usable)
        tot_v = sum(v for _, v in usable)
        out.append(solve_case(usable, W, tot_w, tot_v))
    return out


def main(argv):
    if len(argv) >= 3:
        inpath, outpath = argv[1], argv[2]
    else:
        try:
            names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        except OSError:
            names = []
        if names:
            inpath = "/input/" + names[0]
            outpath = "/output/" + names[0][:-3] + ".out"
        else:
            data = sys.stdin.buffer.read()
            ans = solve_all(data)
            sys.stdout.write("\n".join(map(str, ans)) + ("\n" if ans else ""))
            return
    with open(inpath, "rb") as f:
        data = f.read()
    ans = solve_all(data)
    d = os.path.dirname(outpath)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(outpath, "w") as f:
        f.write("\n".join(map(str, ans)) + ("\n" if ans else ""))


if __name__ == "__main__":
    main(sys.argv)
