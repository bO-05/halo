"""Paired statistics between two models on the same items: difference with a 95% paired-bootstrap CI (10,000 resamples, clustered by
item id when an item has several seeds) and an exact McNemar test on the discordant pairs (b = A right/B wrong, c = A wrong/B right)."""
import math, random
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
def paired(a, b, n_boot=10000, seed=0):
    """a, b: dict id -> list of 0/1 (one per seed). Returns diff (b - a) in points, CI, McNemar on per-item majority/first seed."""
    ids = sorted(set(a) & set(b)); r = random.Random(seed)
    ma = [sum(a[i]) / len(a[i]) for i in ids]; mb = [sum(b[i]) / len(b[i]) for i in ids]; n = len(ids)
    d = [y - x for x, y in zip(ma, mb)]; diff = sum(d) / n
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n): s += d[r.randrange(n)]
        boots.append(s / n)
    boots.sort(); lo, hi = boots[int(.025 * n_boot)], boots[int(.975 * n_boot) - 1]
    fa = [a[i][0] for i in ids]; fb = [b[i][0] for i in ids]
    bb = sum(1 for x, y in zip(fa, fb) if x and not y); cc = sum(1 for x, y in zip(fa, fb) if y and not x)
    return {"n": n, "a": 100 * sum(ma) / n, "b": 100 * sum(mb) / n, "diff": 100 * diff, "ci95": [100 * lo, 100 * hi],
            "mcnemar_b_only_A": bb, "mcnemar_c_only_B": cc, "mcnemar_p": mcnemar_exact(bb, cc)}
def fmt(s): return f"{s['a']:.1f} -> {s['b']:.1f}  diff {s['diff']:+.1f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}]  McNemar {s['mcnemar_b_only_A']}/{s['mcnemar_c_only_B']} p={s['mcnemar_p']:.3g}  (n={s['n']})"
