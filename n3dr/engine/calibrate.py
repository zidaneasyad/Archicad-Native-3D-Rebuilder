"""How often is the engine right when it says 0.9? (docs/ENGINE.md, "Confidence against known answers")

A known answer = the tools a PERSON used for a part (a hand model, a tool picked in the preview). Elements the engine built itself
are no answers: scoring against them is the engine marking its own work.

    pairs = [(confidence, right)]        one per part with a known answer
    c = fit(pairs)                       a curve that never goes down (isotonic), pulled towards the average where answers are few
    chance(c, 0.93)                      (expected share right, the share it is at least: 95 % sure)
    safe_line(c["pairs"], 0.90)          lowest confidence above which at least 90 % is right (95 % sure), or None

The curve is about the TOOL. Whether the SHAPE is right needs no curve: it is measured against the source (coverage.py).
"""
from __future__ import annotations

from math import comb

import numpy as np

PRIOR = 4.0              # a group of answers counts as this many average ones extra: 3 out of 3 is not yet 100 %
SURE = 0.95


def lower(right: int, n: int, sure: float = SURE) -> float:
    """The share right is at least this, `sure` sure (Clopper-Pearson, one-sided)."""
    if right == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        tail = sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(right, n + 1))
        lo, hi = (p, hi) if tail < 1 - sure else (lo, p)
    return lo


def fit(pairs) -> dict:
    P = sorted((float(c), bool(r)) for c, r in pairs)
    if not P:
        return {"pairs": [], "steps": []}
    mean = sum(r for _, r in P) / len(P)
    g = []                                                      # [lowest conf, highest conf, right, n], pooled until it rises
    for c, r in P:
        g.append([c, c, int(r), 1])
        while len(g) > 1 and (g[-2][2] / g[-2][3] >= g[-1][2] / g[-1][3] or g[-2][1] == g[-1][0]):
            b = g.pop()
            g[-1] = [g[-1][0], b[1], g[-1][2] + b[2], g[-1][3] + b[3]]
    steps = [{"from": a, "to": b, "right": k, "n": n, "chance": (k + PRIOR * mean) / (n + PRIOR), "at_least": lower(k, n)}
             for a, b, k, n in g]
    return {"pairs": [[c, r] for c, r in P], "steps": steps}


def chance(cal: dict, conf: float):
    """(expected share right, at least) at this confidence, or None without answers."""
    if not cal.get("steps"):
        return None
    S = cal["steps"]
    x = [v for s in S for v in (s["from"], s["to"])]
    f = lambda key: float(np.interp(conf, x, [s[key] for s in S for _ in (0, 1)]))
    return f("chance"), f("at_least")


def safe_line(pairs, want=0.90):
    P = sorted(((float(c), bool(r)) for c, r in pairs), reverse=True)
    best, k = None, 0
    for n, (c, r) in enumerate(P, 1):
        k += r
        if (n == len(P) or P[n][0] < c) and lower(k, n) >= want:
            best = c
    return best


def check(pairs) -> dict:
    """Leave one answer out, predict it from the others. Brier score (0 = perfect) of the plain confidence, of the curve and
    of simply always saying the average."""
    P = [(float(c), bool(r)) for c, r in pairs]
    raw, cur, avg = [], [], []
    for i, (c, r) in enumerate(P):
        rest = P[:i] + P[i + 1:]
        raw.append((c - r) ** 2)
        cur.append((chance(fit(rest), c)[0] - r) ** 2)
        avg.append((sum(x for _, x in rest) / len(rest) - r) ** 2)
    return {"confidence": float(np.mean(raw)), "curve": float(np.mean(cur)), "average": float(np.mean(avg))}
