"""Scores for searches and replays. They use ranks and percentiles, which no agent ever sees."""
from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

TARGETS = (0.25, 0.10, 0.05, 0.01)


def best_so_far(values: Sequence[float], better=min) -> list[float]:
    out = []
    for v in values:
        out.append(v if not out else better(out[-1], v))
    return out


def a_post(ranks: Sequence[int], n: int) -> float:
    """How early a search reaches the top 25, 10, 5 and 1% of the space: the share of (step, target)
    pairs, over every step after the shared first one, at which the best rank so far is inside the target."""
    best = best_so_far(ranks)[1:]
    ceilings = [math.ceil(q * n) for q in TARGETS]
    return sum(r <= c for r in best for c in ceilings) / (len(best) * len(ceilings))


def disagreement(a: Sequence, b: Sequence) -> float:
    """Share of cross pairs (one answer from each list) that differ."""
    return sum(x != y for x in a for y in b) / (len(a) * len(b))


def self_disagreement(a: Sequence) -> float:
    pairs = list(itertools.combinations(a, 2))
    return sum(x != y for x, y in pairs) / len(pairs)


def delta_div(text: Sequence, vision: Sequence) -> float:
    """Disagreement between presentations, minus the disagreement within each presentation."""
    return disagreement(text, vision) - 0.5 * (self_disagreement(text) + self_disagreement(vision))


def delta_div_p(states: list[tuple[list, list]], n: int = 10_000, seed: int = 0) -> float:
    """One-sided p for mean delta_div > 0, relabelling answers within each state."""
    observed = np.mean([delta_div(t, v) for t, v in states])
    rng, null = np.random.default_rng(seed), np.zeros(n)
    for t, v in states:
        pool, k = t + v, len(t)
        table = np.array([delta_div([pool[i] for i in idx], [pool[i] for i in range(len(pool)) if i not in idx])
                          for idx in map(set, itertools.combinations(range(len(pool)), k))])
        null += table[rng.integers(0, len(table), n)]
    null /= len(states)
    return float(((null >= observed - 1e-12).sum() + 1) / (n + 1))


def clustered(values: dict[str, list[float]], n: int = 10_000, seed: int = 0) -> dict:
    """Mean over all values, a 95% bootstrap CI that resamples clusters, and a two-sided sign-flip p.
    A cluster is one starting state, whose comparisons are not independent."""
    sums = np.array([sum(v) for v in values.values()])
    counts = np.array([len(v) for v in values.values()])
    est = sums.sum() / counts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n, len(sums)))
    lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
    flips = rng.choice([-1.0, 1.0], (n, len(sums)))
    p = float((np.abs((flips * sums).sum(1) / counts.sum()) >= abs(est) - 1e-12).mean())
    return {"mean": float(est), "ci": [float(lo), float(hi)], "p": p}


T_975 = {4: 2.776445, 5: 2.570582}  # Student t quantiles for the 5 and 6 open-ended pairs


def paired(diffs: Sequence[float]) -> dict:
    """Mean difference over few matched pairs, its t interval, and an exact two-sided sign-flip p."""
    d = np.asarray(diffs, float)
    half = T_975[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    flips = np.array(list(itertools.product((-1, 1), repeat=len(d))))
    p = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
    return {"mean": float(d.mean()), "ci": [float(d.mean() - half), float(d.mean() + half)], "p": p}
