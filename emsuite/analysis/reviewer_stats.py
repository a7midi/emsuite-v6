# emsuite/analysis/reviewer_stats.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar
import math
import random

T = TypeVar("T")


def mean(xs: Sequence[float]) -> Optional[float]:
    return (sum(xs) / len(xs)) if xs else None


def stdev(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)


def stderr(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    s = stdev(xs)
    assert s is not None
    return s / math.sqrt(len(xs))


def normalize_pmf(pmf: Dict[int, float]) -> Dict[int, float]:
    if not pmf:
        return {}
    s = sum(float(v) for v in pmf.values())
    if s <= 0:
        return {}
    return {int(k): float(v) / s for k, v in pmf.items()}


def pmf_from_samples(samples: Iterable[int]) -> Dict[int, float]:
    counts: Dict[int, int] = {}
    total = 0
    for x in samples:
        counts[int(x)] = counts.get(int(x), 0) + 1
        total += 1
    if total == 0:
        return {}
    return normalize_pmf({k: v for k, v in counts.items()})


def sample_from_pmf(rng: random.Random, pmf: Dict[int, float], default: int = 0) -> int:
    pmf = normalize_pmf(pmf)
    if not pmf:
        return int(default)
    r = rng.random()
    c = 0.0
    for k in sorted(pmf.keys()):
        c += pmf[k]
        if r <= c:
            return int(k)
    return int(sorted(pmf.keys())[-1])


def bootstrap_ci(
    xs: Sequence[float],
    *,
    seed: int = 0,
    n_resamples: int = 2000,
    alpha: float = 0.05,
) -> Optional[Tuple[float, float]]:
    """
    Percentile bootstrap CI for the mean.
    """
    if not xs:
        return None
    rng = random.Random(seed)
    n = len(xs)
    means: List[float] = []
    for _ in range(n_resamples):
        samp = [xs[rng.randrange(n)] for _ in range(n)]
        m = sum(samp) / n
        means.append(m)
    means.sort()
    lo_idx = int((alpha / 2) * n_resamples)
    hi_idx = int((1 - alpha / 2) * n_resamples) - 1
    lo_idx = max(0, min(lo_idx, n_resamples - 1))
    hi_idx = max(0, min(hi_idx, n_resamples - 1))
    return (means[lo_idx], means[hi_idx])
