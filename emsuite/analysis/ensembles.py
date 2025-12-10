# emsuite/analysis/ensembles.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import math
import random

from emsuite.core.graph import DiGraph
from emsuite.analysis.micro_profile import MicroProfile
from emsuite.analysis.reviewer_stats import sample_from_pmf

__all__ = [
    "macro_dag_from_micro_profile",
    "macro_dag_from_micro_stats",
]


def _normalize_pmf(pmf: Dict[int, float], *, default_key: int = 0) -> Dict[int, float]:
    if not pmf:
        return {default_key: 1.0}
    total = float(sum(pmf.values()))
    if total <= 0:
        return {default_key: 1.0}
    return {int(k): float(v) / total for k, v in pmf.items()}


def _sample_from_pmf(rng: random.Random, pmf: Dict[int, float], default: int = 0) -> int:
    pmf = _normalize_pmf({int(k): float(p) for k, p in (pmf or {}).items()}, default_key=default)
    r = rng.random()
    c = 0.0
    items = sorted(pmf.items())
    for k, p in items:
        c += float(p)
        if r <= c:
            return int(k)
    return int(items[-1][0])


def _sample_poisson(rng: random.Random, lam: float) -> int:
    # Knuth sampler; fine for small/medium lam
    if lam <= 0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


def macro_dag_from_micro_profile(profile: MicroProfile, N: int, seed: int = 0) -> DiGraph:
    """
    Distribution-matching macro DAG generator informed by micro profile:
      - sample node depths from depth_pmf
      - sample per-node in-degrees from in_deg_pmf
      - sample edge spans (depth differences) from edge_span_pmf
      - enforce DAG by connecting only from smaller depth -> larger depth
    """
    rng = random.Random(seed)
    g = DiGraph()
    if N <= 0:
        return g

    for v in range(N):
        g.add_vertex(v)

    depth_pmf = _normalize_pmf(profile.depth_pmf or {0: 0.5, 1: 0.5}, default_key=0)
    depths: List[int] = [_sample_from_pmf(rng, depth_pmf, default=0) for _ in range(N)]
    if 0 not in depths:
        depths[0] = 0

    by_depth: Dict[int, List[int]] = {}
    for v, d in enumerate(depths):
        by_depth.setdefault(int(d), []).append(v)

    depth_levels = sorted(by_depth.keys())

    earlier: Dict[int, List[int]] = {}
    running: List[int] = []
    for d in depth_levels:
        earlier[d] = list(running)
        running.extend(by_depth[d])

    in_pmf = _normalize_pmf(profile.in_deg_pmf or {0: 0.4, 1: 0.6}, default_key=1)
    span_pmf = _normalize_pmf(profile.edge_span_pmf or {1: 1.0}, default_key=1)

    for d in depth_levels:
        if d == 0:
            continue
        preds_all = earlier[d]
        if not preds_all:
            continue

        for v in by_depth[d]:
            kin = max(0, int(_sample_from_pmf(rng, in_pmf, default=1)))
            kin = min(kin, len(preds_all))
            if kin == 0:
                continue

            chosen = set()
            for _ in range(kin):
                span = max(1, int(_sample_from_pmf(rng, span_pmf, default=1)))
                src_depth = max(0, d - span)

                candidates = by_depth.get(src_depth, []) or preds_all

                for _try in range(50):
                    u = rng.choice(candidates)
                    if u != v and u not in chosen and depths[u] < depths[v]:
                        chosen.add(u)
                        g.add_edge(u, v)
                        break

    return g


def macro_dag_from_micro_stats(micro: Any, N: int, seed: int = 0) -> DiGraph:
    """
    Lightweight macro DAG generator informed by micro stats.

    Preference order:
      - micro.in_degree_pmf (if present)
      - else Poisson(mean=micro.avg_in_degree)

    Always enforces DAG by index order: edges only from u<v.
    """
    rng = random.Random(seed)
    g = DiGraph()
    if N <= 0:
        return g

    for v in range(N):
        g.add_vertex(v)

    in_pmf: Dict[int, float] = getattr(micro, "in_degree_pmf", {}) or {}
    in_pmf = _normalize_pmf({int(k): float(p) for k, p in in_pmf.items()}, default_key=1)
    lam = float(getattr(micro, "avg_in_degree", 1.0) or 1.0)

    for v in range(N):
        available = list(range(v))
        if not available:
            continue

        if in_pmf:
            kin = _sample_from_pmf(rng, in_pmf, default=int(round(lam)))
        else:
            kin = _sample_poisson(rng, lam)

        kin = max(0, int(kin))
        kin = min(kin, len(available))
        if kin == 0:
            continue

        for u in rng.sample(available, kin):
            g.add_edge(u, v)

    return g
