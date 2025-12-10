# emsuite/physics/geometry_paper.py
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from emsuite.core.graph import DiGraph, Vertex


def _stable_key(x: Any) -> Tuple[str, str]:
    # Deterministic across runs as long as str(x) is stable (ints/strings are ideal).
    return (type(x).__name__, str(x))


def _list_vertices(g: DiGraph) -> List[Vertex]:
    return list(g.vertices())


def _iter_edges(g: DiGraph) -> Iterable[Tuple[Vertex, Vertex]]:
    for u in g.vertices():
        for v in g.successors(u):
            yield (u, v)


def _condensation_unpack(g: DiGraph) -> Tuple[DiGraph, Optional[Mapping[Vertex, Any]]]:
    """
    Robustly unpack DiGraph.condensation() across schema drift.

    Expected common shapes:
      (dag, scc_of)
      (dag, scc_of, ...)
    """
    res = g.condensation()
    if isinstance(res, tuple):
        if len(res) >= 2:
            dag = res[0]
            scc_of = res[1]
            if isinstance(dag, DiGraph) and isinstance(scc_of, Mapping):
                return dag, scc_of
            if isinstance(dag, DiGraph):
                # Sometimes the second return isn't a mapping; be defensive.
                return dag, None
    # Fallback: treat g as already-condensed DAG
    return g, None


def _dag_depths_longest_path(dag: DiGraph) -> Dict[Vertex, int]:
    """
    Depths on a DAG using longest-path-from-sources layering.
    For a pure DAG, this is stable and matches typical "time coordinate" usage.
    """
    verts = list(dag.vertices())
    if not verts:
        return {}

    indeg = {v: dag.in_degree(v) for v in verts}
    q = [v for v in verts if indeg[v] == 0]
    # deterministic queue order
    q.sort(key=_stable_key)

    depth: Dict[Vertex, int] = {v: 0 for v in q}

    # Kahn topo, while propagating max depth
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = depth.get(u, 0)
        succs = list(dag.successors(u))
        succs.sort(key=_stable_key)
        for w in succs:
            # longest-path depth
            depth[w] = max(depth.get(w, 0), du + 1)
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)

    # Any leftover vertices (shouldn't happen for DAG) get depth 0
    for v in verts:
        depth.setdefault(v, 0)
    return depth


# -------------------------
# Paper geometry definitions
# -------------------------

def V1(g: DiGraph, v: Vertex) -> int:
    """Def 10.3-like: V1(v) = |Pred(v)|."""
    return int(g.in_degree(v))


def kappa(g: DiGraph, i: Vertex, j: Vertex) -> int:
    """Def 10.5-like: κ(i→j) = V1(j) - V1(i)."""
    return int(V1(g, j) - V1(g, i))


def rho_mem_min_depth_layer(g: DiGraph) -> Dict[Vertex, int]:
    """
    Def 10.7 (as used in tests):
    On the minimal-depth layer D0 (in the condensation DAG), set:
      rho_mem(v) = deg⁺(v) - 1
    Elsewhere rho_mem(v) = 0.
    Returns mapping on original vertices.
    """
    dag, scc_of = _condensation_unpack(g)
    comp_depth = _dag_depths_longest_path(dag)

    verts = list(g.vertices())
    if not verts:
        return {}

    # If condensation gave component labels, map vertex->component-depth;
    # otherwise treat vertices as already in dag.
    if scc_of is not None:
        v_depth = {v: comp_depth.get(scc_of[v], 0) for v in verts if v in scc_of}
        # vertices not in mapping (shouldn't happen) -> 0
        for v in verts:
            v_depth.setdefault(v, 0)
    else:
        v_depth = {v: comp_depth.get(v, 0) for v in verts}

    min_depth = min(v_depth.values()) if v_depth else 0

    rho: Dict[Vertex, int] = {}
    for v in verts:
        if v_depth.get(v, 0) == min_depth:
            rho[v] = int(g.out_degree(v) - 1)
        else:
            rho[v] = 0
    return rho


def block_averages(g: DiGraph, R: int = 1) -> Dict[str, Any]:
    """
    Def 10.12-like "block averages" at scale R, returning a metrics dict
    (paper tests at least expect 'avg_kappa' key).

    We compute on the condensation DAG to avoid SCC pathologies:
      - compute condensation DAG and its depths
      - select edges (u→v) whose source depth satisfies depth(u) ≡ 0 (mod R)
      - average κ(u→v) over those edges
    """
    R = int(R)
    if R <= 0:
        raise ValueError("R must be >= 1")

    dag, _ = _condensation_unpack(g)
    depths = _dag_depths_longest_path(dag)

    kappas: List[float] = []
    by_src_depth: Dict[int, List[float]] = defaultdict(list)

    for u, v in _iter_edges(dag):
        du = int(depths.get(u, 0))
        if du % R != 0:
            continue
        kk = float(kappa(dag, u, v))
        kappas.append(kk)
        by_src_depth[du].append(kk)

    def _mean(xs: Sequence[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    # Keep the old “per-depth” view too, but under a stable key.
    avg_by_depth = {d: _mean(xs) for d, xs in sorted(by_src_depth.items(), key=lambda kv: kv[0])}

    out: Dict[str, Any] = {
        "R": R,
        "n_edges": int(len(kappas)),
        "avg_kappa": _mean(kappas),
        "avg_abs_kappa": _mean([abs(x) for x in kappas]) if kappas else 0.0,
        "avg_kappa_by_source_depth": avg_by_depth,
    }
    return out


def alpha_from_g_star(g_star: float, D: float = 1.0, q: float = 1.0) -> float:
    """
    Prop D.10 / normalization: α = π*g / (9*D^2*q)
    """
    g_star = float(g_star)
    D = float(D)
    q = float(q)
    if D == 0.0 or q == 0.0:
        raise ValueError("D and q must be nonzero")
    return float(math.pi * g_star / (9.0 * (D ** 2) * q))
