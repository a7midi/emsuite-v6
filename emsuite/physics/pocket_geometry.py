from __future__ import annotations

"""emsuite.physics.pocket_geometry

Operational / observer-network geometry.

The paper's "spacetime" claims are observer-relative: geometry emerges inside
(and between) persistent pockets after Cons + closure, not necessarily in the
raw substrate condensation DAG itself.

This module builds a *pocket graph* G_obs whose nodes are persistent pockets and
whose edges capture simple operational relations:

  - influence edges: P -> Q if any u∈P causally influences any v∈Q (u -> v edge)
  - fusion edges:   P -> Fuse(P ∪ Q) (and Q -> Fuse(P ∪ Q)) for pocket pairs

The resulting directed graph can then be condensed to a DAG and analyzed using
the same cone / ball growth tools as substrate graphs.

We provide a small, robust "ball" dimension estimator (|B(r)| growth) because
it is closer to the paper's log|B(r)| / log r framing and is stable on small
graphs.
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar
from emsuite.physics.observers import fuse

from emsuite.physics.pockets import Pocket, _sorted_vertices  # type: ignore


@dataclass(frozen=True)
class PocketGraph:
    graph: DiGraph
    pockets: Dict[int, Pocket]  # id -> vertex set

    def pocket_id(self, pocket: Pocket) -> int:
        for k, v in self.pockets.items():
            if v == pocket:
                return k
        raise KeyError("pocket not found")


def build_pocket_graph(
    grammar: Grammar,
    pockets: Sequence[Pocket],
    *,
    include_influence_edges: bool = True,
    include_fusion_edges: bool = True,
    include_inclusion_edges: bool = False,
    add_missing_fusions: bool = False,
    max_fusion_pairs: Optional[int] = None,
) -> PocketGraph:
    """Build a pocket graph G_obs from a list of pocket vertex-sets.

    Deterministic: pockets are assigned ids in sorted order (by size, then lex).
    """
    # Deduplicate and canonicalize ordering.
    uniq: List[Pocket] = sorted(set(pockets), key=lambda P: (len(P), _sorted_vertices(P)))

    pockets_by_id: Dict[int, Pocket] = {i: p for i, p in enumerate(uniq)}
    id_of: Dict[Pocket, int] = {p: i for i, p in pockets_by_id.items()}

    G = DiGraph()
    for i in pockets_by_id:
        G.add_vertex(i)

    if include_influence_edges:
        # Map vertex -> list of pocket ids containing it
        v2ps: Dict[Vertex, List[int]] = {}
        for pid, P in pockets_by_id.items():
            for v in P:
                v2ps.setdefault(v, []).append(pid)

        for u in grammar.graph.vertices():
            for v in grammar.graph.successors(u):
                pu = v2ps.get(u, [])
                pv = v2ps.get(v, [])
                for i in pu:
                    for j in pv:
                        if i != j:
                            G.add_edge(i, j)

    if include_inclusion_edges:
        # Edges along subset relation (not transitively reduced).
        items = list(pockets_by_id.items())
        for i, Pi in items:
            Si = set(Pi)
            for j, Pj in items:
                if i == j:
                    continue
                Sj = set(Pj)
                if Si.issubset(Sj):
                    G.add_edge(i, j)

    if include_fusion_edges:
        # Optionally close under fusion for discovered pairs.
        pair_count = 0
        pids = list(pockets_by_id.keys())
        for a_i, i in enumerate(pids):
            Pi = set(pockets_by_id[i])
            for j in pids[a_i + 1 :]:
                if max_fusion_pairs is not None and pair_count >= int(max_fusion_pairs):
                    break
                Pj = set(pockets_by_id[j])
                fused: Pocket = frozenset(fuse(grammar, Pi | Pj))
                pair_count += 1
                if fused not in id_of:
                    if not add_missing_fusions:
                        continue
                    new_id = len(pockets_by_id)
                    pockets_by_id[new_id] = fused
                    id_of[fused] = new_id
                    G.add_vertex(new_id)
                    pids.append(new_id)  # allow future fusions with new pocket
                k = id_of[fused]
                if k != i:
                    G.add_edge(i, k)
                if k != j:
                    G.add_edge(j, k)
            if max_fusion_pairs is not None and pair_count >= int(max_fusion_pairs):
                break

    return PocketGraph(graph=G, pockets=pockets_by_id)


def pocket_graph_condensation(pg: PocketGraph) -> Tuple[DiGraph, Dict[int, int]]:
    """Return condensation DAG of pocket graph + mapping pocket_id -> scc_id."""
    dag, scc_of = pg.graph.condensation()
    return dag, scc_of


def _past_ball_sizes(g: DiGraph, target: Vertex, r_values: Sequence[int]) -> List[int]:
    """|B^-(r)| for r in r_values: nodes within r predecessor steps of target."""
    r_values = [int(r) for r in r_values]
    if not r_values:
        return []
    max_r = max(r_values)
    visited: Set[Vertex] = {target}
    frontier: Set[Vertex] = {target}
    sizes_by_r: Dict[int, int] = {0: 1}
    for r in range(1, max_r + 1):
        nxt: Set[Vertex] = set()
        for v in frontier:
            for u in g.predecessors(v):
                if u not in visited:
                    visited.add(u)
                    nxt.add(u)
        frontier = nxt
        sizes_by_r[r] = len(visited)
        if not frontier:
            # no more growth; fill the rest
            for rr in range(r + 1, max_r + 1):
                sizes_by_r[rr] = len(visited)
            break
    return [sizes_by_r[r] for r in r_values]


def estimate_cone_dimension_balls(
    dag: DiGraph,
    *,
    r_values: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_targets: int = 16,
    seed: int = 0,
) -> Tuple[float, List[float], Dict[str, object]]:
    """Estimate a cone/ball dimension from |B(r)| growth on a DAG.

    For each randomly chosen target v, compute y_r = log(|B^-(r)|) and fit
      y_r ≈ a + D log(r)
    via least squares slope D.

    Returns (mean_D, per_target_slopes, meta).
    """
    import math, random

    verts = list(dag.vertices())
    if not verts:
        return float("nan"), [], {"n_targets": 0}

    rng = random.Random(int(seed))
    targets = [rng.choice(verts) for _ in range(max(1, int(n_targets)))]

    r_vals = [int(r) for r in r_values if int(r) > 0]
    if not r_vals:
        return float("nan"), [], {"n_targets": len(targets)}

    slopes: List[float] = []
    used = 0
    for t in targets:
        sizes = _past_ball_sizes(dag, t, r_vals)
        # Need at least 2 distinct r points with size>0
        xs = []
        ys = []
        for r, s in zip(r_vals, sizes):
            if s <= 0:
                continue
            xs.append(math.log(float(r)))
            ys.append(math.log(float(s)))
        if len(xs) < 2:
            continue
        # slope = cov(x,y)/var(x)
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        var = sum((x - x_mean) ** 2 for x in xs)
        if var <= 0:
            continue
        slopes.append(cov / var)
        used += 1

    mean_D = sum(slopes) / len(slopes) if slopes else float("nan")
    meta = {"n_targets": len(targets), "used": used, "r_values": list(r_vals)}
    return float(mean_D), slopes, meta


def estimate_pocket_graph_dimension(
    grammar: Grammar,
    pockets: Sequence[Pocket],
    *,
    r_values: Sequence[int] = (1, 2, 3, 4, 5, 6),
    n_targets: int = 16,
    seed: int = 0,
    include_fusion_edges: bool = True,
    include_influence_edges: bool = True,
) -> Tuple[float, Dict[str, object]]:
    """Convenience: build pocket graph, condense to DAG, estimate ball dimension."""
    pg = build_pocket_graph(
        grammar,
        pockets,
        include_fusion_edges=include_fusion_edges,
        include_influence_edges=include_influence_edges,
        add_missing_fusions=False,
    )
    dag, _scc_of = pocket_graph_condensation(pg)
    D, slopes, meta = estimate_cone_dimension_balls(dag, r_values=r_values, n_targets=n_targets, seed=seed)
    meta2 = dict(meta)
    meta2.update({"n_pockets": len(set(pockets)), "n_scc": len(set(_scc_of.values()))})
    return float(D), meta2
