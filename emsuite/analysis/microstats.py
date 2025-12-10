# emsuite/analysis/microstats.py
from __future__ import annotations

from typing import Iterable, List, Dict, Tuple, Optional
import math
import random

from emsuite.core.graph import DiGraph
from emsuite.core.projection import find_diamonds
from emsuite.analysis.micro_profile import MicroProfile
from emsuite.analysis.reviewer_stats import pmf_from_samples


def _cycle_fraction_raw(g: DiGraph) -> float:
    verts = list(g.vertices())
    n = len(verts)
    if n == 0:
        return 0.0
    dag, comp = g.condensation()
    comp_sizes: Dict[int, int] = {}
    for v, c in comp.items():
        comp_sizes[int(c)] = comp_sizes.get(int(c), 0) + 1
    nodes_in_cycles = sum(sz for sz in comp_sizes.values() if sz > 1)
    return float(nodes_in_cycles) / float(n)


def _diamond_fraction_on_dag(dag: DiGraph) -> float:
    verts = list(dag.vertices())
    n = len(verts)
    if n == 0:
        return 0.0
    diamonds = find_diamonds(dag)
    if not diamonds:
        return 0.0
    nodes = set()
    for d in diamonds:
        nodes.add(d.i)
        nodes.add(d.v)
        nodes.add(d.w)
        nodes.add(d.x)
    return float(len(nodes)) / float(n)


def _avg_degrees(dag: DiGraph) -> Tuple[float, float]:
    verts = list(dag.vertices())
    n = len(verts)
    if n == 0:
        return (0.0, 0.0)
    out_sum = sum(dag.out_degree(v) for v in verts)
    in_sum = sum(dag.in_degree(v) for v in verts)
    return (out_sum / n, in_sum / n)


def _pred_overlap_mean(dag: DiGraph, *, max_pairs: int = 200, seed: int = 0) -> float:
    """
    Very lightweight: among nodes at same depth, sample pairs and compute
    Jaccard overlap of predecessor sets.
    """
    depths = dag.depth_map()
    by_depth: Dict[int, List[int]] = {}
    for v, d in depths.items():
        by_depth.setdefault(int(d), []).append(v)

    rng = random.Random(seed)
    pairs: List[Tuple[int, int]] = []
    for d, nodes in by_depth.items():
        if len(nodes) < 2:
            continue
        # sample a few pairs from this depth
        for _ in range(min(max_pairs, len(nodes) * 2)):
            a = rng.choice(nodes)
            b = rng.choice(nodes)
            if a != b:
                pairs.append((a, b))
    if not pairs:
        return 0.0

    overlaps: List[float] = []
    for a, b in pairs[:max_pairs]:
        pa = set(dag.predecessors(a))
        pb = set(dag.predecessors(b))
        if not pa and not pb:
            overlaps.append(1.0)
            continue
        inter = len(pa & pb)
        uni = len(pa | pb)
        overlaps.append(inter / uni if uni else 0.0)

    return float(sum(overlaps) / len(overlaps)) if overlaps else 0.0


def infer_micro_stats_from_graphs(
    graphs: Iterable[DiGraph],
    *,
    seed: int = 0,
    use_condensation: bool = True,
) -> MicroProfile:
    """
    Upgrade-5 micro→macro bridge.

    Everything here is “measured from micro.” No tuning.
    """
    graphs = list(graphs)
    if not graphs:
        return MicroProfile(
            avg_out_degree=0.0,
            avg_in_degree=0.0,
            cycle_fraction=0.0,
            n_scc_mean=0.0,
            diamond_fraction=0.0,
            depth_pmf={},
            in_degree_pmf={},
            out_degree_pmf={},
            edge_span_pmf={},
            pred_overlap_mean=0.0,
        )

    all_depths: List[int] = []
    all_in: List[int] = []
    all_out: List[int] = []
    all_spans: List[int] = []

    avg_outs: List[float] = []
    avg_ins: List[float] = []
    cyc_fracs: List[float] = []
    n_sccs: List[int] = []
    dia_fracs: List[float] = []
    overlaps: List[float] = []

    for idx, g in enumerate(graphs):
        dag, comp = g.condensation()
        n_sccs.append(len(list(dag.vertices())))
        cyc_fracs.append(_cycle_fraction_raw(g))

        use_dag = dag if use_condensation else g
        avg_out, avg_in = _avg_degrees(use_dag)
        avg_outs.append(avg_out)
        avg_ins.append(avg_in)

        dia_fracs.append(_diamond_fraction_on_dag(dag))

        depths = dag.depth_map()
        for v, d in depths.items():
            all_depths.append(int(d))
            all_in.append(int(dag.in_degree(v)))
            all_out.append(int(dag.out_degree(v)))

        # edge spans in condensation DAG
        for u in dag.vertices():
            du = depths.get(u, 0)
            for v in dag.successors(u):
                dv = depths.get(v, du + 1)
                span = max(1, int(dv) - int(du))
                all_spans.append(span)

        overlaps.append(_pred_overlap_mean(dag, seed=seed + idx * 9973))

    def _mean(xs: List[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return MicroProfile(
        avg_out_degree=_mean(avg_outs),
        avg_in_degree=_mean(avg_ins),
        cycle_fraction=_mean(cyc_fracs),
        n_scc_mean=_mean([float(x) for x in n_sccs]),
        diamond_fraction=_mean(dia_fracs),
        depth_pmf=pmf_from_samples(all_depths),
        in_degree_pmf=pmf_from_samples(all_in),
        out_degree_pmf=pmf_from_samples(all_out),
        edge_span_pmf=pmf_from_samples(all_spans) or {1: 1.0},
        pred_overlap_mean=_mean(overlaps),
    )
