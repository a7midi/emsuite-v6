from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar


def _stable_key(x: Any) -> tuple[str, str]:
    return (type(x).__name__, str(x))


def _iter_vertices(g: DiGraph) -> List[Vertex]:
    return list(g.vertices())


def _succ(g: DiGraph, v: Vertex) -> List[Vertex]:
    return list(g.successors(v))


def _pred(g: DiGraph, v: Vertex) -> List[Vertex]:
    return list(g.predecessors(v))


def _in_degree(g: DiGraph, v: Vertex) -> int:
    f = getattr(g, "in_degree", None)
    if callable(f):
        return int(f(v))
    return len(_pred(g, v))


def _out_degree(g: DiGraph, v: Vertex) -> int:
    f = getattr(g, "out_degree", None)
    if callable(f):
        return int(f(v))
    return len(_succ(g, v))


def condensation_depths(g: DiGraph) -> tuple[DiGraph, Mapping[Vertex, Any], Dict[Any, int], Dict[Vertex, int]]:
    """
    Compute condensation DAG, SCC id map, component depths, and vertex depths.

    Returns:
      (dag, scc_of, comp_depth, vertex_depth)

    Depth is the longest-path layering from sources in the condensation DAG.
    """
    cond = g.condensation()
    dag = cond[0]
    scc_of = cond[1]

    comps = list(dag.vertices())
    comp_depth: Dict[Any, int] = {c: 0 for c in comps}
    if not comps:
        return dag, scc_of, comp_depth, {}

    # Kahn topo order (deterministically ordered)
    indeg = {c: _in_degree(dag, c) for c in comps}
    q = deque(sorted([c for c in comps if indeg[c] == 0], key=_stable_key))
    topo: List[Any] = []
    while q:
        c = q.popleft()
        topo.append(c)
        for s in sorted(_succ(dag, c), key=_stable_key):
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)

    for c in topo:
        for s in _succ(dag, c):
            comp_depth[s] = max(comp_depth.get(s, 0), comp_depth.get(c, 0) + 1)

    vdepth: Dict[Vertex, int] = {}
    for v in _iter_vertices(g):
        cid = scc_of[v]
        vdepth[v] = int(comp_depth.get(cid, 0))

    return dag, scc_of, comp_depth, vdepth


def sigma(gr: Grammar, d: Vertex) -> int:
    r"""
    σ(d) per Def 8.1-like max-fiber slice:

      σ(d) = max_{y} max_{pred index j} max_{context on other coords}
             #{a_j : λ_d(context with coord j=a_j) = y}

    For tiny alphabets, exact by table scan.
    """
    rule = gr.rules[d]
    preds = list(rule.preds)

    if not preds:
        return 1

    table = rule.table
    if not table:
        return 1

    k = len(preds)
    best = 1

    for j in range(k):
        # context -> output -> count
        counts: Dict[Tuple[Any, ...], Dict[Any, int]] = defaultdict(lambda: defaultdict(int))
        for inp, out in table.items():
            ctx = tuple(inp[:j] + inp[j + 1 :])
            counts[ctx][out] += 1

        for ctx_map in counts.values():
            for c in ctx_map.values():
                if c > best:
                    best = c

    return int(best)


def _hidden_frontier_vertices(gr: Grammar, visible: Set[Vertex]) -> Set[Vertex]:
    """
    Hidden frontier for c0/kappa0: hidden vertices that have at least one *visible*
    successor. If none exist, the one-step visible image can be singleton and the
    safe lower bound is c0=0.
    """
    V = set(gr.graph.vertices())
    H = V - visible
    if not H:
        return set()
    frontier = {h for h in H if any(s in visible for s in gr.graph.successors(h))}
    return frontier


def kappa0(gr: Grammar, visible: Set[Vertex]) -> int:
    """
    κ0(P) based on the minimal-depth hidden frontier that actually influences O.
    """
    frontier = _hidden_frontier_vertices(gr, visible)
    if not frontier:
        return 1

    _, _, _, vdepth = condensation_depths(gr.graph)
    min_depth = min(vdepth[h] for h in frontier)
    Hmin = [h for h in frontier if vdepth[h] == min_depth]

    k0 = 1
    for h in Hmin:
        for d in gr.graph.successors(h):
            if d in visible:
                k0 = max(k0, sigma(gr, d))
    return int(max(1, k0))


def c0(gr: Grammar, visible: Set[Vertex]) -> int:
    r"""
    c0(P) for the one-step proxy:

      c0(P) = min_{h in Hmin} ceil(log2(|A_h| / κ0(P))) clamped at >= 0

    If no hidden node reaches the visible set in one step, return 0.
    """
    frontier = _hidden_frontier_vertices(gr, visible)
    if not frontier:
        return 0

    _, _, _, vdepth = condensation_depths(gr.graph)
    min_depth = min(vdepth[h] for h in frontier)
    Hmin = [h for h in frontier if vdepth[h] == min_depth]

    k0 = kappa0(gr, visible)
    best: int | None = None
    for h in Hmin:
        Ah = len(gr.alphabets[h])
        if Ah <= 0:
            continue
        ratio = Ah / float(k0)
        if ratio <= 1.0:
            c = 0
        else:
            c = int(math.ceil(math.log2(ratio)))
        c = max(0, c)
        best = c if best is None else min(best, c)

    return int(best or 0)


def reachable_next_visibles(
    gr: Grammar, visible: Sequence[Vertex], x: Sequence[Any]
) -> Set[Tuple[Any, ...]]:
    """
    Λ(x): set of next-visible configurations reachable in one tick
    given current visible assignment x and *all* hidden assignments.
    Intended for tiny graphs (exponential in hidden count).
    """
    O = list(visible)
    if len(O) != len(x):
        raise ValueError("visible and x must have same length")

    V = list(gr.graph.vertices())
    V_sorted = sorted(V, key=_stable_key)

    Oset = set(O)
    H = [v for v in V_sorted if v not in Oset]

    # Build visible assignment
    vis_map: Dict[Vertex, Any] = {v: xv for v, xv in zip(O, x)}

    # enumerate hidden assignments
    alphs = [tuple(gr.alphabets[h]) for h in H]
    sup: Set[Tuple[Any, ...]] = set()

    if not H:
        ns = gr.update(vis_map)
        sup.add(tuple(ns[v] for v in O))
        return sup

    for hs in itertools.product(*alphs):
        state = dict(vis_map)
        for h, hv in zip(H, hs):
            state[h] = hv
        ns = gr.update(state)
        sup.add(tuple(ns[v] for v in O))

    return sup


def transfer_support(gr: Grammar, visible: Sequence[Vertex], x: Sequence[Any]) -> Set[Tuple[Any, ...]]:
    """Support of ν_x^{t+1}: exactly Λ(x) in this finite, deterministic setting."""
    return reachable_next_visibles(gr, visible, x)


def L(gr: Grammar, visible: Sequence[Vertex], f: Callable[[Tuple[Any, ...]], float], x: Sequence[Any]) -> float:
    """
    Transfer operator (Def 8.9 style): uniform average over Λ(x).
    """
    sup = transfer_support(gr, visible, x)
    if not sup:
        return 0.0
    return float(sum(f(y) for y in sup) / float(len(sup)))


def L1_is_1(gr: Grammar, visible: Sequence[Vertex], x: Sequence[Any]) -> bool:
    """Sanity: L(1)=1 if Λ(x) nonempty; 0 otherwise."""
    sup = transfer_support(gr, visible, x)
    if not sup:
        return True

    def one(_y: Tuple[Any, ...]) -> float:
        return 1.0

    return abs(L(gr, visible, one, x) - 1.0) < 1e-12


def one_step_entropy_increment(gr: Grammar, visible: Sequence[Vertex], x: Sequence[Any]) -> float:
    """ΔS(x) := log2 |Λ(x)| (one-step proxy used in tests)."""
    sup = transfer_support(gr, visible, x)
    n = len(sup)
    if n <= 1:
        return 0.0
    return float(math.log2(float(n)))
