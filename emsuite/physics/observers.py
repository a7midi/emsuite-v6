# emsuite/physics/observers.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import random

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar, LocalRule

# -------------------------
# Essentials / forcing / closure
# -------------------------

def predecessor_closure(graph: DiGraph, S: Set[Vertex]) -> Set[Vertex]:
    """
    PredCl(S): smallest predecessor-closed superset of S.
    """
    out = set(S)
    stack = list(S)
    while stack:
        v = stack.pop()
        for p in graph.predecessors(v):
            if p not in out:
                out.add(p)
                stack.append(p)
    return out


def _essential_indices(rule: LocalRule) -> Set[int]:
    """
    Essential predecessor coordinates per Lem/Def (“exists two inputs differing
    only at that index with different outputs”).
    """
    preds = rule.preds
    k = len(preds)
    if k == 0:
        return set()

    essential: Set[int] = set()

    # For each coordinate i, check if some context of other coords yields two values -> different output.
    for i in range(k):
        # map: context (tuple without coord i) -> seen output for each value at i
        ctx_map: Dict[Tuple[Any, ...], Dict[Any, Any]] = {}
        for inp, out in rule.table.items():
            ctx = inp[:i] + inp[i + 1 :]
            seen = ctx_map.setdefault(ctx, {})
            val_i = inp[i]
            if val_i in seen and seen[val_i] != out:
                essential.add(i)
                break
            seen[val_i] = out

        if i in essential:
            continue

        # additional check: within a context, do differing val_i produce different outputs?
        for ctx, seen in ctx_map.items():
            outs = set(seen.values())
            if len(outs) > 1:
                essential.add(i)
                break

    return essential


def essential_predecessors(grammar: Grammar, v: Vertex) -> Set[Vertex]:
    rule = grammar.rules[v]
    idxs = _essential_indices(rule)
    return {rule.preds[i] for i in idxs}


def forced_closure(grammar: Grammar, S: Set[Vertex]) -> Set[Vertex]:
    """
    Cl(S) = ⋃ Cons^n(S), with:
      PredCl(S)
      Force(X) := {v : Ess(v) ⊆ X}
      Cons(X) := PredCl(X) ∪ Force(X)

    Implemented as least fixed point of the monotone operator.
    """
    g = grammar.graph
    X = predecessor_closure(g, set(S))

    while True:
        add: Set[Vertex] = set()
        for v in g.vertices():
            if v in X:
                continue
            if essential_predecessors(grammar, v).issubset(X):
                add.add(v)

        X2 = predecessor_closure(g, X | add)
        if X2 == X:
            return X
        X = X2


def _ball_undirected(graph: DiGraph, seeds: Set[Vertex], radius: int) -> Set[Vertex]:
    """
    Undirected r-ball around seeds (treat edges as undirected).
    """
    if radius < 0:
        return set()

    dist: Dict[Vertex, int] = {}
    q: List[Vertex] = []
    for s in seeds:
        dist[s] = 0
        q.append(s)

    out = set(seeds)
    while q:
        v = q.pop(0)
        dv = dist[v]
        if dv >= radius:
            continue

        neigh = set(graph.successors(v)) | set(graph.predecessors(v))
        for u in neigh:
            if u not in dist:
                dist[u] = dv + 1
                out.add(u)
                q.append(u)
    return out


@dataclass(frozen=True)
class Observer:
    pocket: Set[Vertex]
    visible: Set[Vertex]
    hidden: Set[Vertex]


class ForcedClosureComputer:
    """
    Small helper so tests can construct once and call closure(S) repeatedly.
    """
    def __init__(self, grammar: Grammar):
        self.grammar = grammar

    def closure(self, S: Set[Vertex]) -> Set[Vertex]:
        return forced_closure(self.grammar, set(S))


# -------------------------
# Fuse and fusion operator (Def 5.11 / Prop 5.14)
# -------------------------

def fuse(grammar: Grammar, seed: Set[Vertex]) -> Set[Vertex]:
    """
    Fuse(seed): connected component of Cl(seed) containing seed,
    with connectivity in underlying undirected graph.
    """
    g = grammar.graph
    Cl = forced_closure(grammar, set(seed))
    if not Cl:
        return set()

    # BFS in induced undirected subgraph on Cl
    start = next(iter(seed)) if seed else next(iter(Cl))
    comp = {start}
    q = [start]
    while q:
        v = q.pop()
        neigh = (set(g.successors(v)) | set(g.predecessors(v))) & Cl
        for u in neigh:
            if u not in comp:
                comp.add(u)
                q.append(u)

    # Ensure we include all of seed if seed connected; otherwise this matches “component containing seed”
    return comp


def pocket_fusion(grammar: Grammar, P: Set[Vertex], Q: Set[Vertex]) -> Set[Vertex]:
    return fuse(grammar, set(P) | set(Q))


# -------------------------
# Pocket sampling (signature-robust)
# -------------------------

def _random_connected_pocket(graph: DiGraph, rng: random.Random, size: int) -> Set[Vertex]:
    verts = list(graph.vertices())
    if not verts or size <= 0:
        return set()

    size = min(size, len(verts))
    seed = rng.choice(verts)
    pocket = {seed}
    frontier = [seed]

    while len(pocket) < size and frontier:
        v = rng.choice(frontier)
        neigh = list(set(graph.successors(v)) | set(graph.predecessors(v)))
        if not neigh:
            frontier.remove(v)
            continue
        u = rng.choice(neigh)
        pocket.add(u)
        frontier.append(u)

    # If still short (disconnected graph), fill randomly.
    if len(pocket) < size:
        remaining = [v for v in verts if v not in pocket]
        for v in rng.sample(remaining, k=min(len(remaining), size - len(pocket))):
            pocket.add(v)

    return pocket


def sample_persistent_observer(
    grammar: Grammar,
    *,
    rng: Optional[random.Random] = None,
    pocket_size: int = 1,
    closure_radius: Optional[int] = None,
    max_visible_fraction: Optional[float] = None,
    sample_on_condensation: bool = False,
    use_condensation: Optional[bool] = None,
    grammar_is_projected: Optional[bool] = None,
    **_ignored: Any,
) -> Observer:
    """
    Robust observer sampler:
      - pocket sampled (optionally on condensation DAG)
      - visible = Cl(pocket) (paper closure)
      - if closure_radius is set: visible := visible ∩ Ball(pocket, r) (locality)
      - if max_visible_fraction is set: resample pockets up to N tries
    """
    if rng is None:
        rng = random.Random(0)

    g = grammar.graph
    V = set(g.vertices())
    n = len(V) if V else 1

    want_cond = bool(sample_on_condensation) if use_condensation is None else bool(use_condensation)

    # Precompute condensation lift if requested
    dag = None
    scc_of = None
    comp_members: Dict[Any, List[Vertex]] = {}
    if want_cond:
        try:
            dag, scc_of = g.condensation()
            if isinstance(scc_of, dict):
                for v, cid in scc_of.items():
                    comp_members.setdefault(cid, []).append(v)
        except Exception:
            dag = None
            scc_of = None
            comp_members = {}

    def sample_pocket_vertices() -> Set[Vertex]:
        if want_cond and dag is not None and comp_members:
            comps = list(dag.vertices())
            if not comps:
                return _random_connected_pocket(g, rng, pocket_size)
            k = min(max(1, pocket_size), len(comps))
            chosen = rng.sample(comps, k=k)
            out = set()
            for cid in chosen:
                members = comp_members.get(cid, [])
                if members:
                    out.add(rng.choice(members))
            if not out:
                out = _random_connected_pocket(g, rng, pocket_size)
            return out
        return _random_connected_pocket(g, rng, pocket_size)

    tries = 80 if max_visible_fraction is not None else 1
    best: Optional[Observer] = None
    best_frac = 2.0

    for _ in range(tries):
        pocket = sample_pocket_vertices()
        vis = forced_closure(grammar, set(pocket))

        if closure_radius is not None:
            ball = _ball_undirected(g, set(pocket), int(closure_radius))
            vis = vis & ball

        hid = V - vis
        obs = Observer(pocket=set(pocket), visible=set(vis), hidden=set(hid))

        frac = len(obs.visible) / float(n)
        if frac < best_frac:
            best = obs
            best_frac = frac

        if max_visible_fraction is None or frac <= float(max_visible_fraction):
            return obs

    # fallback to least-global sample we found
    assert best is not None
    return best
