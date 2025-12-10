from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar, LocalRule, State
from emsuite.core.projection import project_to_consistent
from emsuite.physics.entropy import entropy_growth_rate
from emsuite.physics.observers import sample_persistent_observer

from emsuite.analysis.ensembles import macro_dag_from_micro_stats
from emsuite.physics.geometry import estimate_g_star
from emsuite.physics.pocket_geometry import (
    build_pocket_graph,
    pocket_graph_condensation,
    estimate_cone_dimension_balls,
)

try:
    from emsuite.analysis.cones import estimate_cone_dimension_paths
except Exception:  # pragma: no cover
    estimate_cone_dimension_paths = None  # type: ignore

try:
    from emsuite.analysis.microstats import infer_micro_stats_from_graphs
except Exception:  # pragma: no cover
    infer_micro_stats_from_graphs = None  # type: ignore

try:
    from emsuite.evolution.selection import EvolutionConfig, evolve_population
except Exception:  # pragma: no cover
    EvolutionConfig = None  # type: ignore
    evolve_population = None  # type: ignore


def _stable_key(x: Any) -> Tuple[str, str]:
    # Deterministic across runs as long as str(x) is stable (ints/strings recommended).
    return (type(x).__name__, str(x))


def _call_with_supported_kwargs(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    allowed = set(inspect.signature(fn).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    return fn(*args, **filtered)


def _mean(xs: Sequence[float]) -> Optional[float]:
    return (sum(xs) / len(xs)) if xs else None


def _stderr(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(v) / math.sqrt(len(xs))


def bootstrap_mean_ci(
    xs: Sequence[float],
    *,
    rng: random.Random,
    n_boot: int = 3000,
    ci: float = 0.95,
) -> Dict[str, Optional[float]]:
    if not xs:
        return {"mean": None, "ci_lo": None, "ci_hi": None}
    data = list(xs)
    m = float(_mean(data) or 0.0)
    if len(data) == 1:
        return {"mean": m, "ci_lo": m, "ci_hi": m}

    boots: List[float] = []
    n = len(data)
    for _ in range(n_boot):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        boots.append(float(sum(sample) / n))

    boots.sort()
    lo_idx = int(((1.0 - ci) / 2.0) * len(boots))
    hi_idx = int((1.0 - (1.0 - ci) / 2.0) * len(boots)) - 1
    lo = float(boots[max(0, min(lo_idx, len(boots) - 1))])
    hi = float(boots[max(0, min(hi_idx, len(boots) - 1))])

    return {"mean": m, "ci_lo": lo, "ci_hi": hi}


def _alpha_norm(g_star: float, *, D: float, q: float) -> float:
    """
    Paper normalization (Prop D.10 / §11):
        alpha = pi*g* / (9*D^2*q)
    """
    g_star = float(g_star)
    D = float(D)
    q = float(q)
    if D <= 0.0 or q <= 0.0:
        raise ValueError("D and q must be positive.")
    return float(math.pi * g_star / (9.0 * (D ** 2) * q))


# -------------------------
# Substrate graph ensembles
# -------------------------

def er_digraph(n: int, avg_degree: float, rng: random.Random) -> DiGraph:
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    if n <= 1:
        return g

    p = max(0.0, min(1.0, float(avg_degree) / float(n - 1)))
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            if rng.random() < p:
                g.add_edge(u, v)
    return g


def order_dag(n: int, avg_in_degree: float, rng: random.Random) -> DiGraph:
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    if n <= 1:
        return g

    p = max(0.0, min(1.0, float(avg_in_degree) / float(n - 1)))
    for j in range(n):
        for i in range(j):
            if rng.random() < p:
                g.add_edge(i, j)
    return g


# -------------------------
# Metamorphic transforms (Gamma gauge / index gauge)
# -------------------------

def bounded_out_fan_dag(n: int, max_out: int, rng: random.Random) -> DiGraph:
    """Sample a DAG with bounded out-fan.

    This is a simple concrete model for the paper's bounded out-fan substrate class G(q, R):
      - vertices are linearly ordered 0..n-1
      - edges only go forward (i < j) to guarantee acyclicity
      - each vertex chooses up to max_out distinct forward successors uniformly

    Out-degree is bounded by max_out by construction; in-degree is unconstrained.
    """
    n = int(n)
    R = max(0, int(max_out))
    g = DiGraph()
    for i in range(n):
        g.add_vertex(i)
    if n <= 1 or R <= 0:
        return g

    for i in range(n - 1):
        choices = list(range(i + 1, n))
        k = min(R, len(choices))
        if k <= 0:
            continue
        succs = rng.sample(choices, k=k)
        for j in succs:
            g.add_edge(i, j)
    return g


def _perm_symbols_for_alphabet(A: Tuple[Any, ...], rng: random.Random) -> Dict[Any, Any]:
    if len(A) <= 1:
        return {a: a for a in A}
    items = list(A)
    rng.shuffle(items)
    return {a: items[i] for i, a in enumerate(A)}


def relabel_symbols(grammar: Grammar, seed: int) -> Grammar:
    rng = random.Random(seed)
    g = grammar.graph
    phi: Dict[Vertex, Dict[Any, Any]] = {}
    for v in g.vertices():
        phi[v] = _perm_symbols_for_alphabet(grammar.alphabets[v], rng)

    new_alph = {v: tuple(phi[v][a] for a in grammar.alphabets[v]) for v in g.vertices()}

    new_rules: Dict[Vertex, LocalRule] = {}
    for v in g.vertices():
        rule = grammar.rules[v]
        preds = rule.preds
        table2: Dict[Tuple[Any, ...], Any] = {}
        for inp, out in rule.table.items():
            inp2 = tuple(phi[p][a] for p, a in zip(preds, inp))
            out2 = phi[v][out]
            table2[inp2] = out2
        new_rules[v] = LocalRule(preds=preds, table=table2)
    return Grammar(graph=g, rules=new_rules, alphabets=new_alph)


def permute_predecessor_indices(grammar: Grammar, seed: int) -> Grammar:
    rng = random.Random(seed)
    g = grammar.graph
    new_rules: Dict[Vertex, LocalRule] = {}
    for v in g.vertices():
        rule = grammar.rules[v]
        k = len(rule.preds)
        if k <= 1:
            new_rules[v] = rule
            continue
        perm = list(range(k))
        rng.shuffle(perm)
        preds2 = tuple(rule.preds[i] for i in perm)
        table2: Dict[Tuple[Any, ...], Any] = {}
        for inp, out in rule.table.items():
            inp2 = tuple(inp[i] for i in perm)
            table2[inp2] = out
        new_rules[v] = LocalRule(preds=preds2, table=table2)
    return Grammar(graph=g, rules=new_rules, alphabets=grammar.alphabets)


# -------------------------
# Schedule wrapper for entropy under sync vs fair async
# -------------------------

class ScheduleOrbitAdapter:
    """
    Duck-typed wrapper for emsuite.physics.entropy.* which calls grammar.update(state).
    """

    def __init__(self, base: Grammar, *, schedule: str, schedule_seed: int):
        self._base = base
        self.graph = base.graph
        self.rules = base.rules
        self.alphabets = base.alphabets

        schedule = str(schedule)
        if schedule not in ("sync", "async"):
            raise ValueError(f"Unknown schedule {schedule!r}. Use 'sync' or 'async'.")
        self._schedule = schedule

        verts = sorted(list(self.graph.vertices()), key=_stable_key)
        if schedule == "async":
            rng = random.Random(int(schedule_seed))
            order = list(verts)
            rng.shuffle(order)
            self._order = order
        else:
            self._order = verts

    def random_state(self, seed: int = 0) -> State:
        return self._base.random_state(seed)

    def update(self, state: State) -> State:
        if self._schedule == "sync":
            return self._base.update(state)

        curr = dict(state)
        for v in self._order:
            rule = self.rules[v]
            inp = tuple(curr[p] for p in rule.preds)
            curr[v] = rule.table[inp]
        return curr

    def orbit(self, init: State, steps: int) -> Tuple[State, List[State]]:
        state = dict(init)
        hist: List[State] = [dict(state)]
        for _ in range(int(steps)):
            state = self.update(state)
            hist.append(dict(state))
        return state, hist


# -------------------------
# Observers + entropy observable
# -------------------------

@dataclass
class ObserverConfig:
    n_observers: int = 200
    pocket_size: int = 2
    closure_radius: Optional[int] = 2
    max_visible_fraction: Optional[float] = 0.4
    sample_on_condensation: bool = True
    steps: int = 3
    entropy_method: str = "local"


def _sample_observer(grammar_star: Grammar, *, rng: random.Random, obs_cfg: ObserverConfig) -> Any:
    return _call_with_supported_kwargs(
        sample_persistent_observer,
        grammar_star,
        rng=rng,
        pocket_size=int(obs_cfg.pocket_size),
        closure_radius=obs_cfg.closure_radius,
        radius=obs_cfg.closure_radius,  # alias
        max_visible_fraction=obs_cfg.max_visible_fraction,
        sample_on_condensation=bool(obs_cfg.sample_on_condensation),
        use_condensation=bool(obs_cfg.sample_on_condensation),  # alias
        sample_on_condensation_dag=bool(obs_cfg.sample_on_condensation),  # alias
    )


def observer_entropy_observable(
    grammar: Grammar,
    *,
    proj_mode: str,
    obs_cfg: ObserverConfig,
    seed: int,
    schedule: str = "sync",
) -> Dict[str, Any]:
    rng = random.Random(seed)
    gs = project_to_consistent(copy.deepcopy(grammar), mode=str(proj_mode))

    verts = list(gs.graph.vertices())
    n_total = len(verts)
    if n_total == 0:
        return {"entropy_mean": 0.0, "entropy_stderr": 0.0, "visible_frac_mean": 0.0, "visible_frac_stderr": 0.0, "n_used": 0}

    ent_vals: List[float] = []
    vis_fracs: List[float] = []

    sched_grammar = ScheduleOrbitAdapter(gs, schedule=str(schedule), schedule_seed=int(seed) ^ 0xA5A5A5A5)

    for i in range(int(obs_cfg.n_observers)):
        obs = _sample_observer(gs, rng=rng, obs_cfg=obs_cfg)
        vis_set = set(getattr(obs, "visible", []))
        vis = sorted(vis_set, key=_stable_key)
        if not vis:
            continue
        vis_fracs.append(len(vis) / float(n_total))
        v = entropy_growth_rate(
            sched_grammar,  # duck typed
            vis,
            steps=int(obs_cfg.steps),
            seed=int(seed + 1337 * (i + 1)),
            method=str(obs_cfg.entropy_method),
        )
        ent_vals.append(float(v))

    return {
        "entropy_mean": float(_mean(ent_vals) or 0.0),
        "entropy_stderr": float(_stderr(ent_vals) or 0.0),
        "visible_frac_mean": float(_mean(vis_fracs) or 0.0),
        "visible_frac_stderr": float(_stderr(vis_fracs) or 0.0),
        "n_used": int(len(ent_vals)),
    }


# -------------------------
# Micro stats (for macro generation)
# -------------------------

@dataclass
class BasicMicro:
    avg_in_degree: float
    avg_out_degree: float
    in_degree_pmf: Dict[int, float]


def _basic_micro_from_graphs(graphs: Sequence[DiGraph]) -> BasicMicro:
    indegs: List[int] = []
    outdegs: List[int] = []
    for g in graphs:
        dag, _ = g.condensation()
        vs = list(dag.vertices())
        for v in vs:
            indegs.append(int(dag.in_degree(v)))
            outdegs.append(int(dag.out_degree(v)))

    if not indegs:
        return BasicMicro(avg_in_degree=0.0, avg_out_degree=0.0, in_degree_pmf={0: 1.0})

    avg_in = sum(indegs) / float(len(indegs))
    avg_out = sum(outdegs) / float(len(outdegs))

    counts: Dict[int, int] = {}
    for k in indegs:
        counts[k] = counts.get(k, 0) + 1
    total = float(sum(counts.values()))
    pmf = {int(k): float(v) / total for k, v in counts.items()}

    return BasicMicro(avg_in_degree=float(avg_in), avg_out_degree=float(avg_out), in_degree_pmf=pmf)


def infer_micro(graphs: Sequence[DiGraph], *, seed: int, r_max: int, n_targets_per_graph: int) -> Any:
    if infer_micro_stats_from_graphs is None:
        return _basic_micro_from_graphs(graphs)
    try:
        return _call_with_supported_kwargs(
            infer_micro_stats_from_graphs,
            list(graphs),
            seed=seed,
            r_max=r_max,
            n_targets_per_graph=n_targets_per_graph,
        )
    except Exception:
        return _basic_micro_from_graphs(graphs)


# -------------------------
# Observer-relative geometry helpers
# -------------------------

def induced_subgraph(g: DiGraph, verts: Iterable[Vertex]) -> DiGraph:
    """
    Induced subgraph g[S] for a vertex subset S.
    """
    S = set(verts)
    h = DiGraph()
    for v in S:
        h.add_vertex(v)
    for u in S:
        for v in list(g.successors(u)):
            if v in S:
                h.add_edge(u, v)
    return h


def _safe_vertex_count(g: DiGraph) -> int:
    return len(list(g.vertices()))


# -------------------------
# Macro observables (global + observer-relative)
# -------------------------

@dataclass
class MacroConfig:
    N_values: List[int] = dataclasses.field(default_factory=lambda: [100, 200, 400, 800])
    seeds_per_N: int = 20
    block_scales: List[int] = dataclasses.field(default_factory=lambda: [1, 2, 4, 8])
    cone_r_values: List[int] = dataclasses.field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    cone_targets: int = 10

    # NEW: observer-relative geometry sampling on each macro graph
    observer_geometry: bool = True
    observers_per_macro_graph: int = 16
    observer_min_visible_nodes: int = 12

    # alpha normalization parameter q (binary model => 2.0)
    alpha_q: float = 2.0


def observer_relative_geometry_samples(
    dag: DiGraph,
    *,
    proj_mode: str,
    obs_cfg: ObserverConfig,
    macro_cfg: MacroConfig,
    seed: int,
) -> Dict[str, Any]:
    """
    Paper-facing diagnostic:
      - Construct a random grammar on the macro condensation DAG.
      - Project to Cons fixed point.
      - Sample persistent observers on that projected grammar.
      - For each observer visible set V_O:
            compute induced subgraph dag[V_O] (then condense),
            measure g*, RG flow, and D on that restricted geometry,
            compute alpha from g* and D (no D=4 default).
    """
    if not macro_cfg.observer_geometry:
        return {"enabled": False, "n_used": 0, "g_star": [], "D": [], "alpha": [], "statuses": [], "flows": [], "visible_frac": [], "n_visible": []}

    rng = random.Random(int(seed))
    # Grammar on the DAG (binary alphabet by default)
    gr0 = Grammar.random_binary(dag, seed=int(seed) ^ 0xDEADBEEF)
    gs = project_to_consistent(copy.deepcopy(gr0), mode=str(proj_mode))

    n_total = _safe_vertex_count(gs.graph)
    if n_total == 0:
        return {"enabled": True, "n_used": 0, "g_star": [], "D": [], "alpha": [], "statuses": [], "flows": [], "visible_frac": [], "n_visible": []}

    gstars: List[float] = []
    dims: List[float] = []
    alphas: List[float] = []
    statuses: List[str] = []
    flows: List[Dict[int, float]] = []
    vis_fracs: List[float] = []
    n_vis: List[int] = []
    pockets_used: List[frozenset[int]] = []

    for i in range(int(macro_cfg.observers_per_macro_graph)):
        obs = _sample_observer(gs, rng=rng, obs_cfg=obs_cfg)
        vis_set = set(getattr(obs, "visible", []))
        vis = sorted(vis_set, key=_stable_key)
        if not vis:
            continue

        if len(vis) < int(macro_cfg.observer_min_visible_nodes):
            continue

        frac = len(vis) / float(n_total)
        vis_fracs.append(float(frac))
        n_vis.append(int(len(vis)))
        pockets_used.append(frozenset(vis))

        sub = induced_subgraph(gs.graph, vis)
        sub_dag, _ = sub.condensation()

        if _safe_vertex_count(sub_dag) < 3:
            continue

        # RG / g*
        res = estimate_g_star(sub_dag, scales=list(macro_cfg.block_scales))
        statuses.append(str(res.get("status", "UNKNOWN")))
        flow_raw = res.get("flow", {}) or {}
        flow = {int(k): float(v) for k, v in flow_raw.items() if v is not None}
        flows.append(flow)

        g_val: Optional[float] = None
        try:
            g = res.get("g_star", None)
            if g is not None:
                g_val = float(g)
                gstars.append(g_val)
        except Exception:
            g_val = None

        # Dimension (cone growth)
        D_val: Optional[float] = None
        if estimate_cone_dimension_paths is not None:
            try:
                d_mean, _slopes, _meta = estimate_cone_dimension_paths(
                    sub_dag,
                    r_values=list(macro_cfg.cone_r_values),
                    n_targets=int(macro_cfg.cone_targets),
                    seed=int(seed + 7919 * (i + 1)),
                )
                if d_mean is not None:
                    D_val = float(d_mean)
                    dims.append(D_val)
            except Exception:
                D_val = None

        # Alpha uses BOTH g* and D on the SAME observer-restricted geometry.
        if g_val is not None and D_val is not None:
            try:
                alphas.append(_alpha_norm(g_val, D=D_val, q=float(macro_cfg.alpha_q)))
            except Exception:
                pass


    # Pocket-network (observer graph) geometry: nodes=pockets, edges=influence/fusion.
    pocket_graph_info: Dict[str, Any] = {"enabled": False, "n_pockets": len(pockets_used)}
    if pockets_used:
        try:
            pg = build_pocket_graph(
                gr_star,
                pockets_used,
                include_influence_edges=True,
                include_fusion_edges=True,
                add_missing_fusions=True,
                max_fusion_pairs=5000,
            )
            pg_dag, _ = pocket_graph_condensation(pg)
            D_pg, _slopes_pg, _meta_pg = estimate_cone_dimension_balls(
                pg_dag, r_values=list(scales), n_targets=32, seed=int(macro_cfg.seed)
            )
            gs_pg = estimate_g_star(pg_dag, scales=list(scales))
            g_pg = float(gs_pg.get("g_star", float("nan")))
            alpha_pg = (
                _alpha_norm(g_pg, D=float(D_pg), q=float(macro_cfg.alpha_q))
                if (math.isfinite(g_pg) and math.isfinite(D_pg))
                else float("nan")
            )
            pocket_graph_info = {
                "enabled": True,
                "n_pockets": len(pockets_used),
                "n_nodes": len(pg.pockets),
                "n_nodes_dag": len(list(pg_dag.vertices())),
                "D_eff": float(D_pg),
                "g_star": float(g_pg),
                "alpha": float(alpha_pg),
                "meta": _meta_pg,
            }
        except Exception as e:
            pocket_graph_info = {"enabled": False, "n_pockets": len(pockets_used), "error": str(e)}
    return {
        "enabled": True,
        "n_used": int(len(gstars) if gstars else len(statuses)),
        "g_star": gstars,
        "D": dims,
        "alpha": alphas,
        "statuses": statuses,
        "flows": flows,
        "visible_frac": vis_fracs,
        "n_visible": n_vis,
        "pocket_graph": pocket_graph_info,
    }


def macro_observables_for_micro(
    micro: Any,
    *,
    macro_cfg: MacroConfig,
    obs_cfg: ObserverConfig,
    proj_mode: str,
    seed: int,
) -> Dict[str, Any]:
    """
    Sample macro DAGs conditioned on micro stats, then compute:

    GLOBAL (whole condensation DAG):
      - g*, RG flow
      - D_global (cone dimension) if available
      - alpha_global_emergent using D_global (diagnostic)

    OBSERVER-RELATIVE (per persistent observer pocket on the macro DAG):
      - g*_O, RG flow_O, D_O, alpha_O
    """
    rng = random.Random(seed)

    per_N: Dict[int, Dict[str, Any]] = {}

    for N in macro_cfg.N_values:
        # Global samples
        gstars_g: List[float] = []
        dims_g: List[float] = []
        alphas_g: List[float] = []
        statuses_g: List[str] = []
        flows_g: List[Dict[int, float]] = []

        # Observer-relative samples pooled across macro graphs
        gstars_o: List[float] = []
        dims_o: List[float] = []
        alphas_o: List[float] = []
        statuses_o: List[str] = []
        flows_o: List[Dict[int, float]] = []
        vis_fracs_o: List[float] = []
        n_visible_o: List[int] = []

        n_macro_graphs = 0

        for j in range(int(macro_cfg.seeds_per_N)):
            macro_seed = rng.randrange(2**31)
            G = macro_dag_from_micro_stats(micro, N=int(N), seed=int(macro_seed))
            dag, _ = G.condensation()
            n_macro_graphs += 1

            # ---- Global RG ----
            res = estimate_g_star(dag, scales=list(macro_cfg.block_scales))
            statuses_g.append(str(res.get("status", "UNKNOWN")))
            flow_raw = res.get("flow", {}) or {}
            flow = {int(k): float(v) for k, v in flow_raw.items() if v is not None}
            flows_g.append(flow)

            g_val: Optional[float] = None
            g = res.get("g_star", None)
            if g is not None:
                g_val = float(g)
                gstars_g.append(g_val)

            # ---- Global D ----
            D_val: Optional[float] = None
            if estimate_cone_dimension_paths is not None:
                try:
                    d_mean, _slopes, _meta = estimate_cone_dimension_paths(
                        dag,
                        r_values=list(macro_cfg.cone_r_values),
                        n_targets=int(macro_cfg.cone_targets),
                        seed=int(macro_seed),
                    )
                    if d_mean is not None:
                        D_val = float(d_mean)
                        dims_g.append(D_val)
                except Exception:
                    D_val = None

            # alpha_global_emergent uses D_global if available (diagnostic only)
            if g_val is not None and D_val is not None:
                try:
                    alphas_g.append(_alpha_norm(g_val, D=D_val, q=float(macro_cfg.alpha_q)))
                except Exception:
                    pass

            # ---- Observer-relative geometry on this macro DAG ----
            obs_geo = observer_relative_geometry_samples(
                dag,
                proj_mode=str(proj_mode),
                obs_cfg=obs_cfg,
                macro_cfg=macro_cfg,
                seed=int(macro_seed) ^ 0x9E3779B9,
            )
            if obs_geo.get("enabled", False):
                gstars_o.extend(list(obs_geo.get("g_star", [])))
                dims_o.extend(list(obs_geo.get("D", [])))
                alphas_o.extend(list(obs_geo.get("alpha", [])))
                statuses_o.extend(list(obs_geo.get("statuses", [])))
                flows_o.extend(list(obs_geo.get("flows", [])))
                vis_fracs_o.extend(list(obs_geo.get("visible_frac", [])))
                n_visible_o.extend(list(obs_geo.get("n_visible", [])))

        per_N[int(N)] = {
            "n_macro_graphs": int(n_macro_graphs),
            "global": {
                "g_star": gstars_g,
                "alpha": alphas_g,
                "D": dims_g,
                "statuses": statuses_g,
                "flows": flows_g,
                "n_samples": int(len(statuses_g)),
            },
            "observer": {
                "g_star": gstars_o,
                "alpha": alphas_o,
                "D": dims_o,
                "statuses": statuses_o,
                "flows": flows_o,
                "visible_frac": vis_fracs_o,
                "n_visible": n_visible_o,
                "n_samples": int(len(statuses_o)),
            },
        }

    return {"per_N": per_N}


def summarize_macro(per_N: Dict[int, Dict[str, Any]], *, seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    out: Dict[str, Any] = {"per_N": {}}

    for N, rec in per_N.items():
        gstars = list(rec.get("g_star", []))
        alphas = list(rec.get("alpha", []))
        dims = list(rec.get("D", []))
        statuses = list(rec.get("statuses", []))
        flows = list(rec.get("flows", []))

        stable_frac = (sum(1 for s in statuses if s == "CONVERGED") / float(len(statuses))) if statuses else 0.0

        by_R: Dict[int, List[float]] = {}
        for f in flows:
            for R, val in (f or {}).items():
                by_R.setdefault(int(R), []).append(float(val))

        flow_ci: Dict[int, Dict[str, Optional[float]]] = {}
        for R, xs in by_R.items():
            flow_ci[int(R)] = bootstrap_mean_ci(xs, rng=rng, n_boot=2000, ci=0.95)

        out["per_N"][int(N)] = {
            "stable_frac": float(stable_frac),
            "g_star_mean_ci": bootstrap_mean_ci(gstars, rng=rng, n_boot=3000, ci=0.95),
            "alpha_mean_ci": bootstrap_mean_ci(alphas, rng=rng, n_boot=3000, ci=0.95),
            "D_mean_ci": bootstrap_mean_ci(dims, rng=rng, n_boot=3000, ci=0.95),
            "flow_mean_ci_by_R": flow_ci,
            "n_samples": int(rec.get("n_samples", 0)),
        }

    return out


def plot_convergence(summary: Dict[str, Any], outdir: Path, *, tag: str) -> None:
    perN = summary.get("per_N", {})
    Ns = sorted(int(k) for k in perN.keys())
    if not Ns:
        return

    def _extract(series_key: str) -> Tuple[List[int], List[float], List[float], List[float]]:
        xs: List[int] = []
        ms: List[float] = []
        lo: List[float] = []
        hi: List[float] = []
        for N in Ns:
            block = perN[N].get(series_key, {})
            m = block.get("mean", None)
            a = block.get("ci_lo", None)
            b = block.get("ci_hi", None)
            if m is None or a is None or b is None:
                continue
            xs.append(N)
            ms.append(float(m))
            lo.append(float(a))
            hi.append(float(b))
        return xs, ms, lo, hi

    # g*
    xs, ms, lo, _hi = _extract("g_star_mean_ci")
    if xs:
        plt.figure()
        plt.errorbar(xs, ms, yerr=[(m - l) for m, l in zip(ms, lo)], fmt="o")
        plt.title(f"g* vs N ({tag}, bootstrap 95% CI)")
        plt.xlabel("N")
        plt.ylabel("g*")
        plt.tight_layout()
        plt.savefig(outdir / f"gstar_vs_N_{tag}.png", dpi=160)

    # alpha
    xs, ms, lo, _hi = _extract("alpha_mean_ci")
    if xs:
        plt.figure()
        plt.errorbar(xs, ms, yerr=[(m - l) for m, l in zip(ms, lo)], fmt="o")
        plt.title(f"α_est vs N ({tag}, bootstrap 95% CI)")
        plt.xlabel("N")
        plt.ylabel("α_est")
        plt.tight_layout()
        plt.savefig(outdir / f"alpha_vs_N_{tag}.png", dpi=160)

    # D
    xs, ms, lo, _hi = _extract("D_mean_ci")
    if xs:
        plt.figure()
        plt.errorbar(xs, ms, yerr=[(m - l) for m, l in zip(ms, lo)], fmt="o")
        plt.title(f"D_est vs N ({tag}, bootstrap 95% CI)")
        plt.xlabel("N")
        plt.ylabel("D_est")
        plt.tight_layout()
        plt.savefig(outdir / f"D_vs_N_{tag}.png", dpi=160)

    # flow plot for largest N
    Nmax = max(Ns)
    flow_by_R = perN[Nmax].get("flow_mean_ci_by_R", {})
    Rs = sorted(int(r) for r in flow_by_R.keys())
    if Rs:
        xsR: List[int] = []
        ys: List[float] = []
        es: List[float] = []
        for R in Rs:
            ci = flow_by_R[R]
            if ci.get("mean") is None or ci.get("ci_lo") is None:
                continue
            xsR.append(R)
            ys.append(float(ci["mean"]))
            es.append(float(ci["mean"]) - float(ci["ci_lo"]))
        if xsR:
            plt.figure()
            plt.errorbar(xsR, ys, yerr=es, fmt="o-")
            plt.xscale("log", base=2)
            plt.title(f"Mean RG flow g_R(R) ± CI half-width (N={Nmax}, {tag})")
            plt.xlabel("Block scale R")
            plt.ylabel("g_R")
            plt.tight_layout()
            plt.savefig(outdir / f"rg_flow_mean_N{Nmax}_{tag}.png", dpi=160)


# -------------------------
# Evolution hook (optional)
# -------------------------

@dataclass
class MicroRunConfig:
    mode: str = "evolve"  # "evolve" or "sample"
    micro_n_nodes: int = 10
    micro_avg_degree: float = 2.0  # sample mode (ER / order DAG)
    micro_max_out: int = 3  # sample mode (bounded out-fan DAG)
    micro_ensemble: str = "er_digraph"  # sample mode: {"er_digraph","order_dag","bounded_out_fan_dag"}
    n_micro_graphs: int = 64  # sample mode

    # evolve mode params
    population_size: int = 64
    generations: int = 25
    elite_fraction: float = 0.25
    edge_prob: float = 0.25
    mutations_per_child: int = 2
    projection_mode: str = "coarsen"
    enforce_surjective_rules: bool = False


def run_micro(micro_cfg: MicroRunConfig, obs_cfg: ObserverConfig, *, seed: int) -> Tuple[List[DiGraph], List[Grammar], Dict[str, Any]]:
    rng = random.Random(seed)

    if micro_cfg.mode == "sample":
        graphs: List[DiGraph] = []
        grammars: List[Grammar] = []
        for i in range(int(micro_cfg.n_micro_graphs)):
            if micro_cfg.micro_ensemble == "order_dag":
                g = order_dag(int(micro_cfg.micro_n_nodes), float(micro_cfg.micro_avg_degree), rng)
            elif micro_cfg.micro_ensemble == "bounded_out_fan_dag":
                g = bounded_out_fan_dag(int(micro_cfg.micro_n_nodes), int(micro_cfg.micro_max_out), rng)
            else:
                g = er_digraph(int(micro_cfg.micro_n_nodes), float(micro_cfg.micro_avg_degree), rng)
            graphs.append(g)
            grammars.append(
                Grammar.random_binary(
                    g,
                    seed=int(seed + 1000 + i),
                    enforce_surjective=bool(micro_cfg.enforce_surjective_rules),
                )
            )
        meta = {"mode": "sample", "n_graphs": len(graphs)}
        return graphs, grammars, meta

    if EvolutionConfig is None or evolve_population is None:
        raise RuntimeError("evolution.selection is not importable; run with --micro-mode sample or fix imports.")

    wanted = dict(
        n_nodes=int(micro_cfg.micro_n_nodes),
        population_size=int(micro_cfg.population_size),
        generations=int(micro_cfg.generations),
        elite_fraction=float(micro_cfg.elite_fraction),
        edge_prob=float(micro_cfg.edge_prob),
        mutations_per_child=int(micro_cfg.mutations_per_child),
        projection_mode=str(micro_cfg.projection_mode),
        enforce_surjective_rules=bool(micro_cfg.enforce_surjective_rules),
        random_seed=int(seed),
        # propagate observer knobs where supported
        observer_pocket_size=int(obs_cfg.pocket_size),
        observers_per_eval=int(max(1, obs_cfg.n_observers // 25)),
        observer_closure_radius=obs_cfg.closure_radius,
        observer_max_visible_fraction=obs_cfg.max_visible_fraction,
        observer_sample_on_condensation=bool(obs_cfg.sample_on_condensation),
        steps=int(obs_cfg.steps),
        entropy_method=str(obs_cfg.entropy_method),
    )
    allowed = set(inspect.signature(EvolutionConfig).parameters.keys())
    evo_cfg = EvolutionConfig(**{k: v for k, v in wanted.items() if k in allowed})

    population, avg_topology = evolve_population(evo_cfg)

    graphs: List[DiGraph] = []
    grammars: List[Grammar] = []
    for ind in population:
        if hasattr(ind, "graph"):
            graphs.append(ind.graph)  # type: ignore[attr-defined]
        elif hasattr(ind, "grammar"):
            graphs.append(ind.grammar.graph)  # type: ignore[attr-defined]
        if hasattr(ind, "grammar"):
            grammars.append(ind.grammar)  # type: ignore[attr-defined]

    meta = {"mode": "evolve", "avg_topology": avg_topology}
    return graphs, grammars, meta


# -------------------------
# Metamorphic invariance at experiment level
# -------------------------

@dataclass
class InvarianceConfig:
    enabled: bool = True
    trials: int = 5
    tolerance_abs: float = 1e-9
    tolerance_rel: float = 1e-8
    schedule_compare: bool = True


def _reldiff(a: float, b: float, eps: float = 1e-12) -> float:
    return abs(a - b) / max(eps, abs(a), abs(b))


def run_invariance_checks(
    base_grammar: Grammar,
    *,
    proj_mode: str,
    obs_cfg: ObserverConfig,
    inv_cfg: InvarianceConfig,
    seed: int,
) -> Dict[str, Any]:
    if not inv_cfg.enabled:
        return {"enabled": False}

    out: Dict[str, Any] = {"enabled": True, "trials": int(inv_cfg.trials), "results": []}
    for t in range(int(inv_cfg.trials)):
        s = int(seed + 99991 * (t + 1))
        base_sync = observer_entropy_observable(base_grammar, proj_mode=proj_mode, obs_cfg=obs_cfg, seed=s, schedule="sync")
        base_val = float(base_sync["entropy_mean"])

        g_sym = relabel_symbols(copy.deepcopy(base_grammar), seed=s ^ 0x1234567)
        sym_val = float(observer_entropy_observable(g_sym, proj_mode=proj_mode, obs_cfg=obs_cfg, seed=s, schedule="sync")["entropy_mean"])

        g_idx = permute_predecessor_indices(copy.deepcopy(base_grammar), seed=s ^ 0xBEEFCAFE)
        idx_val = float(observer_entropy_observable(g_idx, proj_mode=proj_mode, obs_cfg=obs_cfg, seed=s, schedule="sync")["entropy_mean"])

        rec: Dict[str, Any] = {
            "trial": t,
            "baseline_entropy": base_val,
            "symbol_entropy": sym_val,
            "index_entropy": idx_val,
            "symbol_absdiff": abs(base_val - sym_val),
            "symbol_reldiff": _reldiff(base_val, sym_val),
            "index_absdiff": abs(base_val - idx_val),
            "index_reldiff": _reldiff(base_val, idx_val),
        }

        if inv_cfg.schedule_compare:
            async_val = float(observer_entropy_observable(base_grammar, proj_mode=proj_mode, obs_cfg=obs_cfg, seed=s, schedule="async")["entropy_mean"])
            rec["async_entropy"] = async_val
            rec["async_reldiff"] = _reldiff(base_val, async_val)

        ok_symbol = (rec["symbol_absdiff"] <= inv_cfg.tolerance_abs) or (rec["symbol_reldiff"] <= inv_cfg.tolerance_rel)
        ok_index = (rec["index_absdiff"] <= inv_cfg.tolerance_abs) or (rec["index_reldiff"] <= inv_cfg.tolerance_rel)
        rec["passes_gauge_checks"] = bool(ok_symbol and ok_index)

        out["results"].append(rec)

    out["passes_all_gauge_trials"] = all(r.get("passes_gauge_checks", False) for r in out["results"])
    return out


# -------------------------
# Main pipeline
# -------------------------

@dataclass
class PipelineConfig:
    seed: int = 0
    n_substrates: int = 10
    proj_mode: str = "coarsen"

    micro: MicroRunConfig = dataclasses.field(default_factory=MicroRunConfig)
    observers: ObserverConfig = dataclasses.field(default_factory=ObserverConfig)
    macro: MacroConfig = dataclasses.field(default_factory=MacroConfig)
    invariance: InvarianceConfig = dataclasses.field(default_factory=InvarianceConfig)

    out_root: str = "results/reproduction"


def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = Path(cfg.out_root) / f"run_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    # Save config
    (outdir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8")

    per_substrate_path = outdir / "per_substrate.jsonl"
    per_macro_path = outdir / "per_macro_sample.jsonl"
    per_substrate_path.write_text("", encoding="utf-8")
    per_macro_path.write_text("", encoding="utf-8")

    # Pooled samples over all substrates
    def _empty_bucket() -> Dict[str, Any]:
        return {"g_star": [], "alpha": [], "D": [], "statuses": [], "flows": [], "n_samples": 0}

    pooled_global: Dict[int, Dict[str, Any]] = {int(N): _empty_bucket() for N in cfg.macro.N_values}
    pooled_obs: Dict[int, Dict[str, Any]] = {int(N): _empty_bucket() for N in cfg.macro.N_values}

    substrate_summaries: List[Dict[str, Any]] = []

    for r in range(int(cfg.n_substrates)):
        run_seed = int(cfg.seed + 10_000 * r)

        graphs, grammars, micro_meta = run_micro(cfg.micro, cfg.observers, seed=run_seed)
        micro = infer_micro(graphs, seed=run_seed, r_max=6, n_targets_per_graph=10)

        # representative grammar for observer+invariance diagnostics
        if grammars:
            rep_grammar = grammars[0]
        else:
            rep_grammar = Grammar.random_binary(graphs[0], seed=run_seed)

        obs_summary = observer_entropy_observable(
            rep_grammar,
            proj_mode=str(cfg.proj_mode),
            obs_cfg=cfg.observers,
            seed=run_seed ^ 0xC0FFEE,
            schedule="sync",
        )

        inv = run_invariance_checks(
            rep_grammar,
            proj_mode=str(cfg.proj_mode),
            obs_cfg=cfg.observers,
            inv_cfg=cfg.invariance,
            seed=run_seed ^ 0xABCDEF,
        )

        macro_raw = macro_observables_for_micro(
            micro,
            macro_cfg=cfg.macro,
            obs_cfg=cfg.observers,
            proj_mode=str(cfg.proj_mode),
            seed=run_seed ^ 0x13579BDF,
        )
        perN = macro_raw["per_N"]

        # Write per-macro samples and pool global+observer samples
        with per_macro_path.open("a", encoding="utf-8") as fmacro:
            for N, rec in perN.items():
                glob = rec["global"]
                obs = rec["observer"]

                # pool
                bG = pooled_global[int(N)]
                bG["g_star"].extend(glob.get("g_star", []))
                bG["alpha"].extend(glob.get("alpha", []))
                bG["D"].extend(glob.get("D", []))
                bG["statuses"].extend(glob.get("statuses", []))
                bG["flows"].extend(glob.get("flows", []))
                bG["n_samples"] = int(bG["n_samples"]) + int(glob.get("n_samples", 0))

                bO = pooled_obs[int(N)]
                bO["g_star"].extend(obs.get("g_star", []))
                bO["alpha"].extend(obs.get("alpha", []))
                bO["D"].extend(obs.get("D", []))
                bO["statuses"].extend(obs.get("statuses", []))
                bO["flows"].extend(obs.get("flows", []))
                bO["n_samples"] = int(bO["n_samples"]) + int(obs.get("n_samples", 0))

                # Per macro graph writing (aggregate observer-pocket metrics later is complex; here we write pooled lists lengths only)
                fmacro.write(
                    json.dumps(
                        {
                            "substrate_run": r,
                            "seed": run_seed,
                            "N": int(N),
                            "global_n_samples": int(glob.get("n_samples", 0)),
                            "observer_n_samples": int(obs.get("n_samples", 0)),
                            "global_g_star_mean": float(_mean(glob.get("g_star", [])) or 0.0),
                            "global_D_mean": float(_mean(glob.get("D", [])) or 0.0),
                            "observer_g_star_mean": float(_mean(obs.get("g_star", [])) or 0.0),
                            "observer_D_mean": float(_mean(obs.get("D", [])) or 0.0),
                            "observer_visible_frac_mean": float(_mean(obs.get("visible_frac", [])) or 0.0),
                            "observer_n_visible_mean": float(_mean([float(x) for x in obs.get("n_visible", [])]) or 0.0),
                        }
                    )
                    + "\n"
                )

        sub = {
            "substrate_run": r,
            "seed": run_seed,
            "micro_meta": micro_meta,
            "observer_entropy": obs_summary,
            "invariance": inv,
        }
        substrate_summaries.append(sub)
        with per_substrate_path.open("a", encoding="utf-8") as fsub:
            fsub.write(json.dumps(sub) + "\n")

    # Summaries
    pooled_summary_global = summarize_macro(pooled_global, seed=cfg.seed ^ 0x424242)
    pooled_summary_observer = summarize_macro(pooled_obs, seed=cfg.seed ^ 0x424242 ^ 0x111111)

    # Write summary + plots
    summary_out = {
        "timestamp": stamp,
        "n_substrates": int(cfg.n_substrates),
        "pooled_macro_summary": pooled_summary_observer,  # default headline = observer-relative
        "pooled_macro_summary_observer": pooled_summary_observer,
        "pooled_macro_summary_global": pooled_summary_global,
        "notes": {
            "what_this_is": "End-to-end pipeline: micro substrates -> Cons projection -> observers -> macro DAG sampling -> RG/alpha/dimension.",
            "geometry_modes": "Both global (whole condensation DAG) and observer-relative (induced geometry on persistent observer visible sets).",
            "alpha_note": "alpha is computed with alpha = pi*g*/(9*D^2*q) using the measured D (no hard-coded D=4).",
            "gauge_checks": "symbol relabel (Gamma gauge) + predecessor index permutations (index gauge) compared at the observable level (entropy).",
            "schedule_check": "sync vs fair async compared on the same projected grammar (entropy diagnostic).",
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    plot_convergence(pooled_summary_observer, plotdir, tag="observer")
    plot_convergence(pooled_summary_global, plotdir, tag="global")

    return summary_out


def _parse_int_list(s: str) -> List[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [int(p) for p in parts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-substrates", type=int, default=10)
    ap.add_argument("--out-root", type=str, default="results/reproduction")
    ap.add_argument("--proj-mode", type=str, default="coarsen")

    # micro
    ap.add_argument("--micro-mode", type=str, default="evolve", choices=["evolve", "sample"])
    ap.add_argument("--micro-n", type=int, default=10)
    ap.add_argument("--micro-ensemble", type=str, default="er_digraph", choices=["er_digraph", "order_dag", "bounded_out_fan_dag"])
    ap.add_argument("--micro-avg-degree", type=float, default=2.0)
    ap.add_argument("--micro-max-out", type=int, default=3, help="Bounded out-fan R for bounded_out_fan_dag")
    ap.add_argument("--micro-n-graphs", type=int, default=64)

    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--elite-frac", type=float, default=0.25)
    ap.add_argument("--edge-prob", type=float, default=0.25)
    ap.add_argument("--mut-per-child", type=int, default=2)
    ap.add_argument("--surjective", action="store_true", default=False)

    # observers
    ap.add_argument("--n-obs", type=int, default=200)
    ap.add_argument("--pocket-size", type=int, default=2)
    ap.add_argument("--closure-radius", type=int, default=2)
    ap.add_argument("--max-visible-fraction", type=float, default=0.4)
    ap.add_argument("--no-condensation-observers", action="store_true", default=False)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--entropy-method", type=str, default="local")

    # macro
    ap.add_argument("--N-values", type=str, default="100,200,400,800")
    ap.add_argument("--seeds-per-N", type=int, default=20)
    ap.add_argument("--scales", type=str, default="1,2,4,8")

    # NEW: observer-relative geometry sampling controls
    ap.add_argument("--no-observer-geometry", action="store_true", default=False)
    ap.add_argument("--macro-obs-per-graph", type=int, default=16)
    ap.add_argument("--macro-obs-min-visible", type=int, default=12)
    ap.add_argument("--alpha-q", type=float, default=2.0)

    # invariance
    ap.add_argument("--no-invariance", action="store_true", default=False)
    ap.add_argument("--inv-trials", type=int, default=5)
    ap.add_argument("--inv-abs", type=float, default=1e-9)
    ap.add_argument("--inv-rel", type=float, default=1e-8)
    ap.add_argument("--no-schedule-check", action="store_true", default=False)

    args = ap.parse_args()

    cfg = PipelineConfig(
        seed=int(args.seed),
        n_substrates=int(args.n_substrates),
        proj_mode=str(args.proj_mode),
        out_root=str(args.out_root),
        micro=MicroRunConfig(
            mode=str(args.micro_mode),
            micro_n_nodes=int(args.micro_n),
            micro_avg_degree=float(args.micro_avg_degree),
            micro_max_out=int(getattr(args, 'micro_max_out', 3)),
            micro_ensemble=str(args.micro_ensemble),
            n_micro_graphs=int(args.micro_n_graphs),
            population_size=int(args.pop),
            generations=int(args.gens),
            elite_fraction=float(args.elite_frac),
            edge_prob=float(args.edge_prob),
            mutations_per_child=int(args.mut_per_child),
            projection_mode=str(args.proj_mode),
            enforce_surjective_rules=bool(args.surjective),
        ),
        observers=ObserverConfig(
            n_observers=int(args.n_obs),
            pocket_size=int(args.pocket_size),
            closure_radius=int(args.closure_radius),
            max_visible_fraction=float(args.max_visible_fraction),
            sample_on_condensation=(not bool(args.no_condensation_observers)),
            steps=int(args.steps),
            entropy_method=str(args.entropy_method),
        ),
        macro=MacroConfig(
            N_values=_parse_int_list(str(args.N_values)),
            seeds_per_N=int(args.seeds_per_N),
            block_scales=_parse_int_list(str(args.scales)),
            observer_geometry=(not bool(args.no_observer_geometry)),
            observers_per_macro_graph=int(args.macro_obs_per_graph),
            observer_min_visible_nodes=int(args.macro_obs_min_visible),
            alpha_q=float(args.alpha_q),
        ),
        invariance=InvarianceConfig(
            enabled=(not bool(args.no_invariance)),
            trials=int(args.inv_trials),
            tolerance_abs=float(args.inv_abs),
            tolerance_rel=float(args.inv_rel),
            schedule_compare=(not bool(args.no_schedule_check)),
        ),
    )

    out = run_pipeline(cfg)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
