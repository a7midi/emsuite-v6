# emsuite/scripts/run_geometry_plots.py
from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

from emsuite.evolution.selection import EvolutionConfig, evolve_population
from emsuite.analysis.microstats import infer_micro_stats_from_graphs
from emsuite.physics.geometry import estimate_g_star
from emsuite.analysis.cones import estimate_cone_dimension_paths


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Get field from obj whether obj is a dict or an attribute container."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _mean(xs: List[float]) -> Optional[float]:
    return (sum(xs) / len(xs)) if xs else None


def _std(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(v)


def _stderr(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    s = _std(xs)
    assert s is not None
    return s / math.sqrt(len(xs))


def _call_with_supported_kwargs(fn, *args, **kwargs):
    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return fn(*args, **filtered)


def _make_evo_cfg(wanted: Dict[str, Any]) -> EvolutionConfig:
    """
    Create EvolutionConfig robustly across schema drift:
    - only pass fields accepted by EvolutionConfig(...)
    - map common aliases (seed->random_seed, pop_size->population_size, etc.)
    """
    sig = inspect.signature(EvolutionConfig)
    allowed = set(sig.parameters.keys())

    filtered = {k: v for k, v in wanted.items() if k in allowed and v is not None}

    # aliases
    seed = wanted.get("seed", None)
    pop_size = wanted.get("pop_size", None)
    generations = wanted.get("generations", None)
    elite_fraction = wanted.get("elite_fraction", None)

    alias_map = {
        "random_seed": seed,
        "population_size": pop_size,
        "pop_size": pop_size,
        "generations": generations,
        "n_generations": generations,
        "elite_fraction": elite_fraction,
        "selection_fraction": elite_fraction,
    }

    for k, v in alias_map.items():
        if k in allowed and k not in filtered and v is not None:
            filtered[k] = v

    return EvolutionConfig(**filtered)


def _load_macro_generator():
    """
    Prefer macro_dag_from_micro_stats; fall back to macro_dag_from_micro_profile.
    """
    try:
        from emsuite.analysis.ensembles import macro_dag_from_micro_stats as gen  # type: ignore
        return gen
    except Exception:
        from emsuite.analysis.ensembles import macro_dag_from_micro_profile as gen  # type: ignore
        return gen


def _as_dag(G: Any) -> Any:
    """
    Handle condensation() returning either dag or (dag, mapping).
    """
    try:
        res = G.condensation()
    except Exception:
        return G
    if isinstance(res, tuple) and len(res) >= 1:
        return res[0]
    return res


def main() -> None:
    outdir = Path("results") / "geometry_plots"
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # ------------------------------------------------------------
    # Evolution: micro runs (small N)
    # ------------------------------------------------------------
    wanted_cfg = dict(
        n_nodes=10,
        pop_size=64,
        generations=25,
        elite_fraction=0.25,
        seed=0,
        projection_mode="coarsen",
    )
    evo_cfg = _make_evo_cfg(wanted_cfg)

    population, avg_topology = evolve_population(evo_cfg)

    graphs = []
    for ind in population:
        if hasattr(ind, "graph"):
            graphs.append(ind.graph)
        elif hasattr(ind, "grammar"):
            graphs.append(ind.grammar.graph)
        else:
            raise TypeError("Population individual has neither .graph nor .grammar")

    # micro stats (be robust to signature differences)
    micro = _call_with_supported_kwargs(
        infer_micro_stats_from_graphs,
        graphs,
        seed=0,
        random_seed=0,
        r_max=6,
        n_targets_per_graph=10,
    )

    # ------------------------------------------------------------
    # Macro sampling informed by micro stats
    # ------------------------------------------------------------
    macro_gen = _load_macro_generator()

    N_macro = 200
    n_samples = 30
    scales = [1, 2, 4, 8]

    gstars: List[float] = []
    dims: List[float] = []
    alphas: List[float] = []
    statuses: List[str] = []
    flows: List[Dict[int, float]] = []

    try:
        from emsuite.physics.geometry import alpha_from_g_star_D4_q2  # type: ignore
    except Exception:
        alpha_from_g_star = None  # type: ignore

    for s in range(n_samples):
        # call macro generator robustly (different generators use N or profile)
        G = _call_with_supported_kwargs(macro_gen, micro, N=N_macro, seed=s)
        dag = _as_dag(G)

        res = estimate_g_star(dag, scales=scales)
        statuses.append(str(res.get("status", "UNKNOWN")))

        flow_raw = res.get("flow", {}) or {}
        flow: Dict[int, float] = {}
        for k, v in flow_raw.items():
            if v is None:
                continue
            flow[int(k)] = float(v)
        flows.append(flow)

        g = res.get("g_star")
        if g is not None:
            g = float(g)
            gstars.append(g)
            if alpha_from_g_star is not None:
                a = alpha_from_g_star_D4_q2(g)
                if a is not None:
                    alphas.append(float(a))

        # Dimension (path-cone Def 10.3 proxy)
        d_mean, slopes, meta = estimate_cone_dimension_paths(
            dag, r_values=[1, 2, 3, 4, 5, 6], n_targets=10, seed=s
        )
        if d_mean is not None:
            dims.append(float(d_mean))

    stable_frac = (sum(1 for st in statuses if st == "CONVERGED") / len(statuses)) if statuses else 0.0

    # pick micro fields safely, and fall back to avg_topology dict/object safely
    micro_out = {
        "avg_out_degree": float(_get(micro, "avg_out_degree", default=_get(avg_topology, "avg_out_degree", 0.0))),
        "avg_in_degree": float(_get(micro, "avg_in_degree", default=_get(avg_topology, "avg_in_degree", 0.0))),
        "diamond_fraction": float(
            _get(
                micro,
                "diamond_fraction",
                default=_get(micro, "diamond_density", default=_get(avg_topology, "diamond_fraction", 0.0)),
            )
        ),
        "cycle_fraction": float(_get(micro, "cycle_fraction", default=_get(avg_topology, "cycle_fraction", 0.0))),
    }

    out = {
        "micro_stats": micro_out,
        "n_samples": n_samples,
        "g_star_mean": _mean(gstars),
        "g_star_stderr": _stderr(gstars),
        "alpha_mean": _mean(alphas),
        "alpha_stderr": _stderr(alphas),
        "dim_mean": _mean(dims),
        "dim_stderr": _stderr(dims),
        "stable_frac": float(stable_frac),
        "statuses": statuses,
        "flows": flows,
    }

    json_path = outdir / f"run_{stamp}.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ----------------
    # Plots
    # ----------------
    if alphas:
        plt.figure()
        plt.hist(alphas, bins=12)
        plt.title("Distribution of α_est across macro ensemble")
        plt.xlabel("α_est")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(outdir / f"alpha_hist_{stamp}.png", dpi=160)

    if dims:
        plt.figure()
        plt.hist(dims, bins=12)
        plt.title("Path-cone dimension proxy (Def. 10.3) across macro ensemble")
        plt.xlabel("D_est")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(outdir / f"dimension_hist_{stamp}.png", dpi=160)

    if flows:
        by_R: Dict[int, List[float]] = {R: [] for R in scales}
        for f in flows:
            for R in scales:
                if R in f:
                    by_R[R].append(float(f[R]))

        xs: List[int] = []
        ys: List[float] = []
        es: List[float] = []
        for R in scales:
            m = _mean(by_R[R])
            se = _stderr(by_R[R]) or 0.0
            if m is not None:
                xs.append(R)
                ys.append(float(m))
                es.append(float(se))

        if xs:
            plt.figure()
            plt.errorbar(xs, ys, yerr=es, fmt="o-")
            plt.xscale("log", base=2)
            plt.title("Ensemble RG flow: mean g_R(R) ± stderr")
            plt.xlabel("Block scale R")
            plt.ylabel("g_R")
            plt.tight_layout()
            plt.savefig(outdir / f"rg_flow_mean_{stamp}.png", dpi=160)

    print(json.dumps(out, indent=2))
    print("Saved:", str(json_path))


if __name__ == "__main__":
    main()
