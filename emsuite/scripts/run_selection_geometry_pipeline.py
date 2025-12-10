from __future__ import annotations

"""
emsuite/scripts/run_selection_geometry_pipeline.py

Two-stage end-to-end experiment:

  (A) Selection / evolution:
      evolve a population of micro graphs+grammars using the entropy-based fitness
      already implemented in emsuite.evolution.selection.

  (B) Geometry / RG reproduction:
      treat the *final* evolved graphs as the micro substrate ensemble, infer micro
      statistics, sample macro DAGs, and measure:

        - RG flow g_R and fixed point g*
        - cone-growth dimension D (global + observer-relative pockets)
        - alpha via the paper normalization alpha = pi*g* / (9*D^2*q)

This script mirrors emsuite.scripts.run_reproduction_pipeline, but replaces the
"micro ensemble" stage with graphs taken from the final evolved population
(or loaded from a prior selection run's final_graphs.json).

Outputs (default: results/selection_geometry/run_TIMESTAMP/):
  - config.json
  - summary.json
  - per_substrate.jsonl
  - per_macro_sample.jsonl
  - plots/*.png

Run (Windows CMD example):

  python -m emsuite.scripts.run_selection_geometry_pipeline ^
    --seed 0 ^
    --n-substrates 4 ^
    --sel-n-nodes 24 ^
    --sel-pop 128 ^
    --sel-gens 200 ^
    --sel-edge-prob 0.30 ^
    --sel-mut-per-child 3 ^
    --sel-elite-frac 0.25 ^
    --sel-surjective ^
    --n-obs 250 ^
    --pocket-size 3 ^
    --closure-radius 3 ^
    --max-visible-fraction 0.85 ^
    --steps 3 ^
    --entropy-method local ^
    --N-values 800,1600,3200 ^
    --seeds-per-N 12 ^
    --scales 1,2,4,8,16 ^
    --macro-obs-per-graph 64 ^
    --macro-obs-min-visible 32 ^
    --alpha-q 2
"""

import argparse
import inspect
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Reuse the measurement / plotting stack from the existing reproduction pipeline.
from emsuite.scripts import run_reproduction_pipeline as rp

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar

try:
    from emsuite.evolution.selection import EvolutionConfig, evolve_population  # type: ignore
except Exception:  # pragma: no cover
    EvolutionConfig = None  # type: ignore
    evolve_population = None  # type: ignore


# -------------------------
# Selection-stage config
# -------------------------


@dataclass
class SelectionConfig:
    # Core evolutionary knobs
    n_nodes: int = 24
    population_size: int = 128
    generations: int = 200
    elite_fraction: float = 0.25
    edge_prob: float = 0.30
    mutations_per_child: int = 3

    projection_mode: str = "coarsen"
    enforce_surjective_rules: bool = True

    # Fitness / observer knobs (passed through if supported by EvolutionConfig)
    observers_per_eval: int = 12
    fitness_hidden_fraction_power: float = 1.0
    min_hidden_fraction: float = 0.1
    use_condensation_for_fitness: bool = False
    scc_density_normalize: bool = False

    # Optional: if you already ran selection and saved final_graphs.json, set this.
    selection_dir: Optional[str] = None
    # If loading from disk and n_substrates>1, we can bootstrap a subset for each run.
    bootstrap_micro_size: Optional[int] = None
    take_top_k: Optional[int] = None  # only affects load-from-disk mode


@dataclass
class PipelineConfig:
    seed: int = 0
    n_substrates: int = 4
    out_root: str = "results/selection_geometry"
    proj_mode: str = "coarsen"

    selection: SelectionConfig = field(default_factory=SelectionConfig)
    observers: rp.ObserverConfig = field(default_factory=rp.ObserverConfig)  # type: ignore
    macro: rp.MacroConfig = field(default_factory=rp.MacroConfig)  # type: ignore
    invariance: rp.InvarianceConfig = field(default_factory=rp.InvarianceConfig)  # type: ignore


# -------------------------
# Helpers
# -------------------------


def _call_with_supported_kwargs(cls_or_fn: Any, **kwargs: Any) -> Any:
    """
    Construct/call with only kwargs supported by the current signature.
    Works for dataclass constructors and normal functions.
    """
    allowed = set(inspect.signature(cls_or_fn).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    return cls_or_fn(**filtered)


def _graph_to_json(g: DiGraph) -> Dict[str, Any]:
    verts = list(g.vertices())
    edges: List[Tuple[Any, Any]] = []
    for u in verts:
        for v in g.successors(u):
            edges.append((u, v))
    return {"vertices": verts, "edges": edges}


def _load_graphs_from_final_json(path: Path) -> List[DiGraph]:
    data = json.loads(path.read_text(encoding="utf-8"))
    graphs: List[DiGraph] = []
    for entry in data:
        g = DiGraph()
        for v in entry.get("vertices", []):
            g.add_vertex(v)
        for u, v in entry.get("edges", []):
            g.add_edge(u, v)
        graphs.append(g)
    return graphs


def _bootstrap_sample(items: Sequence[Any], k: int, rng: random.Random) -> List[Any]:
    if not items:
        return []
    return [items[rng.randrange(len(items))] for _ in range(int(k))]


# -------------------------
# Selection stage
# -------------------------


def selection_or_load_micro_ensemble(
    cfg: SelectionConfig,
    obs_cfg: rp.ObserverConfig,
    *,
    seed: int,
    outdir: Path,
    run_index: int,
) -> Tuple[List[DiGraph], List[Grammar], Dict[str, Any]]:
    """
    Returns (graphs, grammars, meta).
    - If cfg.selection_dir is set: load graphs from final_graphs.json and optionally bootstrap.
    - Else: run evolve_population(EvolutionConfig(...)) and use the final population graphs.
    """
    rng = random.Random(int(seed))

    if cfg.selection_dir:
        sel_dir = Path(cfg.selection_dir)
        final_path = sel_dir / "final_graphs.json"
        if not final_path.exists():
            raise FileNotFoundError(f"final_graphs.json not found in {sel_dir}")
        graphs = _load_graphs_from_final_json(final_path)

        if cfg.take_top_k is not None:
            graphs = graphs[: int(cfg.take_top_k)]

        if cfg.bootstrap_micro_size is not None:
            graphs = _bootstrap_sample(graphs, int(cfg.bootstrap_micro_size), rng)

        grammars: List[Grammar] = []
        meta = {
            "mode": "load",
            "selection_dir": str(sel_dir),
            "n_graphs": len(graphs),
            "note": "Loaded graphs only; grammars regenerated as needed.",
        }

        # Save a copy for provenance
        (outdir / f"loaded_final_graphs_run{run_index}.json").write_text(
            json.dumps([_graph_to_json(g) for g in graphs], indent=2), encoding="utf-8"
        )
        return graphs, grammars, meta

    # Otherwise: run selection now.
    if EvolutionConfig is None or evolve_population is None:
        raise RuntimeError("emsuite.evolution.selection not importable; cannot run selection stage.")

    wanted: Dict[str, Any] = dict(
        n_nodes=int(cfg.n_nodes),
        population_size=int(cfg.population_size),
        generations=int(cfg.generations),
        elite_fraction=float(cfg.elite_fraction),
        edge_prob=float(cfg.edge_prob),
        mutations_per_child=int(cfg.mutations_per_child),
        projection_mode=str(cfg.projection_mode),
        enforce_surjective_rules=bool(cfg.enforce_surjective_rules),
        random_seed=int(seed),

        # Fitness/observer knobs (only applied if EvolutionConfig supports them)
        observer_pocket_size=int(obs_cfg.pocket_size),
        observer_closure_radius=obs_cfg.closure_radius,
        observer_sample_on_condensation=bool(obs_cfg.sample_on_condensation),
        observer_max_visible_fraction=obs_cfg.max_visible_fraction,
        observers_per_eval=int(cfg.observers_per_eval),

        fitness_hidden_fraction_power=float(cfg.fitness_hidden_fraction_power),
        min_hidden_fraction=float(cfg.min_hidden_fraction),

        steps=int(obs_cfg.steps),
        entropy_method=str(obs_cfg.entropy_method),

        use_condensation_for_fitness=bool(cfg.use_condensation_for_fitness),
        scc_density_normalize=bool(cfg.scc_density_normalize),
    )

    evo_cfg = _call_with_supported_kwargs(EvolutionConfig, **wanted)

    population, avg_topology = evolve_population(evo_cfg)  # type: ignore[misc]
    graphs: List[DiGraph] = []
    grammars: List[Grammar] = []

    for ind in population:
        if hasattr(ind, "graph"):
            graphs.append(ind.graph)  # type: ignore[attr-defined]
        elif hasattr(ind, "grammar"):
            graphs.append(ind.grammar.graph)  # type: ignore[attr-defined]
        if hasattr(ind, "grammar"):
            grammars.append(ind.grammar)  # type: ignore[attr-defined]

    meta = {
        "mode": "evolve",
        "avg_topology": avg_topology,
        "n_final": len(population),
        "n_graphs": len(graphs),
        "n_grammars": len(grammars),
    }

    # Save per-run selection artefacts for provenance.
    (outdir / f"selection_cfg_run{run_index}.json").write_text(json.dumps(wanted, indent=2), encoding="utf-8")
    (outdir / f"selection_meta_run{run_index}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (outdir / f"final_graphs_run{run_index}.json").write_text(
        json.dumps([_graph_to_json(g) for g in graphs], indent=2), encoding="utf-8"
    )

    return graphs, grammars, meta


# -------------------------
# Main pipeline (mirrors run_reproduction_pipeline.run_pipeline)
# -------------------------


def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = Path(cfg.out_root) / f"run_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    # Save config
    (outdir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    per_substrate_path = outdir / "per_substrate.jsonl"
    per_macro_path = outdir / "per_macro_sample.jsonl"
    per_substrate_path.write_text("", encoding="utf-8")
    per_macro_path.write_text("", encoding="utf-8")

    def _empty_bucket() -> Dict[str, Any]:
        return {"g_star": [], "alpha": [], "D": [], "statuses": [], "flows": [], "n_samples": 0}

    pooled_global: Dict[int, Dict[str, Any]] = {int(N): _empty_bucket() for N in cfg.macro.N_values}
    pooled_obs: Dict[int, Dict[str, Any]] = {int(N): _empty_bucket() for N in cfg.macro.N_values}

    substrate_summaries: List[Dict[str, Any]] = []

    for r in range(int(cfg.n_substrates)):
        run_seed = int(cfg.seed + 10_000 * r)

        graphs, grammars, micro_meta = selection_or_load_micro_ensemble(
            cfg.selection, cfg.observers, seed=run_seed, outdir=outdir, run_index=r
        )

        micro = rp.infer_micro(graphs, seed=run_seed, r_max=6, n_targets_per_graph=10)

        # Representative grammar for observer+invariance diagnostics.
        if grammars:
            rep_grammar = grammars[0]
        elif graphs:
            rep_grammar = Grammar.random_binary(
                graphs[0],
                seed=run_seed,
                enforce_surjective=bool(cfg.selection.enforce_surjective_rules),
            )
        else:
            raise RuntimeError("Selection stage produced no graphs.")

        obs_summary = rp.observer_entropy_observable(
            rep_grammar,
            proj_mode=str(cfg.proj_mode),
            obs_cfg=cfg.observers,
            seed=run_seed ^ 0xC0FFEE,
            schedule="sync",
        )

        inv = rp.run_invariance_checks(
            rep_grammar,
            proj_mode=str(cfg.proj_mode),
            obs_cfg=cfg.observers,
            inv_cfg=cfg.invariance,
            seed=run_seed ^ 0xABCDEF,
        )

        macro_raw = rp.macro_observables_for_micro(
            micro,
            macro_cfg=cfg.macro,
            obs_cfg=cfg.observers,
            proj_mode=str(cfg.proj_mode),
            seed=run_seed ^ 0x13579BDF,
        )
        perN = macro_raw["per_N"]

        # Write per-macro samples and pool global+observer samples.
        with per_macro_path.open("a", encoding="utf-8") as fmacro:
            for N, rec in perN.items():
                glob = rec["global"]
                obs = rec["observer"]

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

                fmacro.write(
                    json.dumps(
                        {
                            "substrate_run": r,
                            "seed": run_seed,
                            "N": int(N),
                            "n_micro_graphs": len(graphs),
                            "selection_meta": micro_meta,
                            "global_n_samples": int(glob.get("n_samples", 0)),
                            "observer_n_samples": int(obs.get("n_samples", 0)),
                            "global_g_star_mean": float(rp._mean(glob.get("g_star", [])) or 0.0),
                            "global_D_mean": float(rp._mean(glob.get("D", [])) or 0.0),
                            "observer_g_star_mean": float(rp._mean(obs.get("g_star", [])) or 0.0),
                            "observer_D_mean": float(rp._mean(obs.get("D", [])) or 0.0),
                            "observer_visible_frac_mean": float(rp._mean(obs.get("visible_frac", [])) or 0.0),
                            "observer_n_visible_mean": float(rp._mean([float(x) for x in obs.get("n_visible", [])]) or 0.0),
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

    pooled_summary_global = rp.summarize_macro(pooled_global, seed=cfg.seed ^ 0x424242)
    pooled_summary_observer = rp.summarize_macro(pooled_obs, seed=cfg.seed ^ 0x424242 ^ 0x111111)

    summary_out = {
        "timestamp": stamp,
        "n_substrates": int(cfg.n_substrates),
        "selection_mode": ("load" if cfg.selection.selection_dir else "evolve"),
        "pooled_macro_summary": pooled_summary_observer,  # headline = observer-relative
        "pooled_macro_summary_observer": pooled_summary_observer,
        "pooled_macro_summary_global": pooled_summary_global,
        "notes": {
            "what_this_is": "Selection -> final micro graphs -> macro DAG sampling -> RG/alpha/dimension (global + observer-relative).",
            "selection": asdict(cfg.selection),
            "alpha_note": "alpha is computed with alpha = pi*g*/(9*D^2*q) using the measured D (no hard-coded D=4).",
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    rp.plot_convergence(pooled_summary_observer, plotdir, tag="observer")
    rp.plot_convergence(pooled_summary_global, plotdir, tag="global")

    return summary_out


# -------------------------
# CLI
# -------------------------


def _parse_int_list(s: str) -> List[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [int(p) for p in parts]


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-substrates", type=int, default=4)
    ap.add_argument("--out-root", type=str, default="results/selection_geometry")
    ap.add_argument("--proj-mode", type=str, default="coarsen")

    # Selection stage
    ap.add_argument("--selection-dir", type=str, default=None, help="Directory containing final_graphs.json from a prior selection run.")
    ap.add_argument("--sel-n-nodes", type=int, default=24)
    ap.add_argument("--sel-pop", type=int, default=128)
    ap.add_argument("--sel-gens", type=int, default=200)
    ap.add_argument("--sel-elite-frac", type=float, default=0.25)
    ap.add_argument("--sel-edge-prob", type=float, default=0.30)
    ap.add_argument("--sel-mut-per-child", type=int, default=3)
    ap.add_argument("--sel-surjective", action="store_true", default=False)
    ap.add_argument("--sel-observers-per-eval", type=int, default=12)
    ap.add_argument("--sel-hidden-power", type=float, default=1.0)
    ap.add_argument("--sel-min-hidden", type=float, default=0.1)
    ap.add_argument("--sel-use-condensation-for-fitness", action="store_true", default=False)
    ap.add_argument("--sel-scc-density-normalize", action="store_true", default=False)
    ap.add_argument("--sel-bootstrap-micro-size", type=int, default=None)
    ap.add_argument("--sel-take-top-k", type=int, default=None)

    # Observer sampling (used both in selection fitness and macro observer-geometry sampling)
    ap.add_argument("--n-obs", type=int, default=250)
    ap.add_argument("--pocket-size", type=int, default=3)
    ap.add_argument("--closure-radius", type=int, default=3)
    ap.add_argument("--max-visible-fraction", type=float, default=0.85)
    ap.add_argument("--no-condensation-observers", action="store_true", default=False)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--entropy-method", type=str, default="local")

    # Macro
    ap.add_argument("--N-values", type=str, default="800,1600,3200")
    ap.add_argument("--seeds-per-N", type=int, default=12)
    ap.add_argument("--scales", type=str, default="1,2,4,8,16")
    ap.add_argument("--macro-obs-per-graph", type=int, default=64)
    ap.add_argument("--macro-obs-min-visible", type=int, default=32)
    ap.add_argument("--alpha-q", type=float, default=2.0)
    ap.add_argument("--no-observer-geometry", action="store_true", default=False)

    # Invariance checks
    ap.add_argument("--no-invariance", action="store_true", default=False)
    ap.add_argument("--inv-trials", type=int, default=5)
    ap.add_argument("--inv-abs", type=float, default=1e-9)
    ap.add_argument("--inv-rel", type=float, default=1e-8)
    ap.add_argument("--no-schedule-check", action="store_true", default=False)

    args = ap.parse_args()

    cfg = PipelineConfig(
        seed=int(args.seed),
        n_substrates=int(args.n_substrates),
        out_root=str(args.out_root),
        proj_mode=str(args.proj_mode),
        selection=SelectionConfig(
            n_nodes=int(args.sel_n_nodes),
            population_size=int(args.sel_pop),
            generations=int(args.sel_gens),
            elite_fraction=float(args.sel_elite_frac),
            edge_prob=float(args.sel_edge_prob),
            mutations_per_child=int(args.sel_mut_per_child),
            projection_mode=str(args.proj_mode),
            enforce_surjective_rules=bool(args.sel_surjective),
            observers_per_eval=int(args.sel_observers_per_eval),
            fitness_hidden_fraction_power=float(args.sel_hidden_power),
            min_hidden_fraction=float(args.sel_min_hidden),
            use_condensation_for_fitness=bool(args.sel_use_condensation_for_fitness),
            scc_density_normalize=bool(args.sel_scc_density_normalize),
            selection_dir=str(args.selection_dir) if args.selection_dir else None,
            bootstrap_micro_size=int(args.sel_bootstrap_micro_size) if args.sel_bootstrap_micro_size is not None else None,
            take_top_k=int(args.sel_take_top_k) if args.sel_take_top_k is not None else None,
        ),
        observers=rp.ObserverConfig(  # type: ignore
            n_observers=int(args.n_obs),
            pocket_size=int(args.pocket_size),
            closure_radius=int(args.closure_radius),
            max_visible_fraction=float(args.max_visible_fraction),
            sample_on_condensation=(not bool(args.no_condensation_observers)),
            steps=int(args.steps),
            entropy_method=str(args.entropy_method),
        ),
        macro=rp.MacroConfig(  # type: ignore
            N_values=_parse_int_list(str(args.N_values)),
            seeds_per_N=int(args.seeds_per_N),
            block_scales=_parse_int_list(str(args.scales)),
            observer_geometry=(not bool(args.no_observer_geometry)),
            observers_per_macro_graph=int(args.macro_obs_per_graph),
            observer_min_visible_nodes=int(args.macro_obs_min_visible),
            alpha_q=float(args.alpha_q),
        ),
        invariance=rp.InvarianceConfig(  # type: ignore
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
