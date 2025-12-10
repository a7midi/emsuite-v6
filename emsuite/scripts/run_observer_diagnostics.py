from __future__ import annotations

import argparse
import inspect
import json
import random
import statistics
from typing import Any, Callable, Dict, List, Optional

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent
from emsuite.physics.entropy import entropy_growth_rate
from emsuite.physics.observers import sample_persistent_observer


def _stable_key(x: Any) -> tuple[str, str]:
    return (type(x).__name__, str(x))


def _call_with_supported_kwargs(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    allowed = set(inspect.signature(fn).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return fn(*args, **filtered)


def _stats(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return {"n": 0, "mean": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(xs),
        "mean": float(statistics.mean(xs)),
        "stdev": float(statistics.pstdev(xs)) if len(xs) > 1 else 0.0,
        "min": float(min(xs)),
        "max": float(max(xs)),
    }


def _cycle_graph(n: int) -> DiGraph:
    g = DiGraph()
    for i in range(n):
        g.add_vertex(i)
    for i in range(n):
        g.add_edge(i, (i + 1) % n)
    return g


def _branching_dag(n: int) -> DiGraph:
    """
    Simple branching DAG: 0->1,2 ; 1->3,4 ; ...
    """
    g = DiGraph()
    for i in range(n):
        g.add_vertex(i)
    for i in range(n):
        a = 2 * i + 1
        b = 2 * i + 2
        if a < n:
            g.add_edge(i, a)
        if b < n:
            g.add_edge(i, b)
    return g


def _sample_observer_with_pressure(
    grammar_star: Grammar,
    rng: random.Random,
    pocket_size: int,
    steps: int,
    closure_radius: Optional[int],
    use_condensation: bool,
    projection_mode: str,
    max_visible_fraction: Optional[float],
    resample_attempts: int,
):
    V_list = list(grammar_star.graph.vertices())
    n_total = max(1, len(V_list))

    best = None
    best_frac = 1.1

    for _ in range(max(1, resample_attempts)):
        cand = _call_with_supported_kwargs(
            sample_persistent_observer,
            grammar_star,
            rng=rng,
            pocket_size=pocket_size,
            steps=steps,
            closure_radius=closure_radius,
            radius=closure_radius,  # alias
            sample_on_condensation=use_condensation,
            use_condensation=use_condensation,  # alias
            sample_on_condensation_dag=use_condensation,  # alias
            projection_mode=projection_mode,
        )
        vis = set(cand.visible)
        frac = len(vis) / n_total

        if frac < best_frac:
            best = cand
            best_frac = frac

        if (max_visible_fraction is None) or (frac <= max_visible_fraction):
            best = cand
            best_frac = frac
            break

    assert best is not None
    return best, best_frac


def _probe(
    name: str,
    g: DiGraph,
    seed: int,
    n_obs: int,
    pocket_size: int,
    steps: int,
    closure_radius: Optional[int],
    use_condensation: bool,
    projection_mode: str,
    max_visible_fraction: Optional[float],
) -> Dict[str, Any]:
    base = Grammar.random_binary(g, seed=seed)
    gr_star = project_to_consistent(base, mode=projection_mode)

    rng = random.Random(seed)

    vis_fracs: List[float] = []
    ent: List[float] = []
    ent_weighted: List[float] = []
    global_count = 0

    for _ in range(n_obs):
        obs, vis_frac = _sample_observer_with_pressure(
            gr_star,
            rng=rng,
            pocket_size=pocket_size,
            steps=steps,
            closure_radius=closure_radius,
            use_condensation=use_condensation,
            projection_mode=projection_mode,
            max_visible_fraction=max_visible_fraction,
            resample_attempts=25,
        )
        vis_fracs.append(vis_frac)
        if vis_frac >= 0.95:
            global_count += 1

        visible_nodes = sorted(set(obs.visible), key=_stable_key)

        val = entropy_growth_rate(gr_star, visible_nodes, steps=steps, seed=seed, method="local")
        ent.append(float(val))

        hidden_weight = 1.0 - vis_frac
        ent_weighted.append(float(val) * hidden_weight)

    return {
        "graph": name,
        "n": len(list(g.vertices())),
        "visible_fraction": _stats(vis_fracs),
        "entropy_local": _stats(ent),
        "entropy_local_weighted_by_hidden_fraction": _stats(ent_weighted),
        "global_observer_frac": global_count / max(1, n_obs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-obs", type=int, default=200)
    ap.add_argument("--pocket-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--closure-radius", type=int, default=0)
    ap.add_argument("--max-visible-fraction", type=float, default=None)
    ap.add_argument("--no-condensation", action="store_true")
    ap.add_argument("--projection-mode", type=str, default="coarsen")
    args = ap.parse_args()

    use_condensation = not args.no_condensation
    closure_radius = args.closure_radius if args.closure_radius >= 0 else None

    out = {
        "params": {
            "seed": args.seed,
            "n_obs": args.n_obs,
            "pocket_size": args.pocket_size,
            "steps": args.steps,
            "closure_radius": closure_radius,
            "max_visible_fraction": args.max_visible_fraction,
            "use_condensation": use_condensation,
            "projection_mode": args.projection_mode,
        },
        "results": [
            _probe(
                "cycle",
                _cycle_graph(10),
                seed=args.seed,
                n_obs=args.n_obs,
                pocket_size=args.pocket_size,
                steps=args.steps,
                closure_radius=closure_radius,
                use_condensation=use_condensation,
                projection_mode=args.projection_mode,
                max_visible_fraction=args.max_visible_fraction,
            ),
            _probe(
                "branching_dag",
                _branching_dag(10),
                seed=args.seed,
                n_obs=args.n_obs,
                pocket_size=args.pocket_size,
                steps=args.steps,
                closure_radius=closure_radius,
                use_condensation=use_condensation,
                projection_mode=args.projection_mode,
                max_visible_fraction=args.max_visible_fraction,
            ),
        ],
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
