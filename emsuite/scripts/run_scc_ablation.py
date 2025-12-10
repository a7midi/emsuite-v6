# emsuite/scripts/run_scc_ablation.py
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt

from emsuite.evolution.selection import EvolutionConfig, evolve_population


def _extract_series(history: List[Dict[str, Any]], key: str) -> List[float]:
    out = []
    for r in history:
        topo = r.get("elite_topology_mean", {}) or {}
        if key in topo:
            out.append(float(topo[key]))
    return out


def main():
    outdir = Path("results") / "scc_ablation"
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    common = dict(
        n_nodes=8,
        population_size=64,
        generations=40,
        elite_fraction=0.25,
        edge_prob=0.25,
        projection_mode="coarsen",
        observers_per_eval=3,
        observer_pocket_size=1,
        steps=3,
        entropy_method="local",
        random_seed=0,
    )

    runs = []
    for normalize in [False, True]:
        cfg = EvolutionConfig(**common, scc_density_normalize=normalize)
        pop, agg, hist = evolve_population(cfg, return_history=True)
        assert hist is not None
        runs.append(
            {
                "normalize": normalize,
                "final_topology": agg,
                "cycle_series": _extract_series(hist, "cycle_fraction"),
                "cond_ratio_series": _extract_series(hist, "cond_ratio"),
                "n_scc_series": _extract_series(hist, "n_scc"),
            }
        )

    json_path = outdir / f"ablation_{stamp}.json"
    json_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")

    # plot cycle fraction
    plt.figure()
    for r in runs:
        plt.plot(r["cycle_series"], label=f"normalize={r['normalize']}")
    plt.title("Elite cycle_fraction vs generation (ablation)")
    plt.xlabel("generation")
    plt.ylabel("cycle_fraction (raw SCC mass)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"cycle_ablation_{stamp}.png", dpi=160)

    print(json.dumps({"saved": str(json_path)}, indent=2))


if __name__ == "__main__":
    main()
