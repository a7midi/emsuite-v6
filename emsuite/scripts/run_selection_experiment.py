from __future__ import annotations

import json
from pathlib import Path

from emsuite.evolution.selection import EvolutionConfig, evolve_population  # type: ignore
from emsuite.evolution.selection import measure_topology  # optional reimport


def main() -> None:
    cfg = EvolutionConfig(
        n_nodes=24,
        population_size=128,
        generations=200,
        elite_fraction=0.25,
        edge_prob=0.3,
        mutations_per_child=3,
        projection_mode="coarsen",
        enforce_surjective_rules=True,

        # observer / entropy fitness parameters:
        observer_pocket_size=3,
        observer_closure_radius=3,
        observer_sample_on_condensation=True,
        observer_max_visible_fraction=0.8,
        observers_per_eval=12,
        fitness_hidden_fraction_power=1.0,
        min_hidden_fraction=0.1,
        steps=3,
        entropy_method="local",

        # optional SCC normalization OFF (pure entropy-driven)
        use_condensation_for_fitness=False,
        scc_density_normalize=False,

        random_seed=0,
    )

    final_pop, avg_topology = evolve_population(cfg)  # type: ignore[misc]

    outdir = Path("results/selection_experiment")
    outdir.mkdir(parents=True, exist_ok=True)

    # Save a summary of the final graphs (topology only)
    summary = {
        "cfg": cfg.__dict__,
        "avg_topology": avg_topology,
        "n_final": len(final_pop),
    }
    (outdir / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save each final graph as a small JSON descriptor (adjacency only)
    graphs_out = []
    for idx, ind in enumerate(final_pop):
        g = ind.graph
        verts = list(g.vertices())
        edges = []
        for u in verts:
            for v in g.successors(u):
                edges.append((u, v))
        graphs_out.append({"index": idx, "vertices": verts, "edges": edges})
    (outdir / "final_graphs.json").write_text(json.dumps(graphs_out, indent=2), encoding="utf-8")

    print("Selection experiment done.")
    print("  avg_topology:", avg_topology)
    print("Saved to:", outdir)


if __name__ == "__main__":
    main()
