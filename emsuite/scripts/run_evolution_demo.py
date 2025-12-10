# emsuite/scripts/run_evolution_demo.py
from __future__ import annotations

import json

from emsuite.evolution.selection import EvolutionConfig, evolve_population


def main() -> None:
    cfg = EvolutionConfig(
        n_nodes=8,
        population_size=32,
        generations=40,
        edge_prob=0.30,
        elite_fraction=0.25,
        projection_mode="coarsen",
        enforce_surjective_rules=False,
        observer_pocket_size=2,
        observers_per_eval=12,
        steps=3,
        entropy_method="local",
        # IMPORTANT ablation: turn off SCC normalization while you diagnose “is ΔS itself enough?”
        use_condensation_for_fitness=False,
        scc_density_normalize=False,
        random_seed=42,
    )

    population, avg_topology = evolve_population(cfg)

    print(json.dumps({"avg_topology_final": avg_topology}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
