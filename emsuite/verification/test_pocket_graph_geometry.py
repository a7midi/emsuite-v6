from __future__ import annotations

import math

from emsuite.core.graph import DiGraph
from emsuite.physics.pocket_geometry import estimate_cone_dimension_balls


def _chain_dag(n: int) -> DiGraph:
    g = DiGraph()
    for i in range(n):
        g.add_vertex(i)
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g


def test_ball_dimension_chain_is_near_one() -> None:
    # Long enough to avoid boundary effects dominating the slope fit.
    dag = _chain_dag(1000)
    D, slopes, meta = estimate_cone_dimension_balls(dag, r_values=(10, 20, 40, 80), n_targets=64, seed=0)

    assert math.isfinite(D)
    # A chain has operational dimension ~1 (cone volume grows ~r).
    assert 0.85 <= D <= 1.05, (D, meta)
    assert len(slopes) >= 8
