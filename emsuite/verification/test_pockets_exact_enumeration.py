from __future__ import annotations

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent
from emsuite.physics.observers import ForcedClosureComputer
from emsuite.physics.pockets import enumerate_persistent_pockets, is_persistent_pocket


def _diamond_graph() -> DiGraph:
    # 0 -> 1,2 -> 3
    g = DiGraph()
    for v in range(4):
        g.add_vertex(v)
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    g.add_edge(1, 3)
    g.add_edge(2, 3)
    return g


def test_enumerate_persistent_pockets_smoke() -> None:
    g = _diamond_graph()
    gr = Grammar.random_binary(g, seed=0, enforce_surjective=False)
    gr_star = project_to_consistent(gr, mode="coarsen")

    pockets = enumerate_persistent_pockets(gr_star, max_seed_size=2)
    assert len(pockets) >= 1

    fc = ForcedClosureComputer(gr_star)
    for P in pockets:
        assert is_persistent_pocket(gr_star, set(P), fc=fc)
