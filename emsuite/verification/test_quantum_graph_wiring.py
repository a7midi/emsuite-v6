from __future__ import annotations

from emsuite.core.graph import DiGraph
from emsuite.physics.quantum_graph import born_cesaro_average_for_graph_observable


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


def test_born_dephasing_from_graph_paths() -> None:
    g = _diamond_graph()
    avg, N, PO = born_cesaro_average_for_graph_observable(
        g,
        sources=[0],
        sinks=[3],
        observable=lambda path: 1 in path,  # the "upper" arm
    )
    assert N == 2
    assert PO == 1
    assert abs(avg - 0.5) < 1e-9
