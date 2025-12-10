# emsuite/verification/test_paper_fuse.py
from __future__ import annotations

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.physics.observers import forced_closure, fuse, pocket_fusion


def _graph():
    g = DiGraph()
    for v in range(5):
        g.add_vertex(v)
    # chain plus a side edge to keep closure connected
    g.add_edge(0, 2)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(3, 4)
    return g


def test_fuse_is_component_of_cl_containing_seed():
    g = _graph()
    gr = Grammar.random_binary(g, seed=0)

    S = {2}
    ClS = forced_closure(gr, S)
    Fu = fuse(gr, S)
    assert Fu.issubset(ClS)
    assert S.issubset(Fu)


def test_fusion_commutative_idempotent():
    g = _graph()
    gr = Grammar.random_binary(g, seed=1)

    P = {2}
    Q = {3}
    assert pocket_fusion(gr, P, Q) == pocket_fusion(gr, Q, P)
    assert pocket_fusion(gr, P, P) == fuse(gr, P)
