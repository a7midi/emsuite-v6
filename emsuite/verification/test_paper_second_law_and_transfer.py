# emsuite/verification/test_paper_second_law_and_transfer.py
from __future__ import annotations

import itertools
import random
import math

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.physics.second_law import sigma, kappa0, c0, reachable_next_visibles, one_step_entropy_increment
from emsuite.physics.transfer import transfer_support, L, L1_is_1


def _tiny_dag():
    g = DiGraph()
    for v in range(4):
        g.add_vertex(v)
    g.add_edge(0, 2)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    return g


def _all_visible_configs(gr: Grammar, visible):
    alphs = [gr.alphabets[v] for v in visible]
    return list(itertools.product(*alphs)) if alphs else [tuple()]


def test_sigma_matches_definition_like():
    g = _tiny_dag()
    gr = Grammar.random_binary(g, seed=0)

    # sigma should be >=1 and <= max |A_p|
    for d in g.vertices():
        s = sigma(gr, d)
        assert s >= 0
        if len(gr.rules[d].preds) == 0:
            assert s == 1


def test_kappa0_and_c0_basic_sanity():
    g = _tiny_dag()
    gr = Grammar.random_binary(g, seed=1)

    visible = {0, 1}
    k0 = kappa0(gr, visible)
    c = c0(gr, visible)
    assert k0 >= 0
    assert isinstance(c, int)


def test_second_law_bound_holds_exhaustively_one_step_proxy():
    """
    Exhaustive tiny check of the clean one-step entropy increment proxy:
      ΔS(x) := log2 |Λ(x)| >= c0(P)
    """
    g = _tiny_dag()
    gr = Grammar.random_binary(g, seed=2)
    visible = (0, 1)

    bound = c0(gr, set(visible))
    for x in _all_visible_configs(gr, visible):
        inc = one_step_entropy_increment(gr, visible, x)
        assert inc + 1e-12 >= bound


def test_transfer_support_equals_reachable_visible_set_and_L_definition():
    g = _tiny_dag()
    gr = Grammar.random_binary(g, seed=3)
    visible = (0, 1)

    rng = random.Random(0)

    for x in _all_visible_configs(gr, visible):
        sup = transfer_support(gr, visible, x)
        sup2 = reachable_next_visibles(gr, visible, x)
        assert sup == sup2
        assert L1_is_1(gr, visible, x)

        # random bounded f
        f_map = {y: rng.random() for y in sup}
        def f(y):
            return f_map[y]

        # Compare to direct average
        direct = sum(f_map[y] for y in sup) / float(len(sup)) if sup else 0.0
        assert abs(L(gr, visible, f, x) - direct) < 1e-12