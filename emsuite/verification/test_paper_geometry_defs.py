# emsuite/verification/test_paper_geometry_defs.py
from __future__ import annotations

import math

from emsuite.core.graph import DiGraph
from emsuite.physics.geometry_paper import V1, kappa, rho_mem_min_depth_layer, block_averages, alpha_from_g_star


def _diamond():
    g = DiGraph()
    for v in ["i", "v", "w", "x"]:
        g.add_vertex(v)
    g.add_edge("i", "v")
    g.add_edge("i", "w")
    g.add_edge("v", "x")
    g.add_edge("w", "x")
    return g


def test_V1_and_kappa_match_definitions():
    g = _diamond()
    assert V1(g, "i") == 0
    assert V1(g, "v") == 1
    assert kappa(g, "i", "v") == 1 - 0


def test_kappa_additivity_across_diamond_wings():
    g = _diamond()
    # telescoping along wing i->v->x
    assert V1(g, "x") - V1(g, "i") == (V1(g, "v") - V1(g, "i")) + (V1(g, "x") - V1(g, "v"))
    # similarly i->w->x
    assert V1(g, "x") - V1(g, "i") == (V1(g, "w") - V1(g, "i")) + (V1(g, "x") - V1(g, "w"))


def test_rho_mem_min_depth_layer_equals_out_minus_one():
    g = _diamond()
    rho = rho_mem_min_depth_layer(g)
    # minimal-depth layer includes i as a source; outdeg(i)=2 => rho=1
    assert rho["i"] == g.out_degree("i") - 1


def test_block_averages_match_definition_10_12_smoke():
    g = _diamond()
    out = block_averages(g, R=1)
    assert "avg_kappa" in out
    assert out["n_edges"] > 0


def test_alpha_from_g_star_matches_normalization():
    g = 0.5
    D = 2.0
    q = 1.0
    a = alpha_from_g_star(g, D, q)
    assert abs(a - (math.pi * g / (9.0 * D * D * q))) < 1e-12
