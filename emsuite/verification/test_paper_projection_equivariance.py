# emsuite/verification/test_paper_projection_equivariance.py
from __future__ import annotations

import copy
import random
from typing import Dict, Tuple

from emsuite.core.grammar import Grammar, LocalRule
from emsuite.core.graph import DiGraph
from emsuite.core.projection import project_to_consistent, find_diamonds


def _diamond_with_context():
    g = DiGraph()
    for v in ["i", "v", "w", "c", "x"]:
        g.add_vertex(v)
    g.add_edge("i", "v")
    g.add_edge("i", "w")
    g.add_edge("v", "x")
    g.add_edge("w", "x")
    g.add_edge("c", "x")
    return g


def _permute_preds(rule, perm):
    """
    perm is a tuple of indices specifying the NEW order:
      new_preds[i] = old_preds[perm[i]]
      new_inp[i]  = old_inp[perm[i]]
    """
    new_preds = tuple(rule.preds[i] for i in perm)
    new_table = {}
    for inp, out in rule.table.items():
        new_inp = tuple(inp[i] for i in perm)
        new_table[new_inp] = out
    return type(rule)(preds=new_preds, table=new_table)



def _relabel_symbols_binary(gr: Grammar, rng: random.Random) -> Grammar:
    # per-vertex swap or identity
    maps: Dict[object, Dict[int, int]] = {}
    for v in gr.graph.vertices():
        if rng.random() < 0.5:
            maps[v] = {0: 1, 1: 0}
        else:
            maps[v] = {0: 0, 1: 1}

    rules2 = {}
    alph2 = {}
    for v in gr.graph.vertices():
        alph2[v] = tuple(maps[v][a] for a in gr.alphabets[v])
        r = gr.rules[v]
        table2 = {}
        for inp, out in r.table.items():
            inp2 = tuple(maps[p][x] for p, x in zip(r.preds, inp))
            table2[inp2] = maps[v][out]
        rules2[v] = LocalRule(preds=r.preds, table=table2)
    return Grammar(graph=gr.graph, rules=rules2, alphabets=alph2)


def test_diamond_exchange_law_all_contexts():
    g = _diamond_with_context()
    base = Grammar.random_binary(g, seed=0)
    proj = project_to_consistent(copy.deepcopy(base), mode="coarsen")

    diamonds = find_diamonds(g)
    assert any(d.x == "x" and {d.v, d.w} == {"v", "w"} for d in diamonds)

    rx = proj.rules["x"]
    idx_v = rx.preds.index("v")
    idx_w = rx.preds.index("w")

    for inp in rx.table:
        inp_sw = list(inp)
        inp_sw[idx_v], inp_sw[idx_w] = inp_sw[idx_w], inp_sw[idx_v]
        inp_sw = tuple(inp_sw)
        assert inp_sw in rx.table
        assert rx.table[inp] == rx.table[inp_sw]


def test_projection_equivariant_under_symbol_relabeling_binary_up_to_conjugacy():
    g = _diamond_with_context()
    base = Grammar.random_binary(g, seed=1)
    rng = random.Random(123)

    rel = _relabel_symbols_binary(copy.deepcopy(base), rng)

    p1 = project_to_consistent(copy.deepcopy(base), mode="coarsen")
    p2 = project_to_consistent(copy.deepcopy(rel), mode="coarsen")

    # Compare “up to the same relabeling” by relabeling p1 and checking equality.
    p1_rel = _relabel_symbols_binary(copy.deepcopy(p1), rng=random.Random(123))
    assert p1_rel.alphabets == p2.alphabets
    assert {v: p1_rel.rules[v].table for v in g.vertices()} == {v: p2.rules[v].table for v in g.vertices()}


def test_projection_equivariant_under_predecessor_index_permutations():
    g = _diamond_with_context()
    base = Grammar.random_binary(g, seed=2)

    # permute predecessor order at x (a local “index gauge”)
    x_rule = base.rules["x"]
    k = len(x_rule.preds)
    perm = tuple(reversed(range(k)))

    rules2 = dict(base.rules)
    rules2["x"] = _permute_preds(x_rule, perm)
    g2 = Grammar(graph=base.graph, rules=rules2, alphabets=base.alphabets)

    p_base = project_to_consistent(copy.deepcopy(base), mode="coarsen")
    p_g2 = project_to_consistent(copy.deepcopy(g2), mode="coarsen")

    # Undo the permutation on p_g2 and compare.
    x2 = p_g2.rules["x"]
    inv = tuple(perm.index(i) for i in range(k))
    x2_unperm = _permute_preds(x2, inv)

    assert x2_unperm.table == p_base.rules["x"].table
    assert x2_unperm.preds == p_base.rules["x"].preds
