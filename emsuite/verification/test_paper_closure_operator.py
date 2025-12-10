# emsuite/verification/test_paper_closure_operator.py
from __future__ import annotations

import itertools
import random

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent
from emsuite.physics.observers import (
    ForcedClosureComputer,
    predecessor_closure,
    essential_predecessors,
    forced_closure,
)


def _small_graph():
    g = DiGraph()
    for v in range(4):
        g.add_vertex(v)
    g.add_edge(0, 2)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    return g


def _bruteforce_essential_preds(grammar: Grammar, v):
    rule = grammar.rules[v]
    preds = rule.preds
    k = len(preds)
    if k == 0:
        return set()

    essential = set()
    table = rule.table

    for i in range(k):
        for a, out_a in table.items():
            for b, out_b in table.items():
                if out_a == out_b:
                    continue
                ok = True
                for j in range(k):
                    if j == i:
                        continue
                    if a[j] != b[j]:
                        ok = False
                        break
                if ok:
                    essential.add(preds[i])
                    break
            if preds[i] in essential:
                break
    return essential


def test_essential_set_matches_definition():
    g = _small_graph()
    base = Grammar.random_binary(g, seed=0)
    gs = project_to_consistent(base, mode="coarsen")

    for v in g.vertices():
        assert essential_predecessors(gs, v) == _bruteforce_essential_preds(gs, v)


def _reference_closure(gs: Grammar, S: set):
    # Cl(S) = union of Cons iterates
    X = predecessor_closure(gs.graph, set(S))
    while True:
        add = set()
        for v in gs.graph.vertices():
            if v in X:
                continue
            if essential_predecessors(gs, v).issubset(X):
                add.add(v)
        X2 = predecessor_closure(gs.graph, X | add)
        if X2 == X:
            return X
        X = X2


def test_closure_equals_union_of_Cons_iterates():
    g = _small_graph()
    base = Grammar.random_binary(g, seed=1)
    gs = project_to_consistent(base, mode="coarsen")

    cc = ForcedClosureComputer(gs)
    for S in [{2}, {3}, {0, 1}, {1, 3}]:
        assert cc.closure(S) == _reference_closure(gs, S)


def test_closure_is_least_set_satisfying_pred_closed_and_forcing_closed():
    g = _small_graph()
    base = Grammar.random_binary(g, seed=2)
    gs = project_to_consistent(base, mode="coarsen")

    V = list(gs.graph.vertices())
    cc = ForcedClosureComputer(gs)

    S = {2}
    ClS = cc.closure(S)

    # enumerate all X ⊇ S that are pred-closed and forcing-closed, intersect them
    good_sets = []
    for mask in range(1 << len(V)):
        X = {V[i] for i in range(len(V)) if (mask >> i) & 1}
        if not set(S).issubset(X):
            continue
        if predecessor_closure(gs.graph, X) != X:
            continue
        forcing_ok = True
        for v in V:
            if v in X:
                continue
            if essential_predecessors(gs, v).issubset(X):
                forcing_ok = False
                break
        if forcing_ok:
            good_sets.append(X)

    assert good_sets
    inter = set.intersection(*map(set, good_sets))
    assert inter == ClS


def test_closure_order_independent_under_fair_schedules():
    g = _small_graph()
    base = Grammar.random_binary(g, seed=3)
    gs = project_to_consistent(base, mode="coarsen")

    # recompute closure via randomized forcing orders
    def closure_random_order(S, seed):
        rng = random.Random(seed)
        X = predecessor_closure(gs.graph, set(S))
        V = list(gs.graph.vertices())
        while True:
            changed = False
            order = V[:]
            rng.shuffle(order)
            for v in order:
                if v in X:
                    continue
                if essential_predecessors(gs, v).issubset(X):
                    X.add(v)
                    X = predecessor_closure(gs.graph, X)
                    changed = True
            if not changed:
                return X

    S = {2}
    gold = forced_closure(gs, S)
    for s in range(10):
        assert closure_random_order(S, s) == gold
