# emsuite/scripts/run_cons_reference_check.py
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent


def _stable_key(x: Any) -> Tuple[str, str]:
    # Deterministic across runs as long as str(x) is stable (ints/strings are ideal).
    return (type(x).__name__, str(x))


def _seed32(*parts: object) -> int:
    h = hashlib.blake2b(digest_size=4)
    for p in parts:
        if isinstance(p, (bytes, bytearray)):
            h.update(bytes(p))
        else:
            h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest(), "little")


class _UF:
    """Deterministic union-find (tie-break by _stable_key)."""

    def __init__(self, items: Iterable[Any]):
        self.parent: Dict[Any, Any] = {x: x for x in items}

    def find(self, x: Any) -> Any:
        # Ensure unknown items map to themselves (defensive).
        if x not in self.parent:
            self.parent[x] = x
            return x
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: Any, b: Any) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # Deterministic root choice
        if _stable_key(ra) <= _stable_key(rb):
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True

    def reps(self) -> Set[Any]:
        return {self.find(x) for x in list(self.parent.keys())}


def _diamond_graph() -> DiGraph:
    g = DiGraph()
    for v in ("i", "v", "w", "x"):
        g.add_vertex(v)
    g.add_edge("i", "v")
    g.add_edge("i", "w")
    g.add_edge("v", "x")
    g.add_edge("w", "x")
    return g


def _find_diamonds_independent(g: DiGraph) -> List[Tuple[Vertex, Vertex, Vertex, Vertex]]:
    """Independent diamond detector: (i,v,w,x) with i->v,i->w,v->x,w->x."""
    verts = sorted(list(g.vertices()), key=_stable_key)
    diamonds: List[Tuple[Vertex, Vertex, Vertex, Vertex]] = []
    for i in verts:
        succ_i = sorted(list(g.successors(i)), key=_stable_key)
        for a in range(len(succ_i)):
            v = succ_i[a]
            succ_v = set(g.successors(v))
            for b in range(a + 1, len(succ_i)):
                w = succ_i[b]
                succ_w = set(g.successors(w))
                common = sorted(list(succ_v.intersection(succ_w)), key=_stable_key)
                for x in common:
                    diamonds.append((i, v, w, x))
    return diamonds


def _construct_rule_like(old_rule: Any, preds: Tuple[Vertex, ...], table: Dict[Tuple[Any, ...], Any]) -> Any:
    """Create a new rule instance using the same class as old_rule."""
    cls = type(old_rule)
    # try keyword form
    try:
        return cls(preds=preds, table=table)
    except TypeError:
        pass
    # try positional form
    try:
        return cls(preds, table)
    except TypeError:
        pass
    # last resort: shallow copy + setattr
    r = copy.copy(old_rule)
    setattr(r, "preds", preds)
    setattr(r, "table", table)
    return r


def _reference_project_to_consistent_def410_tiny(
    gr0: Grammar,
    *,
    max_iters: int = 50,
) -> Grammar:
    """
    Tiny independent Cons-like oracle:

    Key fixes vs your previous version:
      1) includes a monotone "unused output/image collapse" step (explains your
         1-vs-2 alphabet mismatch on sources),
      2) enforces well-definedness under predecessor quotient,
      3) enforces diamond exchange on outputs (independent diamond detection).

    This is intentionally small-graph oriented (reviewer-proof *oracle*, not fast).
    """
    g = gr0.graph
    V = sorted(list(g.vertices()), key=_stable_key)

    # one UF per vertex alphabet
    ufs: Dict[Vertex, _UF] = {v: _UF(list(gr0.alphabets[v])) for v in V}
    diamonds = _find_diamonds_independent(g)

    def rep(v: Vertex, a: Any) -> Any:
        return ufs[v].find(a)

    changed = True
    it = 0
    while changed and it < max_iters:
        it += 1
        changed = False

        # (A) Collapse unused outputs (image-pruning): if a symbol/class never appears
        # as an output of λ_v, merge it into a produced class.
        for v in V:
            rule = gr0.rules[v]
            ufv = ufs[v]
            produced = {ufv.find(out) for out in rule.table.values()} if rule.table else set()
            if not produced:
                continue
            target = sorted(list(produced), key=_stable_key)[0]
            for a in gr0.alphabets[v]:
                if ufv.find(a) not in produced:
                    changed |= ufv.union(a, target)

        # (B) Well-definedness: inputs equivalent (by predecessor reps) => outputs equivalent.
        for v in V:
            rule = gr0.rules[v]
            preds = tuple(rule.preds)
            buckets: Dict[Tuple[Any, ...], List[Any]] = {}
            for inp, out in rule.table.items():
                key = tuple(rep(p, a) for p, a in zip(preds, inp))
                buckets.setdefault(key, []).append(out)
            for outs in buckets.values():
                if len(outs) >= 2:
                    base = outs[0]
                    for other in outs[1:]:
                        changed |= ufs[v].union(base, other)

        # (C) Diamond exchange: swap the two mid nodes in x's input coordinates.
        for i, v, w, x in diamonds:
            rule_x = gr0.rules.get(x)
            if rule_x is None:
                continue
            preds_x = tuple(rule_x.preds)
            try:
                iv = preds_x.index(v)
                iw = preds_x.index(w)
            except ValueError:
                continue
            table_x = rule_x.table
            for inp, out in table_x.items():
                if len(inp) != len(preds_x):
                    continue
                swapped = list(inp)
                swapped[iv], swapped[iw] = swapped[iw], swapped[iv]
                swapped_t = tuple(swapped)
                if swapped_t in table_x:
                    out2 = table_x[swapped_t]
                    changed |= ufs[x].union(out, out2)

    # Build quotient grammar
    new_alphabets: Dict[Vertex, Tuple[Any, ...]] = {}
    new_rules: Dict[Vertex, Any] = {}

    # cache rep maps for faster rewriting
    rep_map: Dict[Vertex, Dict[Any, Any]] = {}
    for v in V:
        rm = {a: ufs[v].find(a) for a in gr0.alphabets[v]}
        rep_map[v] = rm
        reps = sorted(list({rm[a] for a in gr0.alphabets[v]}), key=_stable_key)
        new_alphabets[v] = tuple(reps)

    for v in V:
        old_rule = gr0.rules[v]
        preds = tuple(old_rule.preds)
        new_table: Dict[Tuple[Any, ...], Any] = {}
        for inp, out in old_rule.table.items():
            new_inp = tuple(rep_map[p][a] for p, a in zip(preds, inp))
            new_out = rep_map[v][out]
            # Cons should guarantee consistency; be defensive anyway.
            if new_inp in new_table and new_table[new_inp] != new_out:
                # merge and pick the representative
                ufs[v].union(new_table[new_inp], new_out)
                new_out = ufs[v].find(new_table[new_inp])
            new_table[new_inp] = new_out

        # compress outputs after any late unions
        new_table2 = {k: ufs[v].find(out) for k, out in new_table.items()}
        new_rules[v] = _construct_rule_like(old_rule, preds=preds, table=new_table2)

    return Grammar(graph=g, rules=new_rules, alphabets=new_alphabets)


def _canonical_form(grammar: Grammar) -> Dict[str, Any]:
    """
    Canonicalize *globally*:
      - reorder preds per rule
      - remap every vertex's symbol set to 0..k-1
      - rewrite BOTH inputs and outputs accordingly

    This eliminates false failures from label drift.
    """
    g = grammar.graph
    verts = sorted(list(g.vertices()), key=_stable_key)

    # Stable alphabet ordering/map for each vertex
    alph_order: Dict[Vertex, List[Any]] = {}
    sym_map: Dict[Vertex, Dict[Any, int]] = {}
    alph_sizes: Dict[str, int] = {}

    for v in verts:
        A = sorted(list(grammar.alphabets[v]), key=_stable_key)
        alph_order[v] = A
        sym_map[v] = {a: i for i, a in enumerate(A)}
        alph_sizes[str(v)] = len(A)

    rules_repr: Dict[str, Any] = {}
    for v in verts:
        r = grammar.rules[v]
        old_preds = tuple(r.preds)
        new_preds = tuple(sorted(list(old_preds), key=_stable_key))
        pos = {p: i for i, p in enumerate(old_preds)}

        table_out: List[Tuple[Tuple[int, ...], int]] = []
        for inp, out in r.table.items():
            new_inp = []
            for p in new_preds:
                old_i = pos[p]
                a_old = inp[old_i]
                new_inp.append(sym_map[p][a_old])
            out_new = sym_map[v][out]
            table_out.append((tuple(new_inp), out_new))

        table_out.sort(key=lambda kv: kv[0])
        rules_repr[str(v)] = {
            "preds": [str(p) for p in new_preds],
            "table": table_out,
        }

    return {"alph_sizes": alph_sizes, "rules": rules_repr}


def _compare_can(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    if a["alph_sizes"] != b["alph_sizes"]:
        return False, "alphabet_size_mismatch", {
            "a": a["alph_sizes"],
            "b": b["alph_sizes"],
        }

    # preds check
    for v, r in a["rules"].items():
        if v not in b["rules"]:
            return False, "missing_vertex", {"missing": v}
        if r["preds"] != b["rules"][v]["preds"]:
            return False, "preds_mismatch", {"v": v, "a": r["preds"], "b": b["rules"][v]["preds"]}

    # tables check
    for v, r in a["rules"].items():
        if r["table"] != b["rules"][v]["table"]:
            return False, "table_mismatch", {"v": v}

    return True, "ok", {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--projection-mode", type=str, default="coarsen")
    ap.add_argument("--max-iters", type=int, default=50)
    ap.add_argument("--enforce-surjective", action="store_true")
    ap.add_argument("--debug-first", action="store_true")
    args = ap.parse_args()

    g = _diamond_graph()

    fails = 0
    fail_reasons: Dict[str, int] = {}
    first_debug: Dict[str, Any] | None = None

    for t in range(int(args.trials)):
        s = _seed32(args.seed, "trial", t)
        base = Grammar.random_binary(g, seed=int(s), enforce_surjective=bool(args.enforce_surjective))

        fast = project_to_consistent(copy.deepcopy(base), mode=str(args.projection_mode))
        ref = _reference_project_to_consistent_def410_tiny(copy.deepcopy(base), max_iters=int(args.max_iters))

        fast_can = _canonical_form(fast)
        ref_can = _canonical_form(ref)

        ok, reason, info = _compare_can(fast_can, ref_can)
        if not ok:
            fails += 1
            fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
            if args.debug_first and first_debug is None:
                # carry a little extra context
                first_debug = {
                    "seed": int(s),
                    "reason": reason,
                    "detail": info,
                }

    out: Dict[str, Any] = {
        "trials": int(args.trials),
        "fails_conjugacy": int(fails),
        "pass_rate": float((args.trials - fails) / float(args.trials) if args.trials else 0.0),
    }
    if fail_reasons:
        out["fail_reasons"] = fail_reasons
    if first_debug is not None:
        out["first_fail_debug"] = first_debug

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
