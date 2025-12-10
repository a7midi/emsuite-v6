# emsuite/scripts/run_second_law_exhaustive.py

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.physics.second_law import c0


def _random_tiny_dag(n: int, rng: random.Random) -> DiGraph:
    """
    Tiny DAG for exhaustive Second Law checks: only edges u->v with u < v.
    """
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    for u in range(n):
        for v in range(u + 1, n):
            # simple upper-triangular DAG with ~50% density
            if rng.random() < 0.5:
                g.add_edge(u, v)
    return g


def _all_states(
    gr: Grammar,
) -> List[Dict[Any, Any]]:
    """
    Enumerate all global states (assignments) for a small grammar.
    Assumes finite alphabets.
    """
    verts = list(gr.graph.vertices())
    alphs = [tuple(gr.alphabets[v]) for v in verts]
    states: List[Dict[Any, Any]] = []
    for combo in itertools.product(*alphs):
        state = {v: a for v, a in zip(verts, combo)}
        states.append(state)
    return states


def _visible_projection(
    state: Mapping[Any, Any],
    visible: Sequence[Any],
) -> Tuple[Any, ...]:
    return tuple(state[v] for v in visible)


def _update_state(gr: Grammar, state: Mapping[Any, Any]) -> Dict[Any, Any]:
    """
    Synchronous update of all vertices according to Grammar rules.
    """
    new_state: Dict[Any, Any] = {}
    for v in gr.graph.vertices():
        rule = gr.rules[v]
        preds = rule.preds
        if not preds:
            x = ()
        else:
            x = tuple(state[p] for p in preds)
        new_state[v] = rule.table[x]
    return new_state


def _record_entropy_for_grammar(
    gr: Grammar,
    visible: Sequence[Any],
    steps: int,
) -> Tuple[List[float], float]:
    """
    Compute record entropy S_t(P) exactly for t=0..steps using
    exhaustive enumeration of initial states and records.

    Returns:
      S_list: [S_0, ..., S_steps]
      c0_val: c0(P) from the paper's definition.
    """
    all_states = _all_states(gr)
    n_total = len(all_states)
    if n_total == 0:
        return [0.0] * (steps + 1), 0.0

    vis_set = set(visible)

    # Map each initial state index -> trajectory of visible records
    # record_t[i] = visible config at time t for trajectory i
    # We'll build records incrementally by time t.
    trajectories: List[List[Tuple[Any, ...]]] = []
    for s0 in all_states:
        st = dict(s0)
        traj: List[Tuple[Any, ...]] = []
        for t in range(steps + 1):
            vis = _visible_projection(st, visible)
            traj.append(vis)
            if t < steps:
                st = _update_state(gr, st)
        trajectories.append(traj)

    # For each t, group initial states by record up to time t
    S_list: List[float] = []
    for t in range(steps + 1):
        # record key is the sequence of visible configs up to t
        groups: Dict[Tuple[Tuple[Any, ...], ...], int] = {}
        for i in range(n_total):
            rec = tuple(trajectories[i][: t + 1])
            groups[rec] = groups.get(rec, 0) + 1

        # S_t = E[log2 |M_t|] = (1/N) sum_{records r} |M_t(r)| * log2 |M_t(r)|
        total = 0.0
        for size in groups.values():
            total += size * math.log2(size)
        S_t = total / float(n_total)
        S_list.append(S_t)

    # c0(P) from the paper's bound (imported from emsuite.physics.second_law)
    c0_val = float(c0(gr, vis_set))

    return S_list, c0_val


@dataclass
class ExhaustiveConfig:
    seed: int = 0
    n_trials: int = 20
    n_nodes: int = 4
    steps: int = 2
    outdir: Path = Path("results/second_law_exhaustive")


def run_exhaustive(cfg: ExhaustiveConfig) -> Dict[str, Any]:
    rng = random.Random(cfg.seed)
    cfg.outdir.mkdir(parents=True, exist_ok=True)

    all_min_deltas: List[float] = []
    all_c0: List[float] = []

    for trial in range(cfg.n_trials):
        g = _random_tiny_dag(cfg.n_nodes, rng)
        gr = Grammar.random_binary(g, seed=rng.randint(0, 2**31 - 1))

        # choose a visible set: here we take first half of vertices
        verts = list(g.vertices())
        k_vis = max(1, len(verts) // 2)
        visible = tuple(verts[:k_vis])

        S_list, c0_val = _record_entropy_for_grammar(
            gr,
            visible=visible,
            steps=cfg.steps,
        )

        deltas: List[float] = []
        for t in range(cfg.steps):
            dS = S_list[t + 1] - S_list[t]
            deltas.append(dS)

        min_delta = min(deltas) if deltas else 0.0
        all_min_deltas.append(min_delta)
        all_c0.append(c0_val)

    # Check the bound S_{t+1} - S_t >= c0(P) in aggregate
    violations = sum(1 for d, c in zip(all_min_deltas, all_c0) if d + 1e-12 < c)

    summary = {
        "params": {
            "seed": cfg.seed,
            "n_trials": cfg.n_trials,
            "n_nodes": cfg.n_nodes,
            "steps": cfg.steps,
            "outdir": str(cfg.outdir),
        },
        "results": {
            "min_deltas": all_min_deltas,
            "c0_values": all_c0,
            "violations": int(violations),
            "all_satisfy_bound": (violations == 0),
        },
    }

    ts = cfg.outdir / "second_law_exhaustive_summary.json"
    with ts.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def _parse_args() -> ExhaustiveConfig:
    p = argparse.ArgumentParser(
        description=(
            "Exhaustive small-graph deterministic Second Law checker: "
            "enumerate all initial states, compute exact record entropy S_t, "
            "and verify S_{t+1} - S_t >= c0(P)."
        )
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-trials", type=int, default=20)
    p.add_argument("--n-nodes", type=int, default=4)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument(
        "--outdir",
        type=str,
        default="results/second_law_exhaustive",
    )

    args = p.parse_args()
    return ExhaustiveConfig(
        seed=int(args.seed),
        n_trials=int(args.n_trials),
        n_nodes=int(args.n_nodes),
        steps=int(args.steps),
        outdir=Path(args.outdir),
    )


def main() -> None:
    cfg = _parse_args()
    run_exhaustive(cfg)


if __name__ == "__main__":
    main()
