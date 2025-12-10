# emsuite/scripts/run_entropy_grounding.py
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent
from emsuite.physics.entropy import entropy_growth_rate
from emsuite.physics.observers import sample_persistent_observer


def _stable_key(x: Any) -> Tuple[str, str]:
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


def _all_assignments(vars_: Sequence[Vertex], alph: Mapping[Vertex, Tuple[Any, ...]]) -> Iterable[Dict[Vertex, Any]]:
    pools = [alph[v] for v in vars_]
    for values in itertools.product(*pools):
        yield {v: a for v, a in zip(vars_, values)}


def _total_state_count(verts: Sequence[Vertex], alph: Mapping[Vertex, Tuple[Any, ...]]) -> int:
    total = 1
    for v in verts:
        total *= max(1, len(alph[v]))
    return total


def _exact_transition_fiber_size(
    gr: Grammar,
    visible: Set[Vertex],
    prev_vis: Dict[Vertex, Any],
    curr_vis: Dict[Vertex, Any],
) -> int:
    """
    Exact |M_{t-1 -> t}|: number of hidden assignments at t-1 that produce curr_vis
    given prev_vis at t-1 after one synchronous update.
    """
    V = sorted(list(gr.graph.vertices()), key=_stable_key)
    visibles = set(visible)
    hiddens = [v for v in V if v not in visibles]

    # deterministic per-vertex alphabet order
    alph = {v: tuple(sorted(list(gr.alphabets[v]), key=_stable_key)) for v in V}

    count = 0
    for h in _all_assignments(hiddens, alph):
        prev_state: Dict[Vertex, Any] = {}
        for v in V:
            prev_state[v] = prev_vis[v] if v in visibles else h[v]
        nxt = gr.update(prev_state)
        if all(nxt[v] == curr_vis[v] for v in visibles):
            count += 1
    return count


def _exact_local_entropy_growth_rate_exhaustive(
    gr: Grammar,
    visible: Set[Vertex],
    steps: int,
    max_total_states: int,
) -> float | None:
    """
    Exact grounding for the "local/Markovian fibre entropy" quantity:
      E_{X0 ~ Unif}[ (1/steps) * sum_{t=1..steps} log2 |M_{t-1->t}| ]
    computed by enumerating all initial states when feasible.
    """
    V = sorted(list(gr.graph.vertices()), key=_stable_key)
    alph = {v: tuple(sorted(list(gr.alphabets[v]), key=_stable_key)) for v in V}
    total = _total_state_count(V, alph)
    if total > max_total_states:
        return None

    visibles = set(visible)
    ent_sum = 0.0
    n_terms = 0

    for init in _all_assignments(V, alph):
        state = dict(init)
        for _t in range(int(steps)):
            prev_vis = {v: state[v] for v in visibles}
            nxt = gr.update(state)
            curr_vis = {v: nxt[v] for v in visibles}
            m = _exact_transition_fiber_size(gr, visibles, prev_vis, curr_vis)
            # m >= 1 always (at least the true hidden slice)
            ent_sum += math.log2(max(1, m))
            n_terms += 1
            state = nxt

    return ent_sum / float(n_terms) if n_terms else 0.0


def _exact_visible_entropy_Ht_exhaustive(
    gr: Grammar,
    visible: Set[Vertex],
    steps: int,
    max_total_states: int,
) -> Tuple[List[float], List[float]] | None:
    """
    Reviewer-friendly exact ground truth:
      H_t = H(Vis(X_t)) under uniform prior on X_0, for t=0..steps.
    Returns (Hs, dHs) where dHs[t] = H_{t+1} - H_t.
    """
    V = sorted(list(gr.graph.vertices()), key=_stable_key)
    visibles = tuple(sorted(list(visible), key=_stable_key))
    alph = {v: tuple(sorted(list(gr.alphabets[v]), key=_stable_key)) for v in V}
    total = _total_state_count(V, alph)
    if total > max_total_states:
        return None

    # counts[t][vis_tuple] = frequency
    counts: List[Dict[Tuple[Any, ...], int]] = [dict() for _ in range(int(steps) + 1)]

    for init in _all_assignments(V, alph):
        state = dict(init)
        for t in range(int(steps) + 1):
            vis = tuple(state[v] for v in visibles)
            counts[t][vis] = counts[t].get(vis, 0) + 1
            if t < int(steps):
                state = gr.update(state)

    Hs: List[float] = []
    for t in range(int(steps) + 1):
        H = 0.0
        for c in counts[t].values():
            p = c / float(total)
            H -= p * math.log2(p) if p > 0 else 0.0
        Hs.append(H)

    dHs = [Hs[t + 1] - Hs[t] for t in range(int(steps))]
    return Hs, dHs


def _random_graph(n: int, edge_prob: float, rng: random.Random) -> DiGraph:
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            if rng.random() < edge_prob:
                g.add_edge(u, v)
    return g


def _sample_observer_visible(
    gr: Grammar,
    rng: random.Random,
    pocket_size: int,
    closure_radius: int,
    max_visible_fraction: float,
    resamples: int = 64,
) -> Set[Vertex] | None:
    V = list(gr.graph.vertices())
    n = len(V)
    if n == 0:
        return None

    best: Set[Vertex] | None = None
    best_frac = 1.1

    for _ in range(max(1, int(resamples))):
        obs = sample_persistent_observer(
            gr,
            rng=rng,
            pocket_size=int(pocket_size),
            closure_radius=int(closure_radius),
        )
        vis = set(getattr(obs, "visible", set()))
        if not vis:
            continue
        frac = len(vis) / float(n)
        if frac < best_frac:
            best_frac = frac
            best = vis
        if frac <= float(max_visible_fraction):
            return vis

    return best if (best is not None and best_frac <= float(max_visible_fraction)) else best


def _pearson(x: List[float], y: List[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    if vx <= 0 or vy <= 0:
        return float("nan")
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return cov / math.sqrt(vx * vy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=120)
    ap.add_argument("--n-nodes", type=int, default=8)
    ap.add_argument("--edge-prob", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--projection-mode", type=str, default="coarsen")

    ap.add_argument("--pocket-size", type=int, default=2)
    ap.add_argument("--closure-radius", type=int, default=2)
    ap.add_argument("--max-visible-fraction", type=float, default=0.6)
    ap.add_argument("--observers-per-grammar", type=int, default=6)

    ap.add_argument("--local-reps", type=int, default=16, help="Number of Monte-Carlo repeats of the local estimator.")
    ap.add_argument("--entropy-method", type=str, default="local")
    ap.add_argument("--max-total-states", type=int, default=1_000_000)

    ap.add_argument("--outdir", type=str, default="results/entropy_grounding")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = os.path.join(args.outdir, f"entropy_grounding_{ts}.summary.json")
    out_rows = os.path.join(args.outdir, f"entropy_grounding_{ts}.rows.jsonl")

    params = {
        "seed": args.seed,
        "n_trials": args.n_trials,
        "n_nodes": args.n_nodes,
        "edge_prob": args.edge_prob,
        "steps": args.steps,
        "projection_mode": args.projection_mode,
        "pocket_size": args.pocket_size,
        "closure_radius": args.closure_radius,
        "max_visible_fraction": args.max_visible_fraction,
        "observers_per_grammar": args.observers_per_grammar,
        "local_reps": args.local_reps,
        "entropy_method": args.entropy_method,
        "max_total_states": args.max_total_states,
        "outdir": args.outdir,
    }

    rows: List[Dict[str, Any]] = []
    rng_master = random.Random(_seed32(args.seed, "master"))

    for t in range(int(args.n_trials)):
        rng_g = random.Random(_seed32(args.seed, "graph", t))
        g = _random_graph(int(args.n_nodes), float(args.edge_prob), rng_g)

        gr_seed = _seed32(args.seed, "grammar", t)
        gr0 = Grammar.random_binary(g, seed=int(gr_seed))
        gr = project_to_consistent(copy.deepcopy(gr0), mode=str(args.projection_mode))

        # observer sampling rng
        rng_obs = random.Random(_seed32(args.seed, "obs", t))

        for j in range(int(args.observers_per_grammar)):
            vis = _sample_observer_visible(
                gr,
                rng=rng_obs,
                pocket_size=int(args.pocket_size),
                closure_radius=int(args.closure_radius),
                max_visible_fraction=float(args.max_visible_fraction),
                resamples=64,
            )
            if not vis:
                continue

            visible_nodes = sorted(list(vis), key=_stable_key)
            visible_set = set(vis)

            # local estimator averaged over local reps
            local_vals: List[float] = []
            for r in range(max(1, int(args.local_reps))):
                seed_r = _seed32(args.seed, "local", t, j, r)
                try:
                    v = entropy_growth_rate(
                        gr,
                        visible_nodes,
                        steps=int(args.steps),
                        seed=int(seed_r),
                        method=str(args.entropy_method),
                    )
                    local_vals.append(float(v))
                except Exception:
                    continue
            if not local_vals:
                continue
            local_mean = sum(local_vals) / float(len(local_vals))

            exact_local = _exact_local_entropy_growth_rate_exhaustive(
                gr, visible_set, steps=int(args.steps), max_total_states=int(args.max_total_states)
            )

            Ht_pack = _exact_visible_entropy_Ht_exhaustive(
                gr, visible_set, steps=int(args.steps), max_total_states=int(args.max_total_states)
            )
            if Ht_pack is None:
                Hs, dHs = None, None
                dH_mean = None
            else:
                Hs, dHs = Ht_pack
                dH_mean = sum(dHs) / float(len(dHs)) if dHs else 0.0

            rows.append(
                {
                    "trial": t,
                    "observer": j,
                    "visible_frac": len(visible_nodes) / float(max(1, len(list(gr.graph.vertices())))),
                    "local_est": local_mean,
                    "exact_log2M_local": exact_local,
                    "exact_dH_vis_mean": dH_mean,
                }
            )

    # save rows
    with open(out_rows, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # correlations (drop None exacts)
    xs = [r["local_est"] for r in rows if r["exact_log2M_local"] is not None]
    ys = [r["exact_log2M_local"] for r in rows if r["exact_log2M_local"] is not None]

    xs2 = [r["local_est"] for r in rows if r["exact_dH_vis_mean"] is not None]
    ys2 = [r["exact_dH_vis_mean"] for r in rows if r["exact_dH_vis_mean"] is not None]

    summary = {
        "params": params,
        "n_rows": len(rows),
        "corr_local_vs_exact_log2M_local": _pearson(xs, ys),
        "corr_local_vs_exact_dH_vis_mean": _pearson(xs2, ys2),
        "mean_local": (sum(r["local_est"] for r in rows) / len(rows)) if rows else 0.0,
        "mean_exact_log2M_local": (sum(r["exact_log2M_local"] for r in rows if r["exact_log2M_local"] is not None) / max(1, len(ys)))
        if ys
        else None,
        "mean_exact_dH_vis_mean": (sum(r["exact_dH_vis_mean"] for r in rows if r["exact_dH_vis_mean"] is not None) / max(1, len(ys2)))
        if ys2
        else None,
        "saved_rows": out_rows,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
