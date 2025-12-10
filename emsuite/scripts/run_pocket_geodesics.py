from __future__ import annotations

"""
emsuite/scripts/run_pocket_geodesics.py

Pocket-geodesics diagnostic for runs produced by emsuite.scripts.run_reproduction_pipeline.

What it does
------------
For a given run directory (e.g. results/reproduction/run_YYYYMMDD_HHMMSS):

  1) Loads the run config (config.json or config_*.json).
  2) Reconstructs a *sample-mode* micro substrate graph (ER / order DAG / bounded-out-fan DAG).
  3) Builds a random initial grammar on that graph, projects to Cons (Λ -> Λ*).
  4) Samples persistent observer pockets (forced closure) and extracts their visible sets.
  5) Computes geodesic distances between pocket "centers" on the *micro* graph
     (BFS distance on the underlying undirected adjacency).

Outputs
-------
Prints a JSON summary and writes it to:
  <run_dir>/pocket_geodesics_N{N}_sub{idx}.json

Notes
-----
- Robust to small schema differences in config.json between pipeline versions.
- If your run was produced with micro-mode=evolve and you did NOT save evolved micro graphs,
  this script cannot reconstruct the exact evolved substrates (it will error with guidance).
"""

import argparse
import hashlib
import inspect
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

from emsuite.core.graph import DiGraph
from emsuite.core.grammar import Grammar
from emsuite.core.projection import project_to_consistent
from emsuite.physics.observers import sample_persistent_observer


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------


def _seed32(seed: int, *parts: object) -> int:
    """Stable 32-bit seed from (seed, parts...)."""
    h = hashlib.blake2b(digest_size=4)
    h.update(str(int(seed)).encode("utf-8"))
    h.update(b"|")
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest(), "little")


def _call_with_supported_kwargs(fn, /, *args, **kwargs):
    """Call fn(*args, **kwargs) but drop kwargs not supported by fn's signature."""
    allowed = set(inspect.signature(fn).parameters.keys())
    filt = {k: v for k, v in kwargs.items() if k in allowed}
    return fn(*args, **filt)


def _find_config_json(run_dir: Path) -> Path:
    """
    Find a config file inside run_dir.

    Supports:
      - config.json
      - config_*.json (newer pipelines)
    """
    direct = run_dir / "config.json"
    if direct.exists():
        return direct

    cands = sorted(run_dir.glob("config*.json"))
    if not cands:
        raise FileNotFoundError(
            f"Could not find config.json or config*.json in {run_dir}.\n"
            f"Tip: pass the *run directory* (e.g. results/reproduction/run_YYYYMMDD_HHMMSS)."
        )

    # Pick the newest by mtime; if equal, the lexicographically last is usually the latest timestamp.
    cands.sort(key=lambda p: (p.stat().st_mtime, p.name))
    return cands[-1]


def _as_int(x: Any, default: int) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def _as_float(x: Any, default: float) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _parse_substrates_arg(arg: str, n_substrates: int) -> List[int]:
    """
    Parse --substrates which may be:
      - "all"
      - "0"
      - "0,1,2"
    """
    s = str(arg).strip().lower()
    if s == "all":
        return list(range(int(n_substrates)))
    out: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    if not out:
        out = [0]
    return out


# --------------------------------------------------------------------------------------
# Micro ensembles (must match run_reproduction_pipeline "sample" mode ensembles)
# --------------------------------------------------------------------------------------


def er_digraph(n: int, p: float, rng: random.Random) -> DiGraph:
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            if rng.random() < p:
                g.add_edge(u, v)
    return g


def order_dag(n: int, p: float, rng: random.Random) -> DiGraph:
    """A DAG by ordering: edges u->v only when u < v."""
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                g.add_edge(u, v)
    return g


def bounded_out_fan_dag(n: int, max_out: int, rng: random.Random, *, dag_like: bool = True) -> DiGraph:
    """
    Bounded-out-degree generator: each node chooses up to max_out random successors.

    If dag_like=True, successors are restricted to higher-index vertices, making a DAG.
    """
    g = DiGraph()
    for v in range(n):
        g.add_vertex(v)
    max_out = max(0, int(max_out))

    for u in range(n):
        if dag_like:
            candidates = list(range(u + 1, n))
        else:
            candidates = [v for v in range(n) if v != u]
        rng.shuffle(candidates)
        k = min(max_out, len(candidates))
        for v in candidates[:k]:
            g.add_edge(u, v)
    return g


def _micro_sample_graph(
    *,
    ensemble: str,
    n_nodes: int,
    seed: int,
    avg_degree: float,
    max_out: int,
) -> DiGraph:
    rng = random.Random(int(seed))
    ensemble = str(ensemble).strip().lower()

    n_nodes = int(n_nodes)
    if n_nodes <= 1:
        raise ValueError("micro_n must be >= 2")

    if ensemble == "er_digraph":
        p = float(avg_degree) / float(max(1, n_nodes - 1))
        p = max(0.0, min(1.0, p))
        return er_digraph(n_nodes, p, rng)

    if ensemble == "order_dag":
        p = float(avg_degree) / float(max(1, n_nodes - 1))
        p = max(0.0, min(1.0, p))
        return order_dag(n_nodes, p, rng)

    if ensemble in ("bounded_out_fan_dag", "bounded_out_fan", "bounded_out"):
        return bounded_out_fan_dag(n_nodes, int(max_out), rng, dag_like=True)

    raise ValueError(f"Unknown micro_ensemble={ensemble!r}. Expected er_digraph, order_dag, bounded_out_fan_dag.")


# --------------------------------------------------------------------------------------
# Graph distance helpers
# --------------------------------------------------------------------------------------


def _bfs_distances_undirected(g: DiGraph, src: int) -> Dict[int, int]:
    """BFS distances in the underlying undirected graph: neighbors = succ ∪ pred."""
    dist: Dict[int, int] = {src: 0}
    q: List[int] = [src]
    for u in q:
        du = dist[u]
        nbrs = set(g.successors(u)) | set(g.predecessors(u))
        for v in nbrs:
            if v not in dist:
                dist[v] = du + 1
                q.append(v)
    return dist


def _center_vertex(g: DiGraph, verts: Sequence[int]) -> int:
    """Pick a “center” by minimizing max undirected distance to others."""
    if not verts:
        raise ValueError("empty vertex set")
    verts = list(dict.fromkeys(int(v) for v in verts))
    if len(verts) == 1:
        return verts[0]

    best_v = verts[0]
    best_rad = 10**9
    for v in verts:
        dist = _bfs_distances_undirected(g, v)
        rad = 0
        for u in verts:
            if u == v:
                continue
            d = dist.get(u, 10**9)
            if d > rad:
                rad = d
        if rad < best_rad:
            best_rad = rad
            best_v = v
    return best_v


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket-geodesics diagnostic for a reproduction run directory.")
    ap.add_argument("--run-dir", required=True, help="Run directory (e.g. results/reproduction/run_YYYYMMDD_HHMMSS).")
    ap.add_argument("--N", type=int, default=0, help="Macro size N (only used for output naming).")
    ap.add_argument("--n-pockets", type=int, default=32, help="How many pockets to sample per substrate.")
    ap.add_argument(
        "--substrates",
        type=str,
        default="0",
        help='Which substrates to analyze: "0", "0,1,2", or "all". (Default: 0)',
    )
    ap.add_argument("--max-tries", type=int, default=400, help="Max sampling attempts per substrate.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.exists():
        raise FileNotFoundError(f"run-dir does not exist: {run_dir}")

    cfg_path = _find_config_json(run_dir)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    micro = cfg.get("micro", {}) or {}
    obs = cfg.get("observers", cfg.get("observer", {})) or {}

    seed = _as_int(cfg.get("seed", 0), 0)
    n_substrates = _as_int(cfg.get("n_substrates", micro.get("n_substrates", 1)), 1)

    micro_mode = str(micro.get("micro_mode", micro.get("mode", "sample"))).lower()
    micro_ensemble = str(micro.get("micro_ensemble", micro.get("ensemble", "er_digraph")))
    micro_n = _as_int(micro.get("micro_n_nodes", micro.get("micro_n", micro.get("micro-n", 10))), 10)
    micro_max_out = _as_int(micro.get("micro_max_out", micro.get("micro-max-out", 3)), 3)
    micro_avg_degree = _as_float(
        micro.get("micro_avg_degree", micro.get("micro-avg-degree", micro_max_out)),
        float(micro_max_out),
    )

    proj_mode = str(cfg.get("proj_mode", cfg.get("projection_mode", "coarsen")))
    surjective = bool(cfg.get("surjective", micro.get("surjective", False)))

    pocket_size = _as_int(obs.get("pocket_size", 3), 3)
    closure_radius = _as_int(obs.get("closure_radius", 2), 2)
    max_visible_fraction = _as_float(obs.get("max_visible_fraction", 0.8), 0.8)

    substrate_indices = _parse_substrates_arg(args.substrates, n_substrates)
    for idx in substrate_indices:
        if idx < 0 or idx >= n_substrates:
            raise ValueError(f"substrate index {idx} out of range [0, {n_substrates-1}]")

    if micro_mode != "sample":
        raise RuntimeError(
            f"micro-mode={micro_mode!r} is not supported here unless you saved evolved micro graphs.\n"
            f"Fix: run the reproduction pipeline in micro-mode=sample, or modify it to save evolved micro graphs."
        )

    for sub_idx in substrate_indices:
        graph_seed = _seed32(seed, "micro_graph", sub_idx, micro_ensemble, micro_n, micro_max_out, micro_avg_degree)
        gram_seed = _seed32(seed, "micro_grammar", sub_idx, micro_ensemble, micro_n, micro_max_out, micro_avg_degree)

        g = _micro_sample_graph(
            ensemble=micro_ensemble,
            n_nodes=int(micro_n),
            seed=int(graph_seed),
            avg_degree=float(micro_avg_degree),
            max_out=int(micro_max_out),
        )
        gr0 = Grammar.random_binary(g, seed=int(gram_seed), enforce_surjective=surjective)
        gr = project_to_consistent(gr0, mode=proj_mode)

        pockets: List[Set[int]] = []
        centers: List[int] = []
        tries = 0
        while len(pockets) < int(args.n_pockets) and tries < int(args.max_tries):
            tries += 1
            pseed = _seed32(seed, "pocket", sub_idx, tries)
            try:
                vis_set, _meta = _call_with_supported_kwargs(
                    sample_persistent_observer,
                    gr,
                    pocket_size=int(pocket_size),
                    closure_radius=int(closure_radius),
                    max_visible_fraction=float(max_visible_fraction),
                    seed=int(pseed),
                    use_condensation=True,
                )
                if not vis_set:
                    continue
                vis = set(int(v) for v in vis_set)
                if vis in pockets:
                    continue
                pockets.append(vis)
                centers.append(_center_vertex(g, list(vis)))
            except Exception:
                continue

        dist_hist = Counter()
        dists: List[int] = []
        for i in range(len(centers)):
            dist_map = _bfs_distances_undirected(g, centers[i])
            for j in range(i + 1, len(centers)):
                d = dist_map.get(centers[j], None)
                if d is None or d >= 10**9:
                    continue
                dists.append(int(d))
                dist_hist[int(d)] += 1

        mean_d = float(sum(dists) / len(dists)) if dists else float("nan")
        std_d = (
            float(math.sqrt(sum((x - mean_d) ** 2 for x in dists) / max(1, len(dists) - 1)))
            if len(dists) > 1
            else 0.0
        )

        res = {
            "run_dir": str(run_dir),
            "config_path": str(cfg_path),
            "N": int(args.N),
            "substrate_index": int(sub_idx),
            "micro": {
                "mode": micro_mode,
                "ensemble": micro_ensemble,
                "n_nodes": int(micro_n),
                "max_out": int(micro_max_out),
                "avg_degree": float(micro_avg_degree),
            },
            "observer_params": {
                "pocket_size": int(pocket_size),
                "closure_radius": int(closure_radius),
                "max_visible_fraction": float(max_visible_fraction),
            },
            "n_pockets_target": int(args.n_pockets),
            "n_pockets_sampled": int(len(pockets)),
            "n_pairs": int(len(dists)),
            "mean_geodesic": mean_d,
            "std_geodesic": std_d,
            "hist_geodesic": {str(k): int(v) for k, v in sorted(dist_hist.items())},
            "pocket_sizes": [int(len(p)) for p in pockets],
            "center_vertices": [int(c) for c in centers],
        }

        out_path = run_dir / f"pocket_geodesics_N{int(args.N)}_sub{sub_idx}.json"
        out_path.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
