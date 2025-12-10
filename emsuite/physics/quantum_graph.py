from __future__ import annotations

"""emsuite.physics.quantum_graph

Graph-wired "Born via dephasing" toy experiments.

The suite already has a clean algebraic dephasing identity check in
emsuite.physics.quantum.born_dephasing_average(N, PO).

This module connects that identity to *actual graphs*:

  - enumerate a finite set of directed paths between (sources, sinks)
  - choose an "observable" as a subset of paths (e.g. those crossing a region)
  - assign distinct Nth-root phases to paths
  - verify the Cesàro average of |amplitude_t|^2 equals |subset|/|all|

This is still a toy model (phases are injected), but the *combinatorics* of the
observable probability now come from the graph's causal structure.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

import cmath
import math

from emsuite.core.graph import DiGraph, Vertex


PathT = Tuple[Vertex, ...]


def enumerate_simple_paths(
    g: DiGraph,
    sources: Iterable[Vertex],
    sinks: Iterable[Vertex],
    *,
    max_len: Optional[int] = None,
    max_paths: Optional[int] = None,
) -> List[PathT]:
    """Enumerate simple directed paths from any source to any sink.

    This is intended for tiny DAG-like graphs. For cyclic graphs, set max_len.

    Returns paths as tuples of vertices (including endpoints).
    """
    srcs = list(sources)
    dsts = set(sinks)
    out: List[PathT] = []

    max_len_i = None if max_len is None else int(max_len)

    def dfs(curr: Vertex, path: List[Vertex], seen: Set[Vertex]) -> None:
        nonlocal out
        if max_paths is not None and len(out) >= int(max_paths):
            return
        if curr in dsts:
            out.append(tuple(path))
            return
        if max_len_i is not None and len(path) >= max_len_i:
            return
        for nxt in g.successors(curr):
            if nxt in seen:
                continue
            seen.add(nxt)
            path.append(nxt)
            dfs(nxt, path, seen)
            path.pop()
            seen.remove(nxt)

    for s in srcs:
        dfs(s, [s], {s})

    return out


def born_cesaro_average_from_path_subset(n_paths: int, subset_indices: Sequence[int]) -> float:
    """Compute Cesàro average of |amp_t|^2 with path phases ω_k = exp(2π i k/N).

    amp_t = (1/N) * sum_{k in subset} ω_k^t, t=0..N-1
    returns mean_t |amp_t|^2.

    For distinct roots of unity this equals |subset|/N exactly in exact arithmetic.
    """
    N = int(n_paths)
    if N <= 0:
        raise ValueError("n_paths must be positive")
    subset = [int(k) for k in subset_indices if 0 <= int(k) < N]
    if not subset:
        return 0.0

    omega = cmath.exp(2j * math.pi / float(N))
    total = 0.0
    for t in range(N):
        amp = 0j
        for k in subset:
            amp += omega ** (k * t)
        amp /= math.sqrt(float(N))
        total += (amp.real * amp.real + amp.imag * amp.imag)
    return float(total / float(N))


def born_cesaro_average_for_graph_observable(
    g: DiGraph,
    *,
    sources: Iterable[Vertex],
    sinks: Iterable[Vertex],
    observable: Callable[[PathT], bool],
    max_len: Optional[int] = None,
    max_paths: Optional[int] = None,
) -> Tuple[float, int, int]:
    """Enumerate paths and compute Born Cesàro average for an observable subset.

    Returns (avg, N_paths, subset_size).
    """
    paths = enumerate_simple_paths(g, sources, sinks, max_len=max_len, max_paths=max_paths)
    N = len(paths)
    subset_idx = [i for i, p in enumerate(paths) if observable(p)]
    avg = born_cesaro_average_from_path_subset(N, subset_idx)
    return float(avg), int(N), int(len(subset_idx))
