# emsuite/core/graph.py
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import DefaultDict, Dict, Iterable, Iterator, List, Optional, Set, Tuple, TypeAlias

Vertex: TypeAlias = object


def _stable_key(x: object) -> Tuple[str, str]:
    # Avoid depending on repr() containing memory addresses.
    return (type(x).__name__, str(x))


@dataclass(frozen=True)
class Diamond:
    i: Vertex
    v: Vertex
    w: Vertex
    x: Vertex


class DiGraph:
    """
    Simple directed graph with predecessor/successor adjacency sets.

    Notes on determinism:
      - Internal adjacency is stored in sets (fast membership).
      - Algorithms that need a deterministic traversal sort by a stable key.
    """

    def __init__(self) -> None:
        self._succ: DefaultDict[Vertex, Set[Vertex]] = defaultdict(set)
        self._pred: DefaultDict[Vertex, Set[Vertex]] = defaultdict(set)

    # ----------------------------
    # Basic construction / access
    # ----------------------------
    def add_vertex(self, v: Vertex) -> None:
        _ = self._succ[v]
        _ = self._pred[v]

    def add_edge(self, u: Vertex, v: Vertex) -> None:
        self.add_vertex(u)
        self.add_vertex(v)
        self._succ[u].add(v)
        self._pred[v].add(u)

    def remove_edge(self, u: Vertex, v: Vertex) -> None:
        """
        Remove edge u->v if present. No-op if absent.
        """
        if u in self._succ and v in self._succ[u]:
            self._succ[u].remove(v)
        if v in self._pred and u in self._pred[v]:
            self._pred[v].remove(u)

    def has_edge(self, u: Vertex, v: Vertex) -> bool:
        return u in self._succ and v in self._succ[u]

    def vertices(self) -> List[Vertex]:
        # Union of keys is safest; some isolated vertices exist only as pred/succ keys.
        keys = set(self._succ.keys()) | set(self._pred.keys())
        return sorted(keys, key=_stable_key)

    def successors(self, v: Vertex) -> Set[Vertex]:
        return set(self._succ.get(v, set()))

    def predecessors(self, v: Vertex) -> Set[Vertex]:
        return set(self._pred.get(v, set()))

    def out_degree(self, v: Vertex) -> int:
        return len(self._succ.get(v, set()))

    def in_degree(self, v: Vertex) -> int:
        return len(self._pred.get(v, set()))

    def edges(self) -> Iterator[Tuple[Vertex, Vertex]]:
        for u in self.vertices():
            for v in sorted(self._succ.get(u, set()), key=_stable_key):
                yield u, v

    def copy(self) -> "DiGraph":
        g = DiGraph()
        for v in self.vertices():
            g.add_vertex(v)
        for u, v in self.edges():
            g.add_edge(u, v)
        return g

    # ----------------------------
    # SCC / condensation
    # ----------------------------
    def strongly_connected_components(self) -> List[List[Vertex]]:
        """
        Tarjan SCC algorithm. Returns list of SCCs (each SCC is a list of vertices).
        Deterministic up to stable_key ordering.
        """
        index = 0
        stack: List[Vertex] = []
        onstack: Set[Vertex] = set()
        indices: Dict[Vertex, int] = {}
        lowlink: Dict[Vertex, int] = {}
        sccs: List[List[Vertex]] = []

        def strongconnect(v: Vertex) -> None:
            nonlocal index
            indices[v] = index
            lowlink[v] = index
            index += 1
            stack.append(v)
            onstack.add(v)

            for w in sorted(self._succ.get(v, set()), key=_stable_key):
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in onstack:
                    lowlink[v] = min(lowlink[v], indices[w])

            if lowlink[v] == indices[v]:
                comp: List[Vertex] = []
                while True:
                    w = stack.pop()
                    onstack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                comp.sort(key=_stable_key)
                sccs.append(comp)

        for v in self.vertices():
            if v not in indices:
                strongconnect(v)

        # Deterministic ordering of SCCs
        sccs.sort(key=lambda comp: tuple(_stable_key(x) for x in comp))
        return sccs

    def condensation(self) -> Tuple["DiGraph", Dict[Vertex, int]]:
        """
        Return (condensation_DAG, component_id_map).

        condensation_DAG has vertices 0..k-1 for k SCCs.
        """
        sccs = self.strongly_connected_components()
        comp_of: Dict[Vertex, int] = {}
        for cid, comp in enumerate(sccs):
            for v in comp:
                comp_of[v] = cid

        dag = DiGraph()
        for cid in range(len(sccs)):
            dag.add_vertex(cid)

        for u, v in self.edges():
            cu = comp_of[u]
            cv = comp_of[v]
            if cu != cv:
                dag.add_edge(cu, cv)

        return dag, comp_of

    # ----------------------------
    # DAG utilities
    # ----------------------------
    def topological_order(self) -> List[Vertex]:
        """
        Kahn topo sort. Raises ValueError if graph has cycles.
        """
        verts = self.vertices()
        indeg: Dict[Vertex, int] = {v: self.in_degree(v) for v in verts}
        q = deque([v for v in verts if indeg[v] == 0])

        out: List[Vertex] = []
        while q:
            v = q.popleft()
            out.append(v)
            for w in sorted(self._succ.get(v, set()), key=_stable_key):
                indeg[w] -= 1
                if indeg[w] == 0:
                    q.append(w)

        if len(out) != len(verts):
            raise ValueError("Graph contains a directed cycle; topological_order undefined.")
        return out

    def depth_map(self) -> Dict[Vertex, int]:
        """
        Longest-path-from-sources depth on a DAG.
        """
        order = self.topological_order()
        depth: Dict[Vertex, int] = {v: 0 for v in order}
        for u in order:
            for w in sorted(self._succ.get(u, set()), key=_stable_key):
                depth[w] = max(depth[w], depth[u] + 1)
        return depth

    # ----------------------------
    # Distances / balls (optional)
    # ----------------------------
    def bfs_ball_size(self, source: Vertex, r: int) -> int:
        """
        Undirected-style ball size where distance counts hops along directed edges.
        Uses directed out-edges only (future ball). For past-ball, traverse predecessors.
        """
        if r < 0:
            return 0
        seen: Set[Vertex] = {source}
        q = deque([(source, 0)])
        while q:
            v, d = q.popleft()
            if d == r:
                continue
            for w in self._succ.get(v, set()):
                if w not in seen:
                    seen.add(w)
                    q.append((w, d + 1))
        return len(seen)
