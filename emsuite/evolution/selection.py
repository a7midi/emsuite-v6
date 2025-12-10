from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional, Callable
from collections import Counter
import hashlib
import random
import inspect

from emsuite.core.graph import DiGraph, Vertex
from emsuite.core.grammar import Grammar
from emsuite.core.projection import find_diamonds, project_to_consistent
from emsuite.physics.entropy import entropy_growth_rate
from emsuite.physics.observers import sample_persistent_observer


def _stable_key(x: Any) -> tuple[str, str]:
    # Deterministic across runs as long as str(x) is stable (ints/strings are ideal).
    return (type(x).__name__, str(x))


def _call_with_supported_kwargs(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """
    Call fn filtering kwargs to only those supported by fn's signature.
    This makes the caller robust to signature drift in the callee.
    """
    allowed = set(inspect.signature(fn).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return fn(*args, **filtered)


def _seed32(*parts: object) -> int:
    h = hashlib.blake2b(digest_size=4)
    for p in parts:
        if isinstance(p, (bytes, bytearray)):
            h.update(bytes(p))
        else:
            h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest(), "little")


def _graph_digest_bytes(g: DiGraph) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    verts = sorted(list(g.vertices()), key=_stable_key)
    for v in verts:
        h.update(str(v).encode("utf-8"))
        h.update(b";")
    for u in verts:
        succ = sorted(list(g.successors(u)), key=_stable_key)
        for v in succ:
            h.update(str(u).encode("utf-8"))
            h.update(b"->")
            h.update(str(v).encode("utf-8"))
            h.update(b";")
    return h.digest()


def _grammar_digest_bytes(gr: Grammar) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    verts = sorted(list(gr.graph.vertices()), key=_stable_key)

    for v in verts:
        A = gr.alphabets[v]
        h.update(str(v).encode("utf-8"))
        h.update(b":A=")
        h.update(",".join(str(a) for a in A).encode("utf-8"))
        h.update(b";")

        rule = gr.rules[v]
        h.update(b"P=")
        h.update(",".join(str(p) for p in rule.preds).encode("utf-8"))
        h.update(b";T=")

        # Safer sorting: symbols may not be orderable, so sort by their str()
        items = sorted(
            rule.table.items(),
            key=lambda kv: (tuple(map(str, kv[0])), str(kv[1])),
        )
        for inp, out in items:
            h.update(b"(")
            h.update(",".join(str(x) for x in inp).encode("utf-8"))
            h.update(b")->")
            h.update(str(out).encode("utf-8"))
            h.update(b";")

    return h.digest()


def _safe_remove_edge(g: DiGraph, u: Vertex, v: Vertex) -> None:
    """
    Remove edge robustly even if DiGraph.remove_edge isn't implemented.
    """
    rem = getattr(g, "remove_edge", None)
    if callable(rem):
        rem(u, v)
        return

    # Fallback: attempt to mutate internal adjacency dicts if present.
    succ = getattr(g, "_succ", None)
    pred = getattr(g, "_pred", None)
    try:
        if isinstance(succ, dict):
            if u in succ and hasattr(succ[u], "discard"):
                succ[u].discard(v)
        if isinstance(pred, dict):
            if v in pred and hasattr(pred[v], "discard"):
                pred[v].discard(u)
    except Exception:
        # If we can't remove, better to fail silently than crash evolution.
        pass


def measure_topology(graph: DiGraph) -> Dict[str, float]:
    verts = list(graph.vertices())
    n = len(verts)
    if n == 0:
        return {
            "avg_out_degree": 0.0,
            "avg_in_degree": 0.0,
            "diamond_fraction": 0.0,
            "cycle_fraction": 0.0,
            "n_scc": 0.0,
        }

    total_out = sum(graph.out_degree(v) for v in verts)
    total_in = sum(graph.in_degree(v) for v in verts)

    dag, scc_of = graph.condensation()
    comp_sizes = Counter(scc_of.values()) if isinstance(scc_of, dict) else Counter()
    nodes_in_cycles = sum(sz for sz in comp_sizes.values() if sz > 1)
    cycle_fraction = nodes_in_cycles / float(n)
    n_scc = float(len(comp_sizes)) if comp_sizes else float(len(list(dag.vertices())))

    dag_verts = list(dag.vertices())
    m = len(dag_verts)
    if m == 0:
        diamond_fraction = 0.0
    else:
        diamonds = find_diamonds(dag)  # avoid SCC diamond blowups
        if diamonds:
            diamond_nodes = set()
            for d in diamonds:
                diamond_nodes.update([d.i, d.v, d.w, d.x])
            diamond_fraction = len(diamond_nodes) / float(m)
        else:
            diamond_fraction = 0.0

    return {
        "avg_out_degree": float(total_out / n),
        "avg_in_degree": float(total_in / n),
        "diamond_fraction": float(diamond_fraction),
        "cycle_fraction": float(cycle_fraction),
        "n_scc": float(n_scc),
    }


@dataclass
class EvolutionConfig:
    # Core
    n_nodes: int = 8
    population_size: int = 64
    pop_size: Optional[int] = None  # alias
    generations: int = 40
    n_generations: Optional[int] = None  # alias
    elite_fraction: float = 0.25

    # Initial graph
    edge_prob: float = 0.25

    # Mutation controls
    mutations_per_child: int = 2
    mutation_rate: Optional[float] = None
    graph_mutation_add_prob: float = 0.5
    graph_mutation_remove_prob: float = 0.5

    # Grammar / projection
    projection_mode: str = "coarsen"
    enforce_surjective_rules: bool = False

    # ---- Observer locality / pocket pressure ----
    # Option A: local closure horizon (predecessor-distance)
    observer_closure_radius: Optional[int] = 2
    # Option D: pocket sampling on condensation SCC structure
    observer_sample_on_condensation: bool = True
    # optional rejection: avoid observers that become global
    observer_max_visible_fraction: Optional[float] = 0.85

    # Option B: multiple pockets per graph
    observer_pocket_size: int = 1
    observers_per_eval: int = 8

    # Option C: reward nontrivial hidden state
    fitness_hidden_fraction_power: float = 1.0
    min_hidden_fraction: float = 0.0  # if >0, skip observers that are too global

    # Entropy eval params
    steps: int = 3
    entropy_method: str = "local"

    # SCC normalization (optional, default OFF)
    use_condensation_for_fitness: bool = False
    scc_density_normalize: bool = False

    # Seeds
    random_seed: int = 0
    seed: Optional[int] = None  # alias

    def __post_init__(self) -> None:
        if self.pop_size is not None:
            self.population_size = int(self.pop_size)
        if self.n_generations is not None:
            self.generations = int(self.n_generations)
        if self.seed is not None:
            self.random_seed = int(self.seed)

        if self.mutation_rate is not None:
            p = float(self.mutation_rate)
            p = max(0.0, min(1.0, p))
            self.graph_mutation_add_prob = p
            self.graph_mutation_remove_prob = p


@dataclass
class Individual:
    graph: DiGraph
    grammar: Grammar


def _random_graph(cfg: EvolutionConfig, rng: random.Random) -> DiGraph:
    g = DiGraph()
    for v in range(cfg.n_nodes):
        g.add_vertex(v)
    for u in range(cfg.n_nodes):
        for v in range(cfg.n_nodes):
            if u == v:
                continue
            if rng.random() < cfg.edge_prob:
                g.add_edge(u, v)
    return g


def _random_grammar_for_graph(cfg: EvolutionConfig, g: DiGraph, seed: int) -> Grammar:
    return Grammar.random_binary(
        g,
        seed=seed,
        enforce_surjective=bool(cfg.enforce_surjective_rules),
    )


def _mutate_graph(cfg: EvolutionConfig, g: DiGraph, rng: random.Random) -> None:
    verts = list(g.vertices())
    if len(verts) < 2:
        return

    for _ in range(max(1, int(cfg.mutations_per_child))):
        # remove edge
        if rng.random() < float(cfg.graph_mutation_remove_prob):
            edges: List[Tuple[Vertex, Vertex]] = []
            vv = list(g.vertices())
            for u in vv:
                for v in list(g.successors(u)):
                    edges.append((u, v))
            if edges:
                u, v = rng.choice(edges)
                _safe_remove_edge(g, u, v)

        # add edge
        if rng.random() < float(cfg.graph_mutation_add_prob):
            u = rng.choice(verts)
            v = rng.choice(verts)
            if u != v and v not in g.successors(u):
                g.add_edge(u, v)


def _entropy_score(cfg: EvolutionConfig, gen: int, ind: Individual) -> float:
    """
    Deterministic, order-independent evaluation:
      eval_seed = H(cfg_seed, gen, graph_digest, grammar_digest)

    Adds:
      - local observer closure (observer_closure_radius),
      - pocket re-sampling to avoid too-global observers,
      - hidden-fraction-based weighting of entropy.
    """
    graph_digest = _graph_digest_bytes(ind.graph)
    gram_digest = _grammar_digest_bytes(ind.grammar)
    eval_seed = _seed32(cfg.random_seed, gen, graph_digest, gram_digest)

    # Project once (pure; use a copy to be safe)
    grammar_star = project_to_consistent(ind.grammar, mode=cfg.projection_mode)

    V_list = list(grammar_star.graph.vertices())
    n_total = len(V_list)
    if n_total == 0:
        return 0.0

    # Observer locality / pocket pressure configuration
    max_frac = getattr(cfg, "max_visible_fraction", None)
    if max_frac is None:
        max_frac = getattr(cfg, "observer_max_visible_fraction", None)

    closure_radius = getattr(cfg, "closure_radius", None)
    if closure_radius is None:
        closure_radius = getattr(cfg, "observer_closure_radius", None)

    sample_on_cond = bool(
        getattr(cfg, "use_condensation_for_observers", False)
        or getattr(cfg, "observer_sample_on_condensation", False)
    )

    resample_attempts = int(getattr(cfg, "observer_resample_attempts", 25))
    if resample_attempts < 1:
        resample_attempts = 1

    vals: List[float] = []
    # One RNG per individual to drive observer selection
    rng_obs = random.Random(eval_seed)

    for k in range(max(1, int(cfg.observers_per_eval))):
        # resample multiple candidate observers and pick the “least global”
        best_obs = None
        best_vis_frac = 1.1  # > 1.0 sentinel

        for _ in range(resample_attempts):
            cand = _call_with_supported_kwargs(
                sample_persistent_observer,
                grammar_star,
                rng=rng_obs,
                pocket_size=int(getattr(cfg, "pocket_size", getattr(cfg, "observer_pocket_size", 1))),
                closure_radius=closure_radius,
                radius=closure_radius,  # alias for older sampler variants
                max_visible_fraction=None,  # we enforce max_visible_fraction externally
                sample_on_condensation=sample_on_cond,
                use_condensation=sample_on_cond,          # alias
                sample_on_condensation_dag=sample_on_cond # alias
            )

            cand_vis_set = set(getattr(cand, "visible", []))
            vis_frac = len(cand_vis_set) / float(n_total)

            # track least-global candidate in case we can’t meet max_visible_fraction
            if vis_frac < best_vis_frac:
                best_vis_frac = vis_frac
                best_obs = cand

            if (max_frac is None) or (vis_frac <= float(max_frac)):
                # good enough; accept immediately
                break

        if best_obs is None:
            # should not happen, but be defensive
            continue

        obs = best_obs
        vis_set = set(getattr(obs, "visible", set()))
        if not vis_set:
            continue

        # deterministic visible ordering (sets are unordered)
        visible_nodes = sorted(vis_set, key=_stable_key)

        hidden_frac = 1.0 - (len(visible_nodes) / float(n_total))
        if hidden_frac < float(cfg.min_hidden_fraction):
            continue

        ent_seed = _seed32(eval_seed, "ent", k)
        v = entropy_growth_rate(
            grammar_star,
            visible_nodes,
            steps=int(cfg.steps),
            seed=int(ent_seed),
            method=str(cfg.entropy_method),
        )

        try:
            deltaS = max(0.0, float(v))
        except Exception:
            continue

        # Hidden-fraction weighting (non-ad-hoc pocket “pressure”)
        power = float(cfg.fitness_hidden_fraction_power)
        if power != 0.0:
            weight = max(0.0, hidden_frac) ** power
        else:
            weight = 1.0

        vals.append(deltaS * weight)

    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))


def initialise_population(cfg: EvolutionConfig) -> List[Individual]:
    rng = random.Random(cfg.random_seed)
    pop: List[Individual] = []
    for i in range(int(cfg.population_size)):
        g = _random_graph(cfg, rng)
        gr_seed = _seed32(cfg.random_seed, "init_grammar", i, _graph_digest_bytes(g))
        grammar = _random_grammar_for_graph(cfg, g, seed=int(gr_seed))
        pop.append(Individual(graph=g, grammar=grammar))
    return pop


def evolve_population(cfg: EvolutionConfig) -> Tuple[List[Individual], Dict[str, float]]:
    """
    Run evolutionary loop with entropy-based fitness and observer locality.

    Returns:
      - final population (list of Individuals)
      - aggregate topology stats over final population
    """
    cfg.population_size = int(cfg.population_size)
    cfg.generations = int(cfg.generations)

    search_rng = random.Random(_seed32(cfg.random_seed, "search"))
    population = initialise_population(cfg)

    for gen in range(cfg.generations):
        scored: List[Tuple[float, bytes, Individual, Dict[str, float]]] = []

        for ind in population:
            topo = measure_topology(ind.graph)
            ent = _entropy_score(cfg, gen, ind)

            fitness = ent
            if cfg.use_condensation_for_fitness and cfg.scc_density_normalize:
                dag, _ = ind.graph.condensation()
                vol = len(list(dag.vertices()))
                raw_n = len(list(ind.graph.vertices()))
                frac = (vol / float(raw_n)) if raw_n > 0 else 0.0
                fitness = fitness * frac

            # deterministic tie-break: combine graph+grammar digests
            dig = hashlib.blake2b(_graph_digest_bytes(ind.graph) + _grammar_digest_bytes(ind.grammar),
                                  digest_size=16).digest()
            scored.append((float(fitness), dig, ind, topo))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

        elite_count = max(1, int(cfg.population_size * float(cfg.elite_fraction)))
        elites = scored[:elite_count]

        new_pop: List[Individual] = [ind for _, _, ind, _ in elites]

        while len(new_pop) < cfg.population_size:
            parent = search_rng.choice(elites)[2]

            child_graph = DiGraph()
            parent_verts = list(parent.graph.vertices())
            for v in parent_verts:
                child_graph.add_vertex(v)
            for u in parent_verts:
                for v in list(parent.graph.successors(u)):
                    child_graph.add_edge(u, v)

            _mutate_graph(cfg, child_graph, search_rng)

            child_seed = _seed32(cfg.random_seed, "child_grammar", gen, len(new_pop),
                                 _graph_digest_bytes(child_graph))
            child_grammar = _random_grammar_for_graph(cfg, child_graph, int(child_seed))

            new_pop.append(Individual(graph=child_graph, grammar=child_grammar))

        population = new_pop

    keys = ["avg_out_degree", "avg_in_degree", "diamond_fraction", "cycle_fraction", "n_scc"]
    agg = {k: 0.0 for k in keys}
    for ind in population:
        topo = measure_topology(ind.graph)
        for k in keys:
            agg[k] += float(topo.get(k, 0.0))
    for k in keys:
        agg[k] /= float(len(population)) if population else 1.0

    return population, agg
