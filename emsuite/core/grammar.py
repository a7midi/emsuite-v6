# emsuite/core/grammar.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, List, Tuple, TypeAlias
import itertools
import random

from emsuite.core.graph import DiGraph, Vertex

Symbol: TypeAlias = Hashable
InputTuple: TypeAlias = Tuple[Symbol, ...]
State: TypeAlias = Dict[Vertex, Symbol]


def _stable_key(x: object) -> tuple[str, str]:
    return (type(x).__name__, str(x))


@dataclass(frozen=True)
class LocalRule:
    preds: Tuple[Vertex, ...]
    table: Dict[InputTuple, Symbol]

    def eval(self, state: State) -> Symbol:
        inp = tuple(state[p] for p in self.preds)
        return self.table[inp]


@dataclass(frozen=True)
class Grammar:
    graph: DiGraph
    rules: Dict[Vertex, LocalRule]
    alphabets: Dict[Vertex, Tuple[Symbol, ...]]

    @staticmethod
    def _full_domain(alphabets: List[Tuple[Symbol, ...]]) -> List[InputTuple]:
        if not alphabets:
            return [tuple()]
        return list(itertools.product(*alphabets))

    @classmethod
    def random_binary(
        cls,
        graph: DiGraph,
        seed: int = 0,
        *,
        enforce_surjective: bool = False,
        surjective_non_sources_only: bool = True,
    ) -> "Grammar":
        """
        Random binary grammar.

        If enforce_surjective=True, ensures each non-source λ_v hits both 0 and 1
        whenever possible. (Fast “flip one entry” construction; no rejection loops.)
        """
        rng = random.Random(seed)

        alphabets: Dict[Vertex, Tuple[Symbol, ...]] = {v: (0, 1) for v in graph.vertices()}
        rules: Dict[Vertex, LocalRule] = {}

        for v in graph.vertices():
            preds = tuple(sorted(graph.predecessors(v), key=_stable_key))
            pred_alphs = [alphabets[p] for p in preds]
            domain = cls._full_domain(pred_alphs)

            want_surj = bool(enforce_surjective)
            if surjective_non_sources_only and len(preds) == 0:
                want_surj = False
            if want_surj and len(domain) < 2:
                want_surj = False

            table: Dict[InputTuple, Symbol] = {inp: rng.choice(alphabets[v]) for inp in domain}

            if want_surj:
                vals = set(table.values())
                if vals != {0, 1}:
                    # Flip one random entry to the missing symbol.
                    missing = 0 if 0 not in vals else 1
                    inp0 = rng.choice(domain)
                    table[inp0] = missing

            rules[v] = LocalRule(preds=preds, table=table)

        return cls(graph=graph, rules=rules, alphabets=alphabets)

    @classmethod
    def random_qary(
        cls,
        graph: DiGraph,
        q: int,
        *,
        seed: int = 0,
        enforce_surjective: bool = False,
        surjective_non_sources_only: bool = True,
    ) -> "Grammar":
        """Random q-ary grammar on a fixed graph.

        This generalizes random_binary.

        - Each vertex v has alphabet Σ_v = {0,1,...,q-1}
        - Each local rule table λ_v : Π_{u∈Pred(v)} Σ_u → Σ_v is filled uniformly at random.

        If enforce_surjective=True, we ensure every symbol in Σ_v appears at least once
        in the table whenever this is combinatorially possible (i.e. |inputs| >= q).
        """
        q = int(q)
        if q <= 0:
            raise ValueError("q must be positive")
        if q == 2:
            return cls.random_binary(
                graph,
                seed=seed,
                enforce_surjective=enforce_surjective,
                surjective_non_sources_only=surjective_non_sources_only,
            )

        rng = random.Random(seed)

        rules: Dict[Vertex, LocalRule] = {}
        alphabets: Dict[Vertex, Alphabet] = {}

        for v in graph.vertices():
            preds = list(graph.predecessors(v))
            pred_alphs: List[Alphabet] = [tuple(range(q)) for _ in preds]
            input_tuples = list(itertools.product(*pred_alphs)) if preds else [()]

            sigma_v: Alphabet = tuple(range(q))
            alphabets[v] = sigma_v

            table: Dict[Tuple[int, ...], int] = {}

            do_surj = bool(enforce_surjective) and (not preds or not (surjective_non_sources_only and len(preds) == 0))
            # For sources (no preds), surjectivity is not meaningful; keep random assignment.
            if len(input_tuples) >= q and enforce_surjective and (not (surjective_non_sources_only and len(preds) == 0)):
                outputs = list(range(q))
                # fill remaining with random symbols
                outputs += [rng.randrange(q) for _ in range(len(input_tuples) - q)]
                rng.shuffle(outputs)
            else:
                outputs = [rng.randrange(q) for _ in range(len(input_tuples))]

            for inp, out_sym in zip(input_tuples, outputs):
                table[tuple(int(x) for x in inp)] = int(out_sym)

            rules[v] = LocalRule(preds=preds, table=table)

        return cls(graph=graph, alphabets=alphabets, rules=rules)


    def random_state(self, seed: int = 0) -> State:
        rng = random.Random(seed)
        return {v: rng.choice(self.alphabets[v]) for v in self.graph.vertices()}

    def update(self, state: State) -> State:
        for v in self.graph.vertices():
            if v not in state:
                raise KeyError(f"State missing vertex {v!r}")

        new_state: State = {}
        for v, rule in self.rules.items():
            new_state[v] = rule.eval(state)
        return new_state

    def orbit(self, init: State, steps: int) -> Tuple[State, List[State]]:
        if steps < 0:
            raise ValueError("steps must be >= 0")

        state: State = dict(init)
        history: List[State] = [dict(state)]

        for _ in range(steps):
            state = self.update(state)
            history.append(dict(state))

        return state, history

    def surjectivity_report(self) -> Dict[Vertex, bool]:
        out: Dict[Vertex, bool] = {}
        for v, rule in self.rules.items():
            A = set(self.alphabets[v])
            image = set(rule.table.values())
            out[v] = (image == A)
        return out

    def surjectivity_ratio(self) -> float:
        rep = self.surjectivity_report()
        if not rep:
            return 0.0
        return sum(1 for ok in rep.values() if ok) / float(len(rep))
