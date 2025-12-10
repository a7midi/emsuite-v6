# emsuite/physics/transfer.py
from __future__ import annotations

from typing import Callable, Sequence, Set, Tuple
import math

from emsuite.core.grammar import Grammar, Symbol
from emsuite.physics.second_law import reachable_next_visibles


def transfer_support(grammar: Grammar, visible: Sequence, x: Tuple[Symbol, ...]) -> Set[Tuple[Symbol, ...]]:
    return reachable_next_visibles(grammar, visible, x)


def L(grammar: Grammar, visible: Sequence, f: Callable[[Tuple[Symbol, ...]], float], x: Tuple[Symbol, ...]) -> float:
    """
    (Lf)(x) = (1/|Λ(x)|) * sum_{y∈Λ(x)} f(y)
    """
    sup = transfer_support(grammar, visible, x)
    if not sup:
        return 0.0
    return sum(f(y) for y in sup) / float(len(sup))


def L1_is_1(grammar: Grammar, visible: Sequence, x: Tuple[Symbol, ...]) -> bool:
    return abs(L(grammar, visible, lambda _y: 1.0, x) - 1.0) < 1e-12
