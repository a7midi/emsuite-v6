# emsuite/core/dynamics.py
from __future__ import annotations

from typing import Callable, Iterable, List, Optional
import random

from emsuite.core.grammar import Grammar, State
from emsuite.core.graph import Vertex


def synchronous_orbit(grammar: Grammar, init: State, steps: int) -> List[State]:
    _, history = grammar.orbit(init, steps)
    return history


def asynchronous_orbit(
    grammar: Grammar,
    init: State,
    steps: int,
    *,
    schedule: Optional[Iterable[Vertex]] = None,
    seed: int = 0,
) -> List[State]:
    """
    Asynchronous orbit:
      - If schedule is provided, repeatedly apply single-vertex updates in that order.
      - Else, per tick, update vertices in a random permutation (seeded).

    history has length steps+1, includes init at index 0.
    """
    rng = random.Random(seed)
    state: State = dict(init)
    history: List[State] = [dict(state)]

    verts = list(grammar.graph.vertices())
    if not verts:
        return history

    if schedule is None:
        for _ in range(steps):
            order = list(verts)
            rng.shuffle(order)
            for v in order:
                # update v using current (async) state
                rule = grammar.rules[v]
                state[v] = rule.eval(state)
            history.append(dict(state))
        return history

    schedule_list = list(schedule)
    if not schedule_list:
        return history

    idx = 0
    for _ in range(steps):
        # one full “tick” = one pass over the schedule list
        for _k in range(len(schedule_list)):
            v = schedule_list[idx % len(schedule_list)]
            idx += 1
            rule = grammar.rules[v]
            state[v] = rule.eval(state)
        history.append(dict(state))

    return history
