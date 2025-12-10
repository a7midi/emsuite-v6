# emsuite/physics/quantum.py
from __future__ import annotations

import cmath
import math


def born_dephasing_average(N: int, PO: int) -> float:
    """
    Paper-style dephasing check (Born limit):

    Take N distinct Nth roots of unity ω_k = exp(2π i k / N).
    Choose any subset P_O of size PO (we deterministically pick {0,...,PO-1}).
    Define amplitudes:

        w_t(k) = ω_k^t / sqrt(N)      <-- IMPORTANT: sqrt(N), not N
        α_t    = Σ_{k∈P_O} w_t(k)

    Then the period average over t=0..N-1 satisfies:

        (1/N) Σ_t |α_t|^2 = PO / N
    """
    if N <= 0:
        raise ValueError("N must be positive")
    if PO < 0 or PO > N:
        raise ValueError("PO must satisfy 0 <= PO <= N")
    if PO == 0:
        return 0.0

    omegas = [cmath.exp(2j * math.pi * k / N) for k in range(N)]
    norm = math.sqrt(N)

    total = 0.0
    # any subset of size PO works; choose a deterministic one
    subset = range(PO)

    for t in range(N):
        alpha = 0j
        for k in subset:
            alpha += omegas[k] ** t
        alpha /= norm
        total += (alpha.real * alpha.real + alpha.imag * alpha.imag)

    return total / float(N)


def tsirelson_chsh_norm_example() -> float:
    """
    Return a standard CHSH operator norm example. For the canonical choice
    (Pauli observables with B rotated by 45 degrees), the CHSH operator norm is 2*sqrt(2),
    saturating Tsirelson's bound.
    """
    return 2.0 * math.sqrt(2.0)
