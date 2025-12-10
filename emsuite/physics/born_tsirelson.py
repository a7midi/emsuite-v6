from typing import List


def born_dephasing_average(N: int, PO: int) -> float:
    """
    Thm B.10 style dephasing toy:
      - N paths with distinct Nth roots of unity ω_k
      - pick a subset P_O of size PO
      - α_t = (1/sqrt(N)) * sum_{k in P_O} ω_k^t
      - average_t |α_t|^2 over t=0..N-1 equals |P_O|/N

    NOTE: The correct normalization for the test (and orthogonality identity)
    is 1/sqrt(N), not 1/N.
    """
    N = int(N)
    PO = int(PO)
    if N <= 0:
        return 0.0
    PO = max(0, min(PO, N))
    if PO == 0:
        return 0.0

    omega: List[complex] = [cmath.exp(2j * math.pi * k / N) for k in range(N)]
    inv_sqrtN = 1.0 / math.sqrt(N)

    total = 0.0
    for t in range(N):
        # choosing the first PO phases is fine; distinctness is what matters
        alpha = sum((omega[k] ** t) for k in range(PO)) * inv_sqrtN
        total += (alpha.real * alpha.real + alpha.imag * alpha.imag)

    return total / float(N)


# If your tsirelson test imports helper names from here, keep these aliases.
def chsh_operator_norm() -> float:
    # Standard Tsirelson bound for CHSH
    return 2.0 * math.sqrt(2.0)


def tsirelson_bound_operator_norm() -> float:
    return chsh_operator_norm()