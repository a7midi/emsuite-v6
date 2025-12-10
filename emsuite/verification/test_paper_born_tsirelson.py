# emsuite/verification/test_paper_born_tsirelson.py
from __future__ import annotations

import math

from emsuite.physics.quantum import born_dephasing_average, tsirelson_chsh_norm_example


def test_born_limit_by_exact_dephasing_model():
    N = 32
    PO = 7
    avg = born_dephasing_average(N, PO)
    assert abs(avg - (PO / N)) < 1e-12


def test_tsirelson_bound_operator_norm():
    norm = tsirelson_chsh_norm_example()
    assert norm <= 2.0 * math.sqrt(2.0) + 1e-12
