# emsuite/analysis/micro_profile.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any


@dataclass(frozen=True)
class MicroProfile:
    # Core means (on condensation DAG unless otherwise stated)
    avg_out_degree: float
    avg_in_degree: float

    # Raw cycle/condensation diagnostics
    cycle_fraction: float              # fraction of raw vertices in SCC size>1
    n_scc_mean: float                  # number of SCCs (|G↓|) averaged across graphs
    diamond_fraction: float            # fraction of condensation vertices in ≥1 diamond

    # Distributions for macro synthesis
    depth_pmf: Dict[int, float]        # depth distribution on G↓
    in_degree_pmf: Dict[int, float]    # in-degree distribution on G↓
    out_degree_pmf: Dict[int, float]   # out-degree distribution on G↓
    edge_span_pmf: Dict[int, float]    # depth(v)-depth(u) for edges u->v in G↓

    # A very lightweight “locality-ish” statistic
    pred_overlap_mean: float           # mean Jaccard overlap of predecessor sets among same-depth nodes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "avg_out_degree": self.avg_out_degree,
            "avg_in_degree": self.avg_in_degree,
            "cycle_fraction": self.cycle_fraction,
            "n_scc_mean": self.n_scc_mean,
            "diamond_fraction": self.diamond_fraction,
            "depth_pmf": dict(self.depth_pmf),
            "in_degree_pmf": dict(self.in_degree_pmf),
            "out_degree_pmf": dict(self.out_degree_pmf),
            "edge_span_pmf": dict(self.edge_span_pmf),
            "pred_overlap_mean": self.pred_overlap_mean,
        }
