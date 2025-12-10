# emsuite/scripts/run_4d_alpha_demo.py

from emsuite.core.graph import DiGraph
from emsuite.analysis.cones import estimate_cone_dimension_paths
from emsuite.physics.geometry import estimate_g_star, alpha_from_g_star
import math


def make_grid_4d(L: int) -> DiGraph:
    """
    Build a simple 4D DAG: vertices are (i,j,k,l) with 0<=i,j,k,l<L,
    and directed edges in the +i, +j, +k, +l directions.
    """
    g = DiGraph()
    for i in range(L):
        for j in range(L):
            for k in range(L):
                for l in range(L):
                    v = (i, j, k, l)
                    g.add_vertex(v)

    for i in range(L):
        for j in range(L):
            for k in range(L):
                for l in range(L):
                    v = (i, j, k, l)
                    if i + 1 < L:
                        g.add_edge(v, (i + 1, j, k, l))
                    if j + 1 < L:
                        g.add_edge(v, (i, j + 1, k, l))
                    if k + 1 < L:
                        g.add_edge(v, (i, j, k + 1, l))
                    if l + 1 < L:
                        g.add_edge(v, (i, j, k, l + 1))
    return g


def run() -> None:
    L = 8  # can increase later
    g = make_grid_4d(L=L)
    dag, _ = g.condensation()  # should already be a DAG, but we keep the pattern

    # 1) Dimension estimate from cone/path volumes
    D_mean, D_std, slopes = estimate_cone_dimension_paths(
        dag,
        r_values=[1, 2, 3, 4, 5, 6],
        n_targets=32,
        seed=0,
    )
    print(f"4D grid (L={L}) dimension estimate:")
    print("  D_mean:", D_mean, "std:", D_std, "n_slopes:", len(slopes))

    # 2) Einstein–Memory coupling g*
    g_info = estimate_g_star(dag, scales=[1, 2, 4, 8])
    print("Einstein–Memory estimate g* info:")
    print("  status:", g_info.get("status"))
    print("  g_star:", g_info.get("g_star"))
    print("  flow:", g_info.get("flow"))
    if "drift" in g_info:
        print("  drift:", g_info["drift"])

    g_star = g_info.get("g_star", None)
    if g_star is None or not isinstance(g_star, (int, float)) or not math.isfinite(g_star):
        print("Cannot compute alpha: g_star is not a finite value.")
        return

    # 3) Alpha normalization with q=2 and measured D_mean
    q = 2.0
    if D_mean <= 0.0:
        print("Cannot compute alpha: D_mean <= 0")
        return

    alpha = alpha_from_g_star(float(g_star), float(D_mean), q)
    alpha_inv = 1.0 / alpha if alpha > 0.0 else None

    print("Alpha normalization from 4D grid:")
    print("  alpha:", alpha)
    print("  1/alpha:", alpha_inv)


if __name__ == "__main__":
    run()
