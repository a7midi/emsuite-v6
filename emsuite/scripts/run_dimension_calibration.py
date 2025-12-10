# emsuite/scripts/run_dimension_calibration.py

from emsuite.core.graph import DiGraph
from emsuite.analysis.cones import estimate_cone_dimension_paths  # your working import


def make_grid_2d(L: int) -> DiGraph:
    g = DiGraph()
    for i in range(L):
        for j in range(L):
            v = (i, j)
            g.add_vertex(v)
    for i in range(L):
        for j in range(L):
            v = (i, j)
            if i + 1 < L:
                g.add_edge((i, j), (i + 1, j))
            if j + 1 < L:
                g.add_edge((i, j), (i, j + 1))
    return g


def make_grid_3d(L: int) -> DiGraph:
    g = DiGraph()
    for i in range(L):
        for j in range(L):
            for k in range(L):
                v = (i, j, k)
                g.add_vertex(v)
    for i in range(L):
        for j in range(L):
            for k in range(L):
                v = (i, j, k)
                if i + 1 < L:
                    g.add_edge(v, (i + 1, j, k))
                if j + 1 < L:
                    g.add_edge(v, (i, j + 1, k))
                if k + 1 < L:
                    g.add_edge(v, (i, j, k + 1))
    return g


def make_grid_4d(L: int) -> DiGraph:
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
    for kind, maker in [("2d", make_grid_2d),
                        ("3d", make_grid_3d),
                        ("4d", make_grid_4d)]:
        print(f"=== {kind} grid ===")
        g = maker(L=8)
        dag, _ = g.condensation()
        D_mean, D_std, slopes = estimate_cone_dimension_paths(
            dag,
            r_values=[1, 2, 3, 4, 5, 6],
            n_targets=32,
            seed=0,
        )
        print("D_mean:", D_mean, "std:", D_std, "n_slopes:", len(slopes))


if __name__ == "__main__":
    run()
