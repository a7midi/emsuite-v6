from __future__ import annotations

"""
Plot a histogram of dimension estimates read from per_macro_sample.jsonl.

By default this looks for a field named 'observer_D_mean' and filters by a
specific macro size N (e.g. N=800).

Example (Windows):

    python -m emsuite.scripts.plot_pocket_dimension_hist ^
      --file results\\reproduction_pipeline\\run_20251207_120518\\per_macro_sample.jsonl ^
      --N 800 ^
      --field observer_D_mean

Linux/macOS:

    python -m emsuite.scripts.plot_pocket_dimension_hist \
      --file results/reproduction_pipeline/run_20251207_120518/per_macro_sample.jsonl \
      --N 800 \
      --field observer_D_mean

NOTE: With the current pipeline, 'observer_D_mean' is a per-macro-graph
average over pockets, not a per-pocket value. If you later log per-pocket
D values (e.g. 'D_pocket'), you can reuse this script by pointing --field
to that key.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def _stable_key(x: Any) -> str:
    return str(x)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _extract_field(
    rows: List[Dict[str, Any]],
    N_filter: int | None,
    field: str,
) -> List[float]:
    vals: List[float] = []
    for rec in rows:
        N_val = rec.get("N", None)
        if N_filter is not None:
            try:
                if int(N_val) != int(N_filter):
                    continue
            except Exception:
                continue

        if field not in rec:
            # Some pipeline versions wrap metrics under 'per_N' or 'per_N':{'global':...}.
            # Try a few common nesting patterns if top-level is missing.
            cand = None
            # 1) rec['per_N'][str(N)]['observer_D_mean']
            try:
                perN = rec.get("per_N", {})
                sub = perN.get(str(N_val), {})
                cand = sub.get(field, None)
            except Exception:
                pass
            if cand is None:
                continue
            val = cand
        else:
            val = rec[field]

        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        vals.append(v)

    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to per_macro_sample.jsonl",
    )
    ap.add_argument(
        "--N",
        type=int,
        default=None,
        help="Filter by macro size N (e.g. 800). If omitted, uses all Ns.",
    )
    ap.add_argument(
        "--field",
        type=str,
        default="observer_D_mean",
        help="Field name in each JSON row to use as the dimension value.",
    )
    ap.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Number of histogram bins.",
    )
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    rows = _read_jsonl(path)
    vals = _extract_field(rows, args.N, args.field)

    if not vals:
        print(f"No usable values found for field='{args.field}' with N={args.N}")
        return

    vals_sorted = sorted(vals)
    n = len(vals_sorted)
    mean = sum(vals_sorted) / n
    var = sum((x - mean) ** 2 for x in vals_sorted) / (n - 1) if n > 1 else 0.0
    stdev = math.sqrt(var)
    vmin = vals_sorted[0]
    vmax = vals_sorted[-1]

    print(f"Loaded {n} values for field='{args.field}' with N={args.N}")
    print(f"  min   = {vmin}")
    print(f"  max   = {vmax}")
    print(f"  mean  = {mean}")
    print(f"  stdev = {stdev}")

    title_N = f"N={args.N}" if args.N is not None else "all N"
    plt.figure()
    plt.hist(vals_sorted, bins=int(args.bins))
    plt.title(f"Histogram of {args.field} ({title_N})")
    plt.xlabel(args.field)
    plt.ylabel("count")
    plt.tight_layout()
    out_png = path.with_suffix(f".{args.field}_N{args.N or 'all'}.png")
    plt.savefig(out_png, dpi=160)
    print(f"Saved histogram to: {out_png}")


if __name__ == "__main__":
    main()
