#!/usr/bin/env python3
"""CCRD step5: geometry score + color score -> final predicted score Q (single cloud).

No numerical rewriting: fuse.py in this directory is copied verbatim; this file
only renames the step3/step4 outputs to the columns expected by fuse and calls
fuse.run(). Frozen formulas (executed inside fuse.py, unchanged):
    G_l = -d_pr_l + 0.25 * d_prps_l        (geometry response, computed in step3)
    R_l = min(valid_views_l / 2, 1)        (color reliability)
    F_l = 0.6 * G_l + 0.4 * R_l * C_l      (fall back to F_l = G_l if color is missing/invalid)
    Q   = mean(F_1 .. F_64)

Column mapping (step3 patch_geometry.csv -> fuse geometry table):
    patch_id -> anchor_id, d_rs_l -> d_prps_l, G_l -> Q_l;
    also fill sample_id=content=<sample-id>, MOS=0.0.
fuse validates Q_l == -d_pr_l + 0.25*d_prps_l (tolerance 2e-8); same source and
precision, so it always passes. MOS is only copied through by fuse into the
output CSV; it enters no formula.

Usage:
    conda activate ccrd-step5
    python step5_run.py --geometry step3/patch_geometry.csv \
        --colour step4/e38_patch_scores.csv --out-dir OUT \
        [--dataset ccrd] [--sample-id NAME]
Output (OUT/):
    our_method_patch_scores.csv    64 rows (per-anchor F_l)
    our_method_sample_scores.csv    1 row (Q_our_method = Q)
    our_method_*.csv / our_method_config.json (other fuse outputs)
    result.json                    {"Q": ..., "sample_id": ...}
The last stdout line is always "Q=<value>" for predict.py to parse.
"""
import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

META_KEYS = ("dataset", "sample_id", "content", "MOS")


def main() -> None:
    ap = argparse.ArgumentParser(description="CCRD step5: fuse into Q (single cloud)")
    ap.add_argument("--geometry", type=Path, required=True,
                    help="step3 patch_geometry.csv")
    ap.add_argument("--colour", type=Path, required=True,
                    help="step4 e38_patch_scores.csv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="ccrd")
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--geometry-weight", type=float, default=0.6)
    ap.add_argument("--colour-weight", type=float, default=0.4)
    ap.add_argument("--reliability-views", type=float, default=2.0)
    args = ap.parse_args()

    geometry = args.geometry.resolve()
    colour = args.colour.resolve()
    out_dir = args.out_dir.resolve()
    sample_id = args.sample_id or geometry.parent.name
    dataset = args.dataset
    for tag, p in (("patch_geometry.csv", geometry), ("e38_patch_scores.csv", colour)):
        if not p.is_file():
            raise SystemExit(f"FATAL: {tag} not found: {p}")

    import numpy as np
    import pandas as pd

    frame = pd.read_csv(geometry)
    need = {"patch_id", "d_pr_l", "d_rs_l", "G_l"}
    if not need.issubset(frame.columns):
        raise SystemExit(
            f"FATAL: {geometry} is missing columns {sorted(need - set(frame.columns))};"
            f" actual columns {list(frame.columns)}"
        )
    frame = frame.rename(columns={"patch_id": "anchor_id",
                                 "d_rs_l": "d_prps_l",
                                 "G_l": "Q_l"})
    frame["sample_id"] = sample_id
    frame["content"] = sample_id
    frame["MOS"] = 0.0          # not used in the formula; only satisfies fuse table consistency checks
    frame["dataset"] = dataset
    frame = frame[["dataset", "sample_id", "content", "MOS",
                   "anchor_id", "d_pr_l", "d_prps_l", "Q_l"]]

    geo_dir = out_dir / "geometry"
    geo_dir.mkdir(parents=True, exist_ok=True)
    geo_csv = geo_dir / f"{dataset}_{sample_id}.csv"
    frame.to_csv(geo_csv, index=False)
    print(f"[step5] geometry table: {geo_csv}  ({len(frame)} anchors)", flush=True)

    import fuse

    argv = [
        "run",
        "--geometry-patch", f"{dataset}={geo_csv}",
        "--datasets", dataset,
        "--colour-patch-csv", str(colour),
        "--colour-score-col", "C_local_quality",
        "--output-dir", str(out_dir),
        "--geometry-weight", str(args.geometry_weight),
        "--colour-weight", str(args.colour_weight),
        "--reliability-views", str(args.reliability_views),
    ]
    fuse.run(fuse.build_parser().parse_args(argv))

    sample_csv = out_dir / "our_method_sample_scores.csv"
    scores = pd.read_csv(sample_csv)
    if len(scores) != 1:
        raise SystemExit(f"FATAL: {sample_csv} expected 1 row, got {len(scores)}")
    row = scores.iloc[0]
    Q = float(row["Q_our_method"])
    if not np.isfinite(Q):
        raise SystemExit(f"FATAL: Q is not finite: {Q}")

    result = {
        "dataset": dataset,
        "sample_id": sample_id,
        "Q": Q,
        "Q_geometry": float(row["Q_geometry"]),
        "Q_colour_reliable": float(row["Q_colour_reliable"]),
        "valid_colour_patches": int(row["valid_colour_patches"]),
        "mean_R_l": float(row["mean_R_l"]),
        "anchors": int(row["anchors"]),
        "equations": {
            "geometry": "G_l = -d_pr_l + 0.25 * d_prps_l",
            "reliability": f"R_l = min(valid_views_l / {args.reliability_views}, 1)",
            "fusion": f"F_l = {args.geometry_weight}*G_l + "
                      f"{args.colour_weight}*R_l*C_l   (fall back to F_l = G_l if color is missing)",
            "sample": "Q = mean(F_1 .. F_64)",
        },
        "outputs": {
            "patch_scores": str(out_dir / "our_method_patch_scores.csv"),
            "sample_scores": str(sample_csv),
            "e38_patch_scores": str(colour),
            "patch_geometry": str(geometry),
        },
    }
    result_json = out_dir / "result.json"
    result_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    print(f"[step5] OK {result_json}", flush=True)
    print(f"Q={Q!r}")


if __name__ == "__main__":
    main()
