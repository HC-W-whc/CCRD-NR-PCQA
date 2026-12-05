#!/usr/bin/env python3
"""CCRD step2: one point cloud -> six orthographic view PNGs + id_maps.

This file only does wiring; no rendering logic is rewritten. The rendering chain
is copied verbatim from the same directory:
  run.py (projection backend: read_ply_with_color / render_view / fill_internal_small_holes)
  render_6v_views_merged.py (crop / hole-fill policy / id_map output: process_one)

Difference from the reference: no dataset enumeration (no MOS CSV); the input is
one absolute Pd path. All other parameters match the reference (512x512, camera
plane +-1.2, holes <=5e-4*H*W and <=2px, foreground bbox crop margin=0.05,
id_maps not hole-filled).

Usage:
    conda activate ccrd-step23
    python step2_run.py --input Pd.ply --output-root DIR --dataset NAME --sample-id NAME
Output:
    DIR/<dataset>_6v_views/<sample_id>/{px,nx,py,ny,pz,nz}.png
    DIR/<dataset>_6v_views/<sample_id>/id_maps/{...}.npz
"""
import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import render_6v_views_merged as merged


def precheck_input(pd_path: Path) -> None:
    """Pre-render input check (id_map/anchors index arrays after non-finite points are filtered)."""
    pts, rgb = merged.read_ply_with_color(str(pd_path))
    if rgb is None:
        raise SystemExit(
            f"FATAL: input cloud has no color attribute (step4 needs red/green/blue): {pd_path}"
        )
    if len(pts) == 0:
        raise SystemExit(f"FATAL: point cloud is empty: {pd_path}")
    # read_ply_with_color drops non-finite points; that would shift id_map
    # indices against the original point order read by plyfile in step4, so reject it.
    import open3d as o3d

    raw = o3d.io.read_point_cloud(str(pd_path))
    n_raw = len(np.asarray(raw.points))
    if n_raw != len(pts):
        raise SystemExit(
            f"FATAL: point cloud contains {n_raw - len(pts)} non-finite points ({n_raw} -> {len(pts)}),"
            f"filtered indices would be misaligned with step4. Clean the input cloud first."
        )
    print(f"[step2] input check passed: {len(pts):,} points, with colors", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CCRD step2: six views + id_maps (single cloud)")
    parser.add_argument("--input", type=Path, required=True, help="input Pd (.ply with colors)")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", default="ccrd", help="used only for output directory naming; default ccrd")
    parser.add_argument("--sample-id", default=None, help="defaults to the input file name without extension")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    pd_path = args.input.resolve()
    if not pd_path.is_file():
        raise SystemExit(f"FATAL: input not found: {pd_path}")
    sample_id = args.sample_id or pd_path.stem
    output_root = args.output_root.resolve()

    # Same backend wiring as the reference main() (including the stub when piq is absent)
    merged.load_projection_backend(SCRIPT_DIR)

    merged._CFG = {
        "dataset": args.dataset,
        "target": "pd",
        "output_root": str(output_root),
        "fg_threshold": 0.001,
        "overwrite_png": bool(args.overwrite),
        "overwrite_idmaps": bool(args.overwrite),
        "data_roots": [],
    }

    precheck_input(pd_path)

    result = merged.process_one({"sample_id": sample_id, "pd_path": str(pd_path)})
    status = result[0]
    if status not in ("ok", "skip"):
        raise SystemExit(f"FATAL: rendering failed ({status}): {result}")

    sample_dir = output_root / f"{args.dataset}_6v_views" / sample_id
    missing = [
        str(p)
        for name in ("px", "nx", "py", "ny", "pz", "nz")
        for p in (sample_dir / f"{name}.png", sample_dir / "id_maps" / f"{name}.npz")
        if not p.is_file()
    ]
    if missing:
        raise SystemExit("FATAL: missing outputs:\n" + "\n".join(missing))

    print(f"[step2] OK {status}: {sample_dir}  ({len(list(sample_dir.glob('*.png')))} views)", flush=True)


if __name__ == "__main__":
    main()
