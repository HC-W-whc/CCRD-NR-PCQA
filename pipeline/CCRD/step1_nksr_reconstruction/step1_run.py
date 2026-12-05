#!/usr/bin/env python3
"""CCRD step1: NKSR reconstruction Pd -> Pr and smoothing Pr -> Ps (single cloud).

Ported line by line from the reference implementation, keeping the numerical path.

Differences from the reference (wiring only):
  1. no dataset traversal (the input is one point cloud);
  2. ks.pth is loaded locally (cfg.url is injected at run time), no network access;
  3. the device is selected by the CLI instead of a hard-coded cuda:0.

Usage:
    conda activate ccrd-step1
    python step1_run.py --input Pd.ply --pr-out pr.ply --ps-out ps.ply --device cuda
"""
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = SCRIPT_DIR / "weights"
# Make `import nksr` resolve to the bundled copy (not an editable install elsewhere).
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import open3d as o3d
import torch
from pykdtree.kdtree import KDTree

import nksr

# Frozen parameters
SEED = 1998
SMOOTH_PTS = 30000      # subsample to this many points before smoothing
MAX_DEPTH_SMOOTH = 8    # strong smoothing
MAX_DEPTH_PR = 11       # standard reconstruction
KNN = 64
MISE_ITER = 2


def build_reconstructor(device: torch.device) -> "nksr.Reconstructor":
    """Build a Reconstructor using the bundled ks.pth (no network).

    Upstream NKSR load_checkpoint_from_url treats a non-http/gdrive string as
    torch.load(path)['state_dict'] (nksr/configs.py:81-93), so pointing
    hparams.url at a local file is enough; no package code changes are needed.
    """
    weight = WEIGHTS_DIR / "ks.pth"
    if not weight.is_file():
        raise SystemExit(f"FATAL: NKSR weight missing: {weight}")
    cfg = nksr.configs.get_hparams("ks")
    cfg.url = str(weight)
    print(f"[step1] nksr package : {nksr.__file__}", flush=True)
    print(f"[step1] nksr weights : {cfg.url}", flush=True)
    if str(SCRIPT_DIR) not in str(Path(nksr.__file__).resolve()):
        raise SystemExit(
            f"FATAL: `import nksr` resolved outside the package: {nksr.__file__} (expected under {SCRIPT_DIR})"
        )
    return nksr.Reconstructor(device, config=cfg)


def reconstruct_pr(reconstructor, input_path: Path, output_path: Path) -> None:
    """Pd -> Pr (standard reconstruction + vertex color transfer). Line-by-line port."""
    print(f"[step1] Pr reconstruction: {input_path}", flush=True)
    pcd = o3d.io.read_point_cloud(str(input_path))
    if pcd.is_empty():
        raise SystemExit(f"FATAL: point cloud is empty or unreadable: {input_path}")

    points_raw = np.asarray(pcd.points)
    colors_raw = np.asarray(pcd.colors) if pcd.has_colors() else None

    input_xyz = torch.from_numpy(points_raw).float().to(reconstructor.device)

    # Normalize (bbox diagonal midpoint + maximum side length)
    xyz_min, xyz_max = input_xyz.min(0)[0], input_xyz.max(0)[0]
    center = (xyz_min + xyz_max) / 2.0
    scale = (xyz_max - xyz_min).max()
    input_xyz_norm = (input_xyz - center) / scale

    field = reconstructor.reconstruct(
        input_xyz_norm,
        sensor=torch.zeros_like(input_xyz_norm),
        preprocess_fn=nksr.get_estimate_normal_preprocess_fn(knn=KNN),
    )
    mesh_result = field.extract_dual_mesh(max_depth=MAX_DEPTH_PR, mise_iter=MISE_ITER, trim=True)

    norm_verts = mesh_result.v.cpu().numpy().astype(np.float32)
    verts_real = (norm_verts * scale.cpu().numpy() + center.cpu().numpy()).astype(np.float32)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(verts_real)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh_result.f.cpu().numpy().astype(np.int32))

    if colors_raw is not None:
        kd_tree = KDTree(points_raw)
        _, indices = kd_tree.query(verts_real, k=1)
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors_raw[indices])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(output_path), o3d_mesh)
    print(f"[step1] ✅ Pr: {output_path}  ({len(verts_real):,}v {len(o3d_mesh.triangles):,}f)", flush=True)

    del field, mesh_result, input_xyz, input_xyz_norm
    torch.cuda.empty_cache()
    gc.collect()


def nksr_reconstruct(points: np.ndarray, max_depth: int, device: torch.device):
    """Line-by-line port of the reference smoothing routine (device passed as an argument)."""
    xyz = torch.from_numpy(points).float().to(device)
    mi, ma = xyz.min(0)[0], xyz.max(0)[0]
    center = (mi + ma) / 2
    scale = (ma - mi).max()
    xyz_n = (xyz - center) / scale
    rec = build_reconstructor(device)
    field = rec.reconstruct(xyz_n, sensor=torch.zeros_like(xyz_n),
                            detail_level=0.0,
                            preprocess_fn=nksr.get_estimate_normal_preprocess_fn(knn=KNN))
    mesh = field.extract_dual_mesh(max_depth=max_depth, mise_iter=MISE_ITER, trim=True)
    verts = (mesh.v.cpu().numpy().astype(np.float32) * scale.cpu().numpy()
             + center.cpu().numpy()).astype(np.float32)
    faces = mesh.f.cpu().numpy().astype(np.int32)
    del rec, field, mesh, xyz, xyz_n
    torch.cuda.empty_cache()
    gc.collect()
    return verts, faces


def save_mesh(verts: np.ndarray, faces: np.ndarray, path: Path) -> None:
    om = o3d.geometry.TriangleMesh()
    om.vertices = o3d.utility.Vector3dVector(verts)
    om.triangles = o3d.utility.Vector3iVector(faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), om)


def reconstruct_ps(pr_path: Path, ps_path: Path, device: torch.device) -> None:
    """Pr -> Ps (30k subsample + depth-8 strong smoothing)."""
    print(f"[step1] Ps smoothing: {pr_path}", flush=True)
    pcd = o3d.io.read_point_cloud(str(pr_path))
    pts = np.asarray(pcd.points, dtype=np.float32)
    if len(pts) == 0:
        raise SystemExit(f"FATAL: Pr has no vertices: {pr_path}")
    # Fresh RNG per cloud (matches the reference behavior)
    rng = np.random.default_rng(SEED)
    if len(pts) > SMOOTH_PTS:
        pts = pts[rng.choice(len(pts), min(SMOOTH_PTS, len(pts)), replace=False)]
    verts, faces = nksr_reconstruct(pts, MAX_DEPTH_SMOOTH, device)
    save_mesh(verts, faces, ps_path)
    print(f"[step1] ✅ Ps: {ps_path}  ({len(verts):,}v {len(faces):,}f)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CCRD step1: NKSR Pr/Ps reconstruction (single cloud)")
    parser.add_argument("--input", type=Path, required=True, help="input Pd (.ply with colors)")
    parser.add_argument("--pr-out", type=Path, required=True, help="output Pr (.ply)")
    parser.add_argument("--ps-out", type=Path, required=True, help="output Ps (.ply)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-pr", action="store_true", help="skip Pr reconstruction if it already exists")
    parser.add_argument("--skip-ps", action="store_true", help="skip Ps smoothing if it already exists")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("FATAL: cuda requested but torch.cuda.is_available() is False")
    if not args.input.is_file():
        raise SystemExit(f"FATAL: input not found: {args.input}")

    t0 = time.time()
    if args.skip_pr and args.pr_out.is_file() and args.pr_out.stat().st_size > 0:
        print(f"[step1] skip Pr (exists): {args.pr_out}", flush=True)
    else:
        recon = build_reconstructor(device)
        reconstruct_pr(recon, args.input.resolve(), args.pr_out.resolve())
        del recon
        torch.cuda.empty_cache()
        gc.collect()

    if args.skip_ps and args.ps_out.is_file() and args.ps_out.stat().st_size > 0:
        print(f"[step1] skip Ps (exists): {args.ps_out}", flush=True)
    else:
        reconstruct_ps(args.pr_out.resolve(), args.ps_out.resolve(), device)

    print(f"[step1] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
