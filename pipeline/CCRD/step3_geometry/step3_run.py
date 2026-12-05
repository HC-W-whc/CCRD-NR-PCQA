#!/usr/bin/env python3
"""CCRD step3: Pd/Pr/Ps -> geometry score G_l on 64 anchors (single cloud).

Ported line by line from the reference implementation, preserving the numerical path:
  d_loc_per_anchor, read_ply_with_color_e18, and the single-sample main body.
run.py in this directory is copied verbatim and loaded through importlib as
"geom_branch_run"; it provides cpu_fps / read_ply / load_pmae.

Differences from the reference (wiring only, no numerical changes):
  1. no dataset traversal: the inputs are three absolute paths Pd/Pr/Ps;
  2. the output directory is given by --out-dir;
  3. AL/BE are moved to the device as required by the single-cloud path;
  4. the device is selected by the CLI instead of a hard-coded cuda;
  5. run.py sits next to this file (the reference keeps it under programs/),
     so PROJECT_DIR is reset to this directory after loading (cfgs/ckpts live here);
  6. a single-sample failure is FATAL instead of being swallowed.

The RNG consumption order is frozen (it determines bit-identical anchors):
    per cloud, rng=default_rng(1998); if len(u)>200000, truncate first with
    rng.choice; then run cpu_fps. Reversing the order changes the anchors.
    anchor_union is fixed to "pd".

Usage:
    conda activate ccrd-step23
    python step3_run.py --pd Pd.ply --pr Pr.ply --ps Ps.ply --out-dir DIR [--device cuda]
Output (DIR/):
    patch_membership.npz   {'pd_idx': int64 [64,32]}  indices into the finite-filtered Pd array
    patch_centers.npy      float32 [64,3] (anchors in normalized space)
    patch_geometry.csv     patch_id,d_pr_l,d_rs_l,G_l,geometry_version
"""
import sys
import types as _types

# ---- knn_cuda stub: must be the first block in this file --------------------
# The top-level `from knn_cuda import KNN` in models/Point_MAE.py hangs in the
# current test environment. It is only used for training-time masking/grouping
# (Group.forward), never by the frozen encoder inference path.
class _KNNStub:
    def __init__(self, k=16, transpose_mode=True):
        self.k = k
        self.transpose_mode = transpose_mode


_knn_cuda = _types.ModuleType("knn_cuda")
_knn_cuda.KNN = _KNNStub
sys.modules["knn_cuda"] = _knn_cuda
# ---------------------------------------------------------------------------

import argparse
import importlib.util
import os
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# tools/ utils/ models/ datasets/ sit next to run.py; add them before exec_module
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

# Load the geometry-branch run.py under an explicit module name (other steps also have run.py)
_geom_path = SCRIPT_DIR / "run.py"
_spec = importlib.util.spec_from_file_location("geom_branch_run", str(_geom_path))
geom_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(geom_run)

# The reference keeps run.py under programs/, so PROJECT_DIR=SCRIPT_DIR.parent
# is correct there. Here run.py sits next to this file; reset it so load_pmae
geom_run.PROJECT_DIR = SCRIPT_DIR

cpu_fps = geom_run.cpu_fps
read_ply = geom_run.read_ply
load_pmae = geom_run.load_pmae

# Frozen parameters
SEED, ANCHORS, PATCH_K, MAX_PTS = 1998, 64, 32, 200_000
LAYERS = (3, 6, 9, 12)
AL = (torch.tensor([0.5, 0.833, 1.167, 1.5]) / 4.0)
BE = (torch.tensor([1.5, 1.167, 0.833, 0.5]) / 4.0)
K_COEF = 0.25
GEO_VERSION = "G_l=-d_pr_l+0.25*d_rs_l; shared anchors/normalization; " \
              "geometric_branch/run.py K=0.25 (2026-08-16)"


def read_ply_with_color_e18(path):
    """Line-by-line copy of the reference reader (same array used for Point-ID alignment)."""
    import open3d as o3d

    _prev = o3d.utility.get_verbosity_level()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    m = o3d.io.read_triangle_mesh(str(path))
    if m and len(m.vertices) > 0:
        pts = np.asarray(m.vertices, dtype=np.float64)
        rgb = (np.clip(np.asarray(m.vertex_colors, dtype=np.float64) * 255.0,
                       0, 255).astype(np.uint8)
               if m.has_vertex_colors() else None)
    else:
        pc = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pc.points, dtype=np.float64)
        rgb = (np.clip(np.asarray(pc.colors, dtype=np.float64) * 255.0,
                       0, 255).astype(np.uint8)
               if pc.has_colors() else None)
    o3d.utility.set_verbosity_level(_prev)
    finite = np.isfinite(pts).all(axis=1)
    return pts[finite], (rgb[finite] if rgb is not None else None)


def d_loc_per_anchor(pa_pts, pb_pts, anchors, pmae, device):
    """Line-by-line port; only AL/BE are moved to the device."""
    AL_d = AL.to(device)
    BE_d = BE.to(device)
    pa = torch.from_numpy(pa_pts - anchors[:, None, :]).float().unsqueeze(0).to(device)
    pb = torch.from_numpy(pb_pts - anchors[:, None, :]).float().unsqueeze(0).to(device)
    ant = torch.from_numpy(anchors).float().unsqueeze(0).to(device)
    ta = pmae.MAE_encoder.encoder(pa)
    tb = pmae.MAE_encoder.encoder(pb)
    pos = pmae.MAE_encoder.pos_embed(ant)
    xa, xb = ta, tb
    Sl, Tl = [], []
    tok6 = None
    for li, blk in enumerate(pmae.MAE_encoder.blocks.blocks, 1):
        xa = blk(xa + pos)
        xb = blk(xb + pos)
        if li in LAYERS:
            na = pmae.MAE_encoder.norm(xa)
            nb = pmae.MAE_encoder.norm(xb)
            d2 = (na - nb).pow(2).sum(-1)
            n2a = na.pow(2).sum(-1)
            n2b = nb.pow(2).sum(-1)
            S = (1.0 - d2 / (n2a + n2b + 1e-8)).clamp(0, 1)
            Ga = F.softplus(na)
            Gb = F.softplus(nb)
            T = (1.0 - (Ga - Gb).abs()
                 / (torch.maximum(Ga.abs(), Gb.abs()) + 1e-8)).clamp(0, 1).mean(-1)
            Sl.append(S)
            Tl.append(T)
        if li == 6:
            tok6 = xa
    G = ANCHORS
    tex = tok6.var(-1) + tok6.abs().mean(-1)
    ta_ = cKDTree(anchors)
    ka = min(9, G)
    _, ni = ta_.query(anchors, k=ka)
    ni = ni[:, 1:ka]
    nbr = tok6[0, ni].mean(1)
    nbr_n = F.normalize(nbr, p=2, dim=-1)
    tn = F.normalize(tok6.squeeze(0), p=2, dim=-1)
    ss = ((tn * nbr_n).sum(-1).clamp(-1, 1) + 1) / 2
    wT = (tex / (tex + ss + 1e-8)).clamp(0.2, 0.8).squeeze(0)
    wS = 1 - wT
    Sf = sum(a * s for a, s in zip(AL_d, Sl))
    Tf = sum(b * t for b, t in zip(BE_d, Tl))
    d_loc = wS * (1 - Sf) + wT * (1 - Tf)
    return d_loc.squeeze(0).detach().cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description="CCRD step3: anchor geometry score G_l (single cloud)")
    ap.add_argument("--pd", type=Path, required=True, help="input Pd (.ply with colors)")
    ap.add_argument("--pr", type=Path, required=True, help="Pr reconstructed by step1 (.ply)")
    ap.add_argument("--ps", type=Path, required=True, help="Ps smoothed by step1 (.ply)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # load_pmae chdirs into this directory; resolve all paths first
    pd_path, pr_path, ps_path = args.pd.resolve(), args.pr.resolve(), args.ps.resolve()
    out_dir = args.out_dir.resolve()
    for tag, p in (("Pd", pd_path), ("Pr", pr_path), ("Ps", ps_path)):
        if not p.is_file():
            raise SystemExit(f"FATAL: {tag} not found: {p}")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL: cuda requested but torch.cuda.is_available() is False")
    geom_run.DEV = device          # make load_pmae use the CLI-selected device

    t0 = time.time()
    pmae = load_pmae()
    print(f"[step3] Point-MAE loaded (cwd={os.getcwd()}, device={device})", flush=True)

    pd_pts, _ = read_ply_with_color_e18(pd_path)   # Same array used for Point-ID alignment
    pr_pts = read_ply(pr_path)
    ps_pts = read_ply(ps_path)
    if not (len(pd_pts) and len(pr_pts) and len(ps_pts)):
        raise SystemExit(
            f"FATAL: empty cloud Pd={len(pd_pts)} Pr={len(pr_pts)} Ps={len(ps_pts)}")

    # --- Shared normalization: Pd centroid + Pd maximum radius ---
    c = pd_pts.mean(0)
    s = max(float(np.linalg.norm(pd_pts - c, axis=1).max()), 1e-12)
    pdn = ((pd_pts - c) / s).astype(np.float64)
    prn = ((pr_pts - c) / s).astype(np.float64)
    psn = ((ps_pts - c) / s).astype(np.float64)

    # --- Anchors: anchor_union="pd" ---
    rng = np.random.default_rng(SEED)
    u = pdn
    if len(u) > MAX_PTS:
        # Consume the RNG before cpu_fps; this order is frozen
        u = u[rng.choice(len(u), MAX_PTS, replace=False)]
    anchors = u[cpu_fps(u, ANCHORS, rng)].astype(np.float32)

    _, m_d = cKDTree(pdn).query(anchors, k=PATCH_K)
    _, m_r = cKDTree(prn).query(anchors, k=PATCH_K)
    _, m_s = cKDTree(psn).query(anchors, k=PATCH_K)

    d_pr = d_loc_per_anchor(pdn[m_d], prn[m_r], anchors, pmae, device)
    d_rs = d_loc_per_anchor(prn[m_r], psn[m_s], anchors, pmae, device)
    G_l = -d_pr + K_COEF * d_rs

    geo_version = GEO_VERSION.replace(
        "shared anchors/normalization",
        "shared anchors/normalization; anchor union pd")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "patch_membership.npz", pd_idx=m_d.astype(np.int64))
    np.save(out_dir / "patch_centers.npy", anchors)
    pd.DataFrame({"patch_id": np.arange(ANCHORS),
                  "d_pr_l": d_pr, "d_rs_l": d_rs, "G_l": G_l,
                  "geometry_version": geo_version}).to_csv(
        out_dir / "patch_geometry.csv", index=False)

    print(f"[step3] anchors={anchors.shape}  Pd={len(pd_pts):,} "
          f"Pr={len(pr_pts):,} Ps={len(ps_pts):,}", flush=True)
    print(f"[step3] d_pr  mean={d_pr.mean():.6f}  d_rs mean={d_rs.mean():.6f}  "
          f"G_l mean={G_l.mean():.6f}", flush=True)
    print(f"[step3] OK {out_dir}  elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
