#!/usr/bin/env python3
"""
Geometric Branch (default): Q_mix = -D_real + 0.25 * D_PrPs
=============================================================
D_real  = D_loc(P_d, P_r)   distorted vs NKSR reconstruction
D_PrPs  = D_loc(P_r, P_s)   reconstruction vs its smoothed version
K = 0.25 fixed (E18-A doc formula: G = -d_pr + 0.25 * d_rs).
Two NKSR reconstructions per sample (Pr + Ps), no coefficient tuning.

Datasets: SJTU (378), ICIP (90), WPC (400)
Usage:
    conda activate ccrd-step23
    python geometric_branch/run.py --dataset sjtu
    python geometric_branch/run.py --dataset icip
    python geometric_branch/run.py --dataset wpc
"""

import sys, os, argparse, time; from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.spatial import cKDTree; from scipy.stats import spearmanr
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent  # step3 directory (contains tools/utils/cfgs/ckpts)
sys.path.insert(0, str(PROJECT_DIR))

from tools import builder; from utils.config import cfg_from_yaml_file

SEED, DEV = 1998, "cuda"
ANCHORS, PATCH_K, MAX_PTS = 64, 32, 200_000
LAYERS = (3, 6, 9, 12)
AL = (torch.tensor([0.5, 0.833, 1.167, 1.5]) / 4.0).to(DEV)
BE = (torch.tensor([1.5, 1.167, 0.833, 0.5]) / 4.0).to(DEV)
K = 0.25  # fixed coefficient (E18-A doc: G = -d_pr + 0.25 * d_rs)

# ==== I/O ====
def read_ply(path):
    import open3d as o3d
    _prev = o3d.utility.get_verbosity_level()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    m = o3d.io.read_triangle_mesh(str(path))
    pts = np.asarray(m.vertices if m and len(m.vertices) > 0
                     else o3d.io.read_point_cloud(str(path)).points, dtype=np.float64)
    o3d.utility.set_verbosity_level(_prev)
    return pts[np.isfinite(pts).all(axis=1)]

def cpu_fps(pts, n, rng):
    N = len(pts); n = min(max(n, 1), N)
    sel = np.empty(n, dtype=np.int64); sel[0] = int(rng.integers(0, N))
    d2 = ((pts - pts[sel[0]]) ** 2).sum(1)
    for i in range(1, n):
        idx = int(np.argmax(d2)); sel[i] = idx
        d2 = np.minimum(d2, ((pts - pts[idx]) ** 2).sum(1))
    return sel

# ==== Point-MAE E0 distance ====
@torch.no_grad()
def e0_dist(a_pts, b_pts, pmae):
    rng = np.random.default_rng(SEED)
    c = a_pts.mean(0); ac = a_pts - c; bc = b_pts - c
    s = max(float(np.linalg.norm(ac, axis=1).max()), 1e-12)
    an = (ac / s).astype(np.float32); bn = (bc / s).astype(np.float32)
    u = np.vstack([an, bn])
    if len(u) > MAX_PTS: u = u[rng.choice(len(u), MAX_PTS, replace=False)]
    anchors = u[cpu_fps(u, ANCHORS, rng)].astype(np.float32)
    ta, tb = cKDTree(an), cKDTree(bn)
    _, ai = ta.query(anchors, k=PATCH_K); _, bi = tb.query(anchors, k=PATCH_K)
    at = torch.from_numpy(an[ai] - anchors[:, None, :]).float().unsqueeze(0).to(DEV)
    bt = torch.from_numpy(bn[bi] - anchors[:, None, :]).float().unsqueeze(0).to(DEV)
    ant = torch.from_numpy(anchors).float().unsqueeze(0).to(DEV)
    td = pmae.MAE_encoder.encoder(at); tr = pmae.MAE_encoder.encoder(bt)
    pos = pmae.MAE_encoder.pos_embed(ant)
    xd, xr = td, tr; Sl, Tl = [], []; tok6 = None
    for li, blk in enumerate(pmae.MAE_encoder.blocks.blocks, 1):
        xd = blk(xd + pos); xr = blk(xr + pos)
        if li in LAYERS:
            nr = pmae.MAE_encoder.norm(xr); nd = pmae.MAE_encoder.norm(xd)
            d2 = (nr - nd).pow(2).sum(-1)
            n2r = nr.pow(2).sum(-1); n2d = nd.pow(2).sum(-1)
            S = (1.0 - d2 / (n2r + n2d + 1e-8)).clamp(0, 1)
            Gr = F.softplus(nr); Gd = F.softplus(nd)
            T = (1.0 - (Gr - Gd).abs() / (torch.maximum(Gr.abs(), Gd.abs()) + 1e-8)).clamp(0, 1).mean(-1)
            Sl.append(S); Tl.append(T)
        if li == 6: tok6 = xd
    G = ANCHORS; tex = tok6.var(-1) + tok6.abs().mean(-1)
    ta_ = cKDTree(anchors); ka = min(9, G); _, ni = ta_.query(anchors, k=ka); ni = ni[:, 1:ka]
    nbr = tok6[0, ni].mean(1); nbr_n = F.normalize(nbr, p=2, dim=-1)
    tn = F.normalize(tok6.squeeze(0), p=2, dim=-1)
    ss = ((tn * nbr_n).sum(-1).clamp(-1, 1) + 1) / 2
    wT = (tex / (tex + ss + 1e-8)).clamp(.2, .8).squeeze(0); wS = 1 - wT
    Sf = sum(a * s for a, s in zip(AL, Sl)); Tf = sum(b * t for b, t in zip(BE, Tl))
    d_loc = wS * (1 - Sf) + wT * (1 - Tf)
    return float(d_loc.mean())

# ==== Model ====
def load_pmae():
    os.chdir(PROJECT_DIR)
    cfg = cfg_from_yaml_file("cfgs/pretrain.yaml")
    m = builder.model_builder(cfg.model); m.eval()
    sd = torch.load("ckpts/pretrain.pth", map_location="cpu")
    if "base_model" in sd: sd = sd["base_model"]
    elif "model_state_dict" in sd: sd = sd["model_state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    for p in m.parameters(): p.requires_grad = False
    return m.to(DEV)
