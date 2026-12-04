#!/usr/bin/env python3
"""
Projection backend: six-view orthographic rendering + Pd sample manifests
========================================================================
This file is loaded dynamically by render_6v_views_merged.py via --run-dir
(the file name must be run.py). It only provides what the merged renderer needs:

    IMG_SIZE, MARGIN, VIEWS_6, view_name    frozen rendering constants and view names
    read_ply_with_color                     read PLY (mesh or point cloud) + colors
    render_view                             orthographic Z-buffer projection -> rgb/depth/id
    fill_internal_small_holes               fill only tiny rasterization holes inside the foreground
    load_sjtu, load_icip, load_wpc          Pd sample manifests (--target pd)

The 20-view icosahedron variant, BRISQUE/ILNIQE scoring, process_sample cropping
main flow, and __main__ from the original experiment run.py were removed (the
merged renderer provides its own cropping and main flow).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, label, distance_transform_edt

SCRIPT_DIR = Path(__file__).resolve().parent
# Pd manifests and point clouds live in step2/inputs_pd/ (manifests copied, clouds symlinked)
INPUTS_PD = SCRIPT_DIR.parent / "inputs_pd"

IMG_SIZE = 512
MARGIN = 0.05        # bbox margin
EPS = 1e-12

# 6 orthogonal views
VIEWS_6 = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
VIEW_NAMES_6 = ["px", "nx", "py", "ny", "pz", "nz"]


def view_name(vid, n_views):
    """Per-view column suffix: px/nx/... for 6V."""
    return VIEW_NAMES_6[vid] if n_views == 6 else f"view_{vid:02d}"


def read_ply_with_color(path):
    import open3d as o3d
    _prev = o3d.utility.get_verbosity_level()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    m = o3d.io.read_triangle_mesh(str(path))
    if m and len(m.vertices) > 0:
        pts = np.asarray(m.vertices, dtype=np.float64)
        rgb = np.clip(np.asarray(m.vertex_colors, dtype=np.float64) * 255.0, 0, 255).astype(np.uint8) if m.has_vertex_colors() else None
    else:
        pc = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pc.points, dtype=np.float64)
        rgb = np.clip(np.asarray(pc.colors, dtype=np.float64) * 255.0, 0, 255).astype(np.uint8) if pc.has_colors() else None
    o3d.utility.set_verbosity_level(_prev)
    finite = np.isfinite(pts).all(axis=1)
    return pts[finite], (rgb[finite] if rgb is not None else None)


def render_view(pts, rgb, view_dir, img_size=IMG_SIZE):
    """Orthographic render with Z-buffer. Returns rgb_img, depth_img, id_img."""
    c = pts.mean(0); s = max(np.linalg.norm(pts - c, axis=1).max(), 1e-12)
    pts_n = (pts - c) / s

    vz = np.array(view_dir, dtype=np.float64)
    vz = vz / (np.linalg.norm(vz) + EPS)
    if abs(vz[0]) < 0.9:
        vx = np.cross(vz, [1, 0, 0])
    else:
        vx = np.cross(vz, [0, 1, 0])
    vx = vx / (np.linalg.norm(vx) + EPS)
    vy = np.cross(vz, vx)

    R = np.stack([vx, vy, vz], axis=0)
    pts_cam = pts_n @ R.T

    margin = 1.2
    pts_2d = pts_cam[:, :2]
    depth = pts_cam[:, 2]

    lo, hi = -margin, margin
    u = ((pts_2d[:, 0] - lo) / (hi - lo) * img_size).astype(np.int32)
    v = ((pts_2d[:, 1] - lo) / (hi - lo) * img_size).astype(np.int32)

    valid = (u >= 0) & (u < img_size) & (v >= 0) & (v < img_size)
    u, v, depth = u[valid], v[valid], depth[valid]
    pts_idx = np.where(valid)[0].astype(np.int32)

    depth_img = np.full((img_size, img_size), -np.inf, dtype=np.float32)
    rgb_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    id_img = np.full((img_size, img_size), -1, dtype=np.int32)

    for i in range(len(u)):
        ui, vi = u[i], v[i]
        d = depth[i]
        if d > depth_img[vi, ui]:
            depth_img[vi, ui] = d
            if rgb is not None:
                rgb_img[vi, ui] = rgb[pts_idx[i]]
            id_img[vi, ui] = pts_idx[i]

    return rgb_img, depth_img, id_img


def fill_internal_small_holes(rgb, valid_mask, max_hole_ratio=5e-4,
                              max_fill_distance=2.0):
    """Fill ONLY tiny interior rasterization holes of the projected point cloud.

    External background (bbox margin, silhouette concavities open to the crop
    border) is never filled. Fixed params per E18-20V repair task:
    max_hole_ratio=5e-4, max_fill_distance=2.0 px, identical for all datasets.
    Returns: filled_rgb, fill_mask, hole_mask
    """
    rgb = np.asarray(rgb)
    valid = np.asarray(valid_mask).astype(bool)
    H, W = valid.shape

    # 1. Interior holes only: regions of background fully enclosed by
    #    foreground; anything connected to the crop border is exterior.
    silhouette_filled = binary_fill_holes(valid)
    hole_mask = silhouette_filled & (~valid)

    # 2. Connected components; keep only very small holes.
    labels, num_labels = label(hole_mask)
    max_hole_area = max(4, int(H * W * max_hole_ratio))
    small_hole_mask = np.zeros_like(valid, dtype=bool)
    for lab in range(1, num_labels + 1):
        component = (labels == lab)
        if int(component.sum()) <= max_hole_area:
            small_hole_mask |= component

    # 3. Distance to the nearest valid pixel (indices for NN fill).
    distance, indices = distance_transform_edt(~valid, return_indices=True)

    # 4. Final fill region: small interior hole AND <= max_fill_distance px.
    fill_mask = small_hole_mask & (distance <= max_fill_distance)

    # 5. Nearest-neighbor fill of fill_mask only; valid RGB is never modified.
    filled_rgb = rgb.copy()
    rows, cols = np.where(fill_mask)
    filled_rgb[rows, cols] = rgb[indices[0, rows, cols], indices[1, rows, cols]]
    return filled_rgb, fill_mask, hole_mask


# ==== Data loaders (Pd manifests; all read from step2/inputs_pd/) ====
def load_sjtu():
    e0 = pd.read_csv(INPUTS_PD / "SJTU_MOS.csv")
    e0 = e0[e0["status"] == "success"].copy()
    # pd_path in the CSV looks like "SJTU/redandblack/x.ply" (relative to the datasets parent);
    # join it with inputs_pd/ (where SJTU is a symlink to the same clouds).
    return [{"sample_id": r["sample_id"], "content": r["content"],
             "MOS": r["MOS"], "pd_path": str(INPUTS_PD / r["pd_path"])}
            for _, r in e0.iterrows()]


def load_icip():
    mos = pd.read_csv(INPUTS_PD / "AllLabsResultsSummary.csv")
    mos = mos[mos["Codec"] != "REF"]
    CM = {"OCT": "GPCC_Octree", "TRI": "GPCC_Trisoup", "AI": "VPCC"}
    SM = {"OCT": "gpccOT", "TRI": "gpccTS", "AI": "vpcc"}
    IR = INPUTS_PD / "ICIP"
    pairs = []
    for _, row in mos.iterrows():
        pc, codec, rate = row["Point_Cloud_Name"], row["Codec"], row["Rate"].upper()
        if codec not in CM: continue
        for pfx in ["longdress","loot","redandblack","soldier","ricardo","sarah"]:
            if pc.lower().startswith(pfx): content = pfx; break
        else: content = pc.split("_")[0]
        dp, sf = CM[codec], SM[codec]
        for pf in sorted((IR / f"{dp}_{content}").glob("*.ply")):
            if content.lower() in pf.stem.lower() and sf.lower() in pf.stem.lower() and rate.lower() in pf.stem.lower():
                pairs.append({"sample_id": f"{content}_{codec}_{rate}", "content": content,
                              "MOS": row["MOS"], "pd_path": str(pf)})
                break
    return pairs


def load_wpc():
    IR = INPUTS_PD / "wpc2.0"
    mos = pd.read_excel(INPUTS_PD / "WPC2.0_MOS.xlsx")
    pairs = []
    for _, row in mos.iterrows():
        content, ply_name = row["content"], str(row["ply"])
        pd_path = IR / content / content / ply_name
        if pd_path.exists():
            pairs.append({"sample_id": ply_name.replace(".ply",""), "content": content,
                          "MOS": row["MOS"], "pd_path": str(pd_path)})
    return pairs
