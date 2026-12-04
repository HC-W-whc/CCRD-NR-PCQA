#!/usr/bin/env python3
"""CCRD step4: Pd + six views/id_maps + patch_membership -> per-anchor color score (single cloud).

This file is the single-program form of step4: the thin driver and six modules
(e38/e24/e25/e27/e28/e30) are merged here, keeping only the code used at run time.

Usage (same as before the merge):
    conda activate qualiclip
    python step4_run.py --pd Pd.ply --membership step3/patch_membership.npz \
        --views-dir step2/ccrd_6v_views/<sid> --out-dir OUT \
        [--dataset ccrd] [--sample-id NAME] [--device cuda] [--batch-size 64] [--force]

Output (OUT/):
    e38_view_patch_scores.csv  384 rows (64 anchors x 6 views)
    e38_patch_scores.csv        64 rows (C_local_quality / valid_views / valid)
    e38_sample_scores.csv        1 row (metric columns are NaN in single-cloud mode)
    e38_diagnostics.csv / e38_config.json / ... (other e38 artifacts)

MOS is always the finite value 0.0: load_manifests cross-checks MOS between the
two manifests with np.allclose(..., equal_nan=False), so NaN would FATAL. MOS
enters no scoring formula and appears only in the optional evaluate_srcc.py.

Frozen parameters use defaults and are not exposed in argv: k=32/128, sigma space/
color/normal 0.55/12.0/0.20 (standard) and 0.85/40.0/0.50 (strong), crop 96/2.0/224,
preserve-foreground-lab-mean=True, membership_key=pd_idx, idmap_key=point_index.

Merge provenance (banner comments mark each segment; live function bodies unchanged):
  driver        precheck_pd / write_manifests / main
  shared utils  fail / require_columns / atomic_csv / atomic_json
  e24           manifests, id_map, color fields (GPU path), rendering
  e25           anchor projection support + context crop
  e28           crop mask + foreground Lab mean alignment
  e30           SRCC report
  e38           scoring core (LIQE-mix dual scope)

Only dead functions/subcommands were removed; live function bodies are preserved
byte-for-byte, including rarely used branches. Removed entirely: e38 probe/fuse
subcommands and fuse()/probe()/main()/normalize_dataset(); e24 QualiCLIP scoring
chain and validate_inputs/run/fuse/evaluate/parser/main; the run/fuse/parser/main
of e25/e28/e30; the whole e27 module (TOPIQ, unused).

Numerical contract: field_cache_key / sample_cache_key / METHOD_VERSION are
unchanged, so this merged version hits the same color-field and score caches.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, NoReturn, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# ---- Constants ----
ROOT = Path(__file__).resolve().parent
METHOD_VERSION = "E38-single-LIQE-dual-scope-v1"
VIEWS = ("px", "nx", "py", "ny", "pz", "nz")
META_KEYS = ("dataset", "sample_id", "content", "MOS")
SAMPLE_KEYS = ("dataset", "sample_id")
VIEW_PATCH_KEYS = ("dataset", "sample_id", "view", "anchor_id")
KNOWN_COUNTS = {"sjtu": 378, "icip": 90, "wpc2": 400}
LIQE_QUALITIES = ("bad", "poor", "fair", "good", "perfect")
LIQE_SCENES = (
    "animal",
    "cityscape",
    "human",
    "indoor",
    "landscape",
    "night",
    "plant",
    "still_life",
    "others",
)
LIQE_DISTORTIONS = (
    "jpeg2000 compression",
    "jpeg compression",
    "noise",
    "blur",
    "color",
    "contrast",
    "overexposure",
    "underexposure",
    "spatial",
    "quantization",
    "other",
)
DEFAULT_ARTIFACT_CLASSES = (
    "jpeg2000 compression",
    "jpeg compression",
    "noise",
    "blur",
    "color",
    "spatial",
    "quantization",
)
VIEW_SCORE_COLUMNS = (
    "C_global_quality",
    "C_local_quality",
    "C_local_artifact",
    "C_LIQE_dual",
    "C_LIQE_quality_multiscope",
    "C_LIQE_artifact_gated_quality",
)
SAMPLE_SCORE_NAMES = {
    "C_global_quality": "Q_C_global_quality",
    "C_local_quality": "Q_C_local_quality",
    "C_local_artifact": "Q_C_local_artifact",
    "C_LIQE_dual": "Q_C_LIQE_dual",
    "C_LIQE_quality_multiscope": "Q_C_LIQE_quality_multiscope",
    "C_LIQE_artifact_gated_quality": "Q_C_LIQE_artifact_gated_quality",
}


# ---- Driver: input checks ----
def precheck_pd(pd_path: Path) -> None:
    """e24 reads Pd with plyfile (no finite-point filtering), while id_map / pd_idx
    index arrays after o3d filtering; the two agree only when no point is filtered."""
    try:
        from plyfile import PlyData
    except ImportError:
        raise SystemExit("FATAL: plyfile required (conda activate qualiclip)")
    vertex = PlyData.read(str(pd_path))["vertex"].data
    names = set(vertex.dtype.names or ())
    required = {"x", "y", "z", "red", "green", "blue"}
    if not required.issubset(names):
        raise SystemExit(
            f"FATAL: {pd_path} PLY vertex properties require {sorted(required)},"
            f"actual properties {sorted(names)}"
        )
    import numpy as np

    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    n_bad = int((~np.isfinite(xyz).all(axis=1)).sum())
    if n_bad:
        raise SystemExit(
            f"FATAL: {pd_path} contains {n_bad} non-finite points. step2/step3 indices are built on"
            f"the finite-filtered array, while e24 reads the original order; indices would shift."
            f"Clean the input cloud first."
        )
    if len(xyz) == 0:
        raise SystemExit(f"FATAL: point cloud is empty: {pd_path}")
    print(f"[step4] input check passed: {len(xyz):,} points, with red/green/blue", flush=True)


# ---- Driver: write the two manifests expected by e38 ----
def write_manifests(samples_csv: Path, views_csv: Path, dataset: str, sample_id: str,
                    pd_path: Path, membership: Path, views_dir: Path) -> None:
    meta = {"dataset": dataset, "sample_id": sample_id, "content": sample_id,
            "MOS": "0.0"}
    samples_csv.parent.mkdir(parents=True, exist_ok=True)
    with samples_csv.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=[*META_KEYS, "patch_npz", "point_path"])
        w.writeheader()
        w.writerow({**meta, "patch_npz": str(membership), "point_path": str(pd_path)})

    missing = [
        str(views_dir / f"{v}.png") for v in VIEWS
        if not (views_dir / f"{v}.png").is_file()
    ] + [
        str(views_dir / "id_maps" / f"{v}.npz") for v in VIEWS
        if not (views_dir / "id_maps" / f"{v}.npz").is_file()
    ]
    if missing:
        raise SystemExit("FATAL: step2 outputs missing:\n" + "\n".join(missing))

    with views_csv.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=[*META_KEYS, "view", "image_path", "id_map_path"])
        w.writeheader()
        for v in VIEWS:
            w.writerow({
                **meta, "view": v,
                "image_path": str(views_dir / f"{v}.png"),
                "id_map_path": str(views_dir / "id_maps" / f"{v}.npz"),
            })


# ---- Shared utilities ----
def fail(message: str) -> NoReturn:
    raise SystemExit(f"FATAL: {message}")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        fail(f"{source} missing columns: {missing}")


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)



# ============ e24_qualiclip_pointmae_color.py ============
# Manifests / id_map / color fields (bilateral filtering) / Pd rendering / field cache.
# The QualiCLIP scoring chain was removed, so this file no longer needs torch/CLIP.

def resolve_path(value: object, base: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()

def normalize_dataset_name(value: object) -> str:
    """Normalize dataset aliases by exact value, never substring replacement."""
    name = str(value).strip().lower()
    return {"wpc": "wpc2", "wpc2.0": "wpc2"}.get(name, name)


def normalize_meta(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("dataset", "sample_id", "content"):
        out[col] = out[col].astype(str).str.strip()
    out["dataset"] = out["dataset"].map(normalize_dataset_name)
    out["MOS"] = pd.to_numeric(out["MOS"], errors="raise")
    return out

def load_manifests(
    samples_csv: Path,
    views_csv: Path,
    project_root: Path,
    xyz_key: str,
    rgb_key: str,
    membership_key: str,
    idmap_key: str,
    limit_samples: Optional[int] = None,
    datasets: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    samples_csv = samples_csv.resolve()
    views_csv = views_csv.resolve()
    if not samples_csv.is_file():
        fail(f"samples CSV not found: {samples_csv}")
    if not views_csv.is_file():
        fail(f"views CSV not found: {views_csv}")

    samples = normalize_meta(pd.read_csv(samples_csv, dtype={"sample_id": str}))
    views = normalize_meta(pd.read_csv(views_csv, dtype={"sample_id": str}))
    require_columns(samples, [*META_KEYS, "patch_npz"], str(samples_csv))
    if "point_path" not in samples.columns:
        if "point_npz" in samples.columns:
            samples["point_path"] = samples["point_npz"]
        else:
            fail(f"{samples_csv} needs point_path (or legacy point_npz)")
    require_columns(views, [*META_KEYS, "view", "image_path", "id_map_path"], str(views_csv))
    views["view"] = views["view"].astype(str).str.strip().str.lower()

    if datasets:
        keep = {normalize_dataset_name(x) for x in datasets}
        samples = samples[samples["dataset"].isin(keep)].copy()
        views = views[views["dataset"].isin(keep)].copy()
    if samples.empty:
        fail("no samples remain after dataset filtering")

    if samples.duplicated(list(SAMPLE_KEYS)).any():
        bad = samples.loc[samples.duplicated(list(SAMPLE_KEYS), keep=False), list(SAMPLE_KEYS)]
        fail("duplicate sample rows:\n" + bad.head(20).to_string(index=False))
    if views.duplicated([*SAMPLE_KEYS, "view"]).any():
        bad = views.loc[views.duplicated([*SAMPLE_KEYS, "view"], keep=False), [*SAMPLE_KEYS, "view"]]
        fail("duplicate view rows:\n" + bad.head(20).to_string(index=False))

    unknown = sorted(set(views["view"]) - set(VIEWS))
    if unknown:
        fail(f"unknown views: {unknown}")

    if limit_samples is not None:
        if limit_samples < 1:
            fail("--limit-samples must be >= 1")
        parts = []
        for _, g in samples.groupby("dataset", sort=False):
            parts.append(g.head(limit_samples))
        samples = pd.concat(parts, ignore_index=True)
        views = views.merge(samples[list(SAMPLE_KEYS)], on=list(SAMPLE_KEYS), how="inner")

    sample_keys = set(map(tuple, samples[list(SAMPLE_KEYS)].itertuples(index=False, name=None)))
    view_keys = set(map(tuple, views[list(SAMPLE_KEYS)].drop_duplicates().itertuples(index=False, name=None)))
    if sample_keys != view_keys:
        missing_views = sorted(sample_keys - view_keys)[:10]
        missing_samples = sorted(view_keys - sample_keys)[:10]
        fail(f"sample/view key mismatch; without views={missing_views}, without sample rows={missing_samples}")

    expected_views = tuple(sorted(VIEWS))
    got_views = views.groupby(list(SAMPLE_KEYS))["view"].agg(lambda x: tuple(sorted(x)))
    bad_views = got_views[got_views != expected_views]
    if not bad_views.empty:
        fail("samples without exactly six views:\n" + bad_views.head(20).to_string())

    meta = views.groupby(list(SAMPLE_KEYS)).agg(content_n=("content", "nunique"), mos_n=("MOS", "nunique"))
    if (meta != 1).any(axis=None):
        fail("content/MOS differs among views of a sample")
    merged_meta = samples.merge(
        views[list(META_KEYS)].drop_duplicates(list(SAMPLE_KEYS)),
        on=list(SAMPLE_KEYS), suffixes=("_sample", "_view"), how="left",
    )
    if not (merged_meta["content_sample"] == merged_meta["content_view"]).all():
        fail("content differs between samples.csv and views.csv")
    if not np.allclose(merged_meta["MOS_sample"], merged_meta["MOS_view"], equal_nan=False):
        fail("MOS differs between samples.csv and views.csv")

    project_root = project_root.expanduser()
    if not project_root.is_absolute():
        project_root = (ROOT / project_root).resolve()
    for col in ("point_path", "patch_npz"):
        samples[col] = samples[col].map(lambda x: str(resolve_path(x, project_root)))
    for col in ("image_path", "id_map_path"):
        views[col] = views[col].map(lambda x: str(resolve_path(x, project_root)))

    missing = []
    for col, df in (("point_path", samples), ("patch_npz", samples), ("image_path", views), ("id_map_path", views)):
        for p in df[col]:
            if not Path(p).is_file():
                missing.append((col, p))
    if missing:
        body = "\n".join(f"  {col}: {p}" for col, p in missing[:20])
        fail(f"{len(missing)} input files do not exist:\n{body}")

    # Fast structural inspection of every NPZ/map.  Full value validation is
    # performed sample-wise so it does not retain giant arrays.
    for row in samples.itertuples(index=False):
        point_path = Path(row.point_path)
        if point_path.suffix.lower() == ".npz":
            with np.load(point_path, mmap_mode="r", allow_pickle=False) as pz:
                for key in (xyz_key, rgb_key):
                    if key not in pz:
                        fail(f"{point_path} missing array '{key}'")
        elif point_path.suffix.lower() != ".ply":
            fail(f"point_path must be .npz or .ply: {point_path}")
        with np.load(row.patch_npz, mmap_mode="r", allow_pickle=False) as az:
            if membership_key not in az:
                fail(f"{row.patch_npz} missing array '{membership_key}'")
    for row in views.itertuples(index=False):
        _ = load_id_map(Path(row.id_map_path), idmap_key, mmap=True)

    return samples.reset_index(drop=True), views.reset_index(drop=True)

def load_id_map(path: Path, key: str, mmap: bool = False) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False) as z:
            if key in z:
                arr = z[key]
            elif len(z.files) == 1:
                arr = z[z.files[0]]
            else:
                fail(f"{path} has arrays {z.files}; specify --idmap-key")
            arr = np.asarray(arr)
    else:
        fail(f"id map must be .npy or .npz: {path}")
    if arr.ndim != 2 or arr.dtype.kind not in "iu":
        fail(f"id map must be HxW integer: {path}, got shape={arr.shape}, dtype={arr.dtype}")
    if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(np.int64).max:
        fail(f"unsigned id map cannot represent background=-1: {path}")
    return np.asarray(arr, dtype=np.int64)

def load_sample_arrays(
    row: object,
    xyz_key: str,
    rgb_key: str,
    normals_key: str,
    membership_key: str,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    point_path = Path(row.point_path)
    if point_path.suffix.lower() == ".npz":
        with np.load(point_path, allow_pickle=False) as z:
            xyz = np.asarray(z[xyz_key], dtype=np.float32)
            rgb = np.asarray(z[rgb_key])
            normals = np.asarray(z[normals_key], dtype=np.float32) if normals_key in z else None
    elif point_path.suffix.lower() == ".ply":
        try:
            from plyfile import PlyData
        except ImportError:
            fail("PLY input requires: pip install plyfile")
        vertex = PlyData.read(str(point_path))["vertex"].data
        names = set(vertex.dtype.names or ())
        required = {"x", "y", "z", "red", "green", "blue"}
        if not required.issubset(names):
            fail(f"{point_path}: PLY vertex properties need {sorted(required)}, got {sorted(names)}")
        xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)
        rgb = np.column_stack([vertex["red"], vertex["green"], vertex["blue"]])
        if {"nx", "ny", "nz"}.issubset(names):
            normals = np.column_stack([vertex["nx"], vertex["ny"], vertex["nz"]]).astype(np.float32)
        else:
            normals = None
    else:
        fail(f"point_path must be .npz or .ply: {point_path}")
    with np.load(row.patch_npz, allow_pickle=False) as z:
        membership = np.asarray(z[membership_key])

    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        fail(f"{row.point_path}: xyz must be nonempty [N,3], got {xyz.shape}")
    if rgb.shape != xyz.shape:
        fail(f"{row.point_path}: rgb shape {rgb.shape} != xyz shape {xyz.shape}")
    if not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        fail(f"{row.point_path}: xyz/rgb contains NaN or Inf")
    rgb = rgb.astype(np.float32)
    if float(rgb.max()) > 1.5:
        rgb /= 255.0
    if float(rgb.min()) < -1e-6 or float(rgb.max()) > 1.0001:
        fail(f"{row.point_path}: rgb must be [0,1] or [0,255]")
    rgb = np.clip(rgb, 0.0, 1.0)

    if normals is not None:
        if normals.shape != xyz.shape or not np.isfinite(normals).all():
            fail(f"{row.point_path}: normals must be finite [N,3]")
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        normals[valid] /= norms[valid]
        normals[~valid] = 0.0

    if membership.ndim != 2 or membership.shape[0] < 1 or membership.shape[1] < 1:
        fail(f"{row.patch_npz}: membership must be [M,K], got {membership.shape}")
    if membership.dtype.kind not in "iu":
        fail(f"{row.patch_npz}: membership must contain integer point indices")
    membership = membership.astype(np.int64, copy=False)
    if int(membership.min()) < 0 or int(membership.max()) >= len(xyz):
        fail(
            f"{row.patch_npz}: membership range [{membership.min()}, {membership.max()}] "
            f"is outside point range [0, {len(xyz) - 1}]"
        )
    return xyz, rgb, normals, membership

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        fail("opencv is required: pip install 'opencv-python-headless<5'")
    flat = np.ascontiguousarray(rgb.reshape(-1, 1, 3), dtype=np.float32)
    return cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    import cv2
    flat = np.ascontiguousarray(lab.reshape(-1, 1, 3), dtype=np.float32)
    rgb = cv2.cvtColor(flat, cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)

def geometry_guided_filter_cpu(
    xyz: np.ndarray,
    lab: np.ndarray,
    normals: Optional[np.ndarray],
    tree: object,
    k: int,
    sigma_space: float,
    sigma_color: float,
    sigma_normal: float,
    chunk_size: int,
    workers: int,
) -> np.ndarray:
    """Chunked bilateral filter in 3D; output exists on the same coordinates."""
    n = len(xyz)
    k = min(max(2, int(k)), n)
    out = np.empty_like(lab, dtype=np.float32)
    eps = np.float32(1e-8)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        distances, indices = tree.query(xyz[start:end], k=k, workers=workers)
        distances = np.asarray(distances, dtype=np.float32)
        indices = np.asarray(indices, dtype=np.int64)
        if distances.ndim == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        # Local scale removes point-cloud unit/content scale without using MOS.
        local_radius = np.maximum(distances[:, -1:], eps)
        w = np.exp(-0.5 * (distances / (sigma_space * local_radius + eps)) ** 2)
        center_lab = lab[start:end, None, :]
        neighbor_lab = lab[indices]
        delta_e = np.linalg.norm(neighbor_lab - center_lab, axis=2)
        w *= np.exp(-0.5 * (delta_e / max(sigma_color, 1e-6)) ** 2)

        if normals is not None and sigma_normal > 0:
            center_n = normals[start:end, None, :]
            neighbor_n = normals[indices]
            # abs(dot) is robust to inconsistent normal orientation.
            dot = np.abs(np.sum(center_n * neighbor_n, axis=2)).clip(0.0, 1.0)
            valid_n = (np.linalg.norm(center_n, axis=2) > 0) & (np.linalg.norm(neighbor_n, axis=2) > 0)
            normal_delta = np.where(valid_n, 1.0 - dot, 0.0)
            w *= np.exp(-0.5 * (normal_delta / sigma_normal) ** 2)

        denom = np.maximum(w.sum(axis=1, keepdims=True), eps)
        out[start:end] = (w[..., None] * neighbor_lab).sum(axis=1) / denom
    return out


def make_color_fields(
    xyz: np.ndarray,
    rgb_d: np.ndarray,
    normals: Optional[np.ndarray],
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray]:
    if args.knn_backend != "scipy":
        return make_color_fields_gpu(xyz, rgb_d, normals, args)

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        fail("scipy is required: pip install scipy")
    tree = cKDTree(xyz)
    lab_d = rgb_to_lab(rgb_d)
    lab_r = geometry_guided_filter_cpu(
        xyz, lab_d, normals, tree,
        k=args.k_standard,
        sigma_space=args.standard_sigma_space,
        sigma_color=args.standard_sigma_color,
        sigma_normal=args.standard_sigma_normal,
        chunk_size=args.filter_chunk_size,
        workers=args.knn_workers,
    )
    lab_s = geometry_guided_filter_cpu(
        xyz, lab_r, normals, tree,
        k=args.k_strong,
        sigma_space=args.strong_sigma_space,
        sigma_color=args.strong_sigma_color,
        sigma_normal=args.strong_sigma_normal,
        chunk_size=args.filter_chunk_size,
        workers=args.knn_workers,
    )
    return lab_to_rgb(lab_r), lab_to_rgb(lab_s)

def _cuda_device_index(args: argparse.Namespace) -> int:
    """Return the logical CUDA device shared by PyTorch, CuPy and cuML."""
    value = str(getattr(args, "resolved_device", args.device or "cuda"))
    if value == "cuda":
        return 0
    if value.startswith("cuda:"):
        return int(value.split(":", 1)[1])
    fail("GPU KNN requires --device cuda or --device cuda:N")


def _load_gpu_knn_stack() -> Tuple[object, object]:
    try:
        import cupy as cp
        from cuml.neighbors import NearestNeighbors
    except ImportError as exc:
        fail(
            "GPU KNN requires RAPIDS cuML and CuPy in this environment. "
            "Do not use 'pip install cuml'; install a RAPIDS build matching "
            f"your Python/CUDA versions. Original import error: {exc}"
        )
    return cp, NearestNeighbors

def gpu_knn_all_points(
    xyz: np.ndarray,
    k: int,
    args: argparse.Namespace,
) -> Tuple[object, object, object, object]:
    """Build/query GPU KNN once and retain sorted top-k distances and indices.

    Returns ``(cp, xyz_gpu, distances_gpu, indices_gpu)``.  Indices are stored
    as int32 because the current point clouds are far below 2^31 points; this
    halves index memory compared with int64.
    """
    cp, NearestNeighbors = _load_gpu_knn_stack()
    n = int(len(xyz))
    if n >= np.iinfo(np.int32).max:
        fail(f"GPU KNN int32 index storage cannot represent N={n}")
    k = min(max(2, int(k)), n)
    algorithm = args.knn_backend.split("-", 1)[1]
    device_index = _cuda_device_index(args)
    query_chunk = max(1, int(args.gpu_knn_query_chunk_size))

    with cp.cuda.Device(device_index):
        xyz_gpu = cp.asarray(np.ascontiguousarray(xyz, dtype=np.float32))
        distances_gpu = cp.empty((n, k), dtype=cp.float32)
        indices_gpu = cp.empty((n, k), dtype=cp.int32)
        expected_gib = n * k * 8 / (1024 ** 3)
        print(
            f"  GPU KNN: backend={args.knn_backend}, N={n}, k={k}, "
            f"result_memory~{expected_gib:.2f} GiB, query_chunk={query_chunk}",
            flush=True,
        )
        started = time.perf_counter()
        try:
            knn = NearestNeighbors(
                n_neighbors=k,
                algorithm=algorithm,
                metric="euclidean",
                output_type="cupy",
            )
            knn.fit(xyz_gpu)
            for start in range(0, n, query_chunk):
                end = min(n, start + query_chunk)
                distances, indices = knn.kneighbors(
                    xyz_gpu[start:end], n_neighbors=k, return_distance=True
                )
                distances = cp.asarray(distances, dtype=cp.float32)
                indices = cp.asarray(indices)
                if distances.ndim != 2 or distances.shape != (end - start, k):
                    fail(
                        "unexpected cuML KNN output shape: "
                        f"distances={distances.shape}, expected={(end - start, k)}"
                    )
                # cuML normally returns sorted neighbours. Sort defensively
                # only if a backend/version violates that contract.
                if k > 1 and bool(cp.any(distances[:, 1:] < distances[:, :-1]).item()):
                    order = cp.argsort(distances, axis=1)
                    distances = cp.take_along_axis(distances, order, axis=1)
                    indices = cp.take_along_axis(indices, order, axis=1)
                distances_gpu[start:end] = distances
                indices_gpu[start:end] = indices.astype(cp.int32, copy=False)
                if args.gpu_progress and (end == n or end // query_chunk % 10 == 0):
                    print(f"    KNN queried {end}/{n} points", flush=True)
            cp.cuda.get_current_stream().synchronize()
        except Exception as exc:
            fail(
                f"{args.knn_backend} failed for N={n}, k={k}: {exc}. "
                "Reduce --gpu-knn-query-chunk-size if this is a CUDA OOM."
            )
        finally:
            if "knn" in locals():
                del knn
        print(f"  GPU KNN finished in {time.perf_counter() - started:.2f}s", flush=True)
    return cp, xyz_gpu, distances_gpu, indices_gpu

def _filter_selected_queries_numpy(
    query_ids: np.ndarray,
    lab: np.ndarray,
    normals: Optional[np.ndarray],
    distances: np.ndarray,
    indices: np.ndarray,
    sigma_space: float,
    sigma_color: float,
    sigma_normal: float,
) -> np.ndarray:
    """Apply the frozen bilateral rule to selected queries for KNN QA only."""
    eps = np.float32(1e-8)
    local_radius = np.maximum(distances[:, -1:], eps)
    w = np.exp(-0.5 * (distances / (sigma_space * local_radius + eps)) ** 2)
    center_lab = lab[query_ids, None, :]
    neighbor_lab = lab[indices]
    delta_e = np.linalg.norm(neighbor_lab - center_lab, axis=2)
    w *= np.exp(-0.5 * (delta_e / max(float(sigma_color), 1e-6)) ** 2)

    if normals is not None and sigma_normal > 0:
        center_n = normals[query_ids, None, :]
        neighbor_n = normals[indices]
        dot = np.abs(np.sum(center_n * neighbor_n, axis=2)).clip(0.0, 1.0)
        valid_n = (np.linalg.norm(center_n, axis=2) > 0) & (
            np.linalg.norm(neighbor_n, axis=2) > 0
        )
        normal_delta = np.where(valid_n, 1.0 - dot, 0.0)
        w *= np.exp(-0.5 * (normal_delta / sigma_normal) ** 2)

    denom = np.maximum(w.sum(axis=1, keepdims=True), eps)
    return ((w[..., None] * neighbor_lab).sum(axis=1) / denom).astype(np.float32)

def verify_gpu_knn_against_ckdtree(
    xyz: np.ndarray,
    lab: np.ndarray,
    normals: Optional[np.ndarray],
    distances_gpu: object,
    indices_gpu: object,
    cp: object,
    args: argparse.Namespace,
) -> None:
    """Tie-aware comparison of GPU KNN and cKDTree on sampled queries.

    Regular point clouds frequently contain many candidates at the same
    distance. In that case two exact KNN implementations can return different
    point IDs while returning the same sorted distance sequence. ID recall is
    therefore reported, but acceptance also checks distances and the actual
    bilateral-filter output affected by those tie choices.
    """
    query_count = min(int(args.knn_verify_queries), len(xyz))
    if query_count <= 0:
        return
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        fail("--knn-verify-queries requires scipy for the cKDTree reference")

    rng = np.random.default_rng(int(args.knn_verify_seed))
    query_ids = np.sort(rng.choice(len(xyz), size=query_count, replace=False))
    max_k = min(int(args.k_strong), len(xyz))
    tree = cKDTree(xyz)
    cpu_d, cpu_i = tree.query(
        xyz[query_ids], k=max_k, workers=args.knn_workers
    )
    cpu_d = np.asarray(cpu_d, dtype=np.float32).reshape(query_count, max_k)
    cpu_i = np.asarray(cpu_i, dtype=np.int64).reshape(query_count, max_k)
    query_gpu = cp.asarray(query_ids, dtype=cp.int64)
    gpu_d = cp.asnumpy(distances_gpu[query_gpu, :max_k])
    gpu_i = cp.asnumpy(indices_gpu[query_gpu, :max_k]).astype(np.int64)

    checks = sorted({min(int(args.k_standard), max_k), max_k})
    recalls = []
    filter_delta_p99 = []
    for check_k in checks:
        row_recalls = [
            len(set(cpu_i[row, :check_k]).intersection(gpu_i[row, :check_k])) / check_k
            for row in range(query_count)
        ]
        recall = float(np.mean(row_recalls))
        recalls.append(recall)
        print(f"  KNN check: k={check_k}, mean_topk_recall={recall:.6f}", flush=True)

        if check_k == min(int(args.k_standard), max_k):
            sigma_space = args.standard_sigma_space
            sigma_color = args.standard_sigma_color
            sigma_normal = args.standard_sigma_normal
        else:
            sigma_space = args.strong_sigma_space
            sigma_color = args.strong_sigma_color
            sigma_normal = args.strong_sigma_normal
        cpu_filtered = _filter_selected_queries_numpy(
            query_ids, lab, normals, cpu_d[:, :check_k], cpu_i[:, :check_k],
            sigma_space, sigma_color, sigma_normal,
        )
        gpu_filtered = _filter_selected_queries_numpy(
            query_ids, lab, normals, gpu_d[:, :check_k], gpu_i[:, :check_k],
            sigma_space, sigma_color, sigma_normal,
        )
        filter_delta = np.linalg.norm(gpu_filtered - cpu_filtered, axis=1)
        delta_mean = float(np.mean(filter_delta))
        delta_p99 = float(np.quantile(filter_delta, 0.99))
        delta_max = float(np.max(filter_delta))
        filter_delta_p99.append(delta_p99)
        print(
            f"  KNN check: k={check_k}, bilateral_Lab_delta "
            f"mean={delta_mean:.3e}, p99={delta_p99:.3e}, max={delta_max:.3e}",
            flush=True,
        )

    distance_abs = np.abs(gpu_d - cpu_d)
    distance_rel = distance_abs / np.maximum(np.abs(cpu_d), 1e-6)
    distance_rel_p99 = float(np.quantile(distance_rel, 0.99))
    distance_abs_max = float(np.max(distance_abs))
    print(
        f"  KNN check: all_rank_distance_rel_p99={distance_rel_p99:.3e}, "
        f"all_rank_distance_abs_max={distance_abs_max:.3e}",
        flush=True,
    )

    cpu_radius = cpu_d[:, -1]
    gpu_radius = gpu_d[:, -1]
    radius_rel = np.abs(gpu_radius - cpu_radius) / np.maximum(np.abs(cpu_radius), 1e-6)
    radius_p99 = float(np.quantile(radius_rel, 0.99))
    radius_max_abs = float(np.max(np.abs(gpu_radius - cpu_radius)))
    print(
        f"  KNN check: kth_radius_rel_p99={radius_p99:.3e}, "
        f"kth_radius_abs_max={radius_max_abs:.3e}, queries={query_count}",
        flush=True,
    )
    distances_ok = (
        distance_rel_p99 <= args.knn_max_radius_rel_error
        and radius_p99 <= args.knn_max_radius_rel_error
    )
    filtering_ok = max(filter_delta_p99) <= args.knn_max_filter_deltae_p99
    if not distances_ok or not filtering_ok:
        fail(
            "GPU KNN verification failed: "
            f"all-rank distance p99 relative error={distance_rel_p99:.3e}, "
            f"radius p99 relative error={radius_p99:.3e} "
            f"(required <= {args.knn_max_radius_rel_error}); "
            f"bilateral Lab delta p99 max={max(filter_delta_p99):.3e} "
            f"(required <= {args.knn_max_filter_deltae_p99}). "
            "Do not use this backend as a drop-in replacement for cKDTree."
        )
    if min(recalls) < args.knn_min_recall:
        print(
            "  WARNING: point-ID recall is below the reporting threshold, but "
            "sorted distances and bilateral outputs passed. This is consistent "
            "with equal-distance tie ordering; recall is diagnostic only.",
            flush=True,
        )

def geometry_guided_filter_gpu(
    xyz_gpu: object,
    lab_gpu: object,
    normals_gpu: Optional[object],
    distances_gpu: object,
    indices_gpu: object,
    k: int,
    sigma_space: float,
    sigma_color: float,
    sigma_normal: float,
    chunk_size: int,
    cp: object,
) -> object:
    """GPU bilateral filtering using a previously computed shared KNN table."""
    n = int(xyz_gpu.shape[0])
    k = min(max(2, int(k)), int(indices_gpu.shape[1]))
    out = cp.empty_like(lab_gpu, dtype=cp.float32)
    eps = cp.float32(1e-8)
    sigma_color = max(float(sigma_color), 1e-6)
    chunk_size = max(1, int(chunk_size))

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        distances = distances_gpu[start:end, :k]
        indices = indices_gpu[start:end, :k]
        local_radius = cp.maximum(distances[:, -1:], eps)
        w = cp.exp(-0.5 * (distances / (sigma_space * local_radius + eps)) ** 2)

        center_lab = lab_gpu[start:end, None, :]
        neighbor_lab = lab_gpu[indices]
        delta_e = cp.linalg.norm(neighbor_lab - center_lab, axis=2)
        w *= cp.exp(-0.5 * (delta_e / sigma_color) ** 2)

        if normals_gpu is not None and sigma_normal > 0:
            center_n = normals_gpu[start:end, None, :]
            neighbor_n = normals_gpu[indices]
            dot = cp.abs(cp.sum(center_n * neighbor_n, axis=2)).clip(0.0, 1.0)
            valid_n = (cp.linalg.norm(center_n, axis=2) > 0) & (
                cp.linalg.norm(neighbor_n, axis=2) > 0
            )
            normal_delta = cp.where(valid_n, 1.0 - dot, 0.0)
            w *= cp.exp(-0.5 * (normal_delta / sigma_normal) ** 2)

        denom = cp.maximum(w.sum(axis=1, keepdims=True), eps)
        out[start:end] = (w[..., None] * neighbor_lab).sum(axis=1) / denom
    return out

def make_color_fields_gpu(
    xyz: np.ndarray,
    rgb_d: np.ndarray,
    normals: Optional[np.ndarray],
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray]:
    """GPU KNN and GPU bilateral construction of Cr/Cs; no MOS is involved."""
    cp, xyz_gpu, distances_gpu, indices_gpu = gpu_knn_all_points(
        xyz, args.k_strong, args
    )
    device_index = _cuda_device_index(args)
    with cp.cuda.Device(device_index):
        lab_d = rgb_to_lab(rgb_d)
        verify_gpu_knn_against_ckdtree(
            xyz, lab_d, normals, distances_gpu, indices_gpu, cp, args
        )
        lab_d_gpu = cp.asarray(lab_d, dtype=cp.float32)
        normals_gpu = (
            cp.asarray(normals, dtype=cp.float32) if normals is not None else None
        )
        started = time.perf_counter()
        lab_r_gpu = geometry_guided_filter_gpu(
            xyz_gpu, lab_d_gpu, normals_gpu, distances_gpu, indices_gpu,
            k=args.k_standard,
            sigma_space=args.standard_sigma_space,
            sigma_color=args.standard_sigma_color,
            sigma_normal=args.standard_sigma_normal,
            chunk_size=args.gpu_filter_chunk_size,
            cp=cp,
        )
        lab_s_gpu = geometry_guided_filter_gpu(
            xyz_gpu, lab_r_gpu, normals_gpu, distances_gpu, indices_gpu,
            k=args.k_strong,
            sigma_space=args.strong_sigma_space,
            sigma_color=args.strong_sigma_color,
            sigma_normal=args.strong_sigma_normal,
            chunk_size=args.gpu_filter_chunk_size,
            cp=cp,
        )
        cp.cuda.get_current_stream().synchronize()
        print(
            f"  GPU color fields finished in {time.perf_counter() - started:.2f}s",
            flush=True,
        )
        lab_r = cp.asnumpy(lab_r_gpu)
        lab_s = cp.asnumpy(lab_s_gpu)

        del xyz_gpu, distances_gpu, indices_gpu, lab_d_gpu, lab_r_gpu, lab_s_gpu
        if normals_gpu is not None:
            del normals_gpu
        cp.get_default_memory_pool().free_all_blocks()
    return lab_to_rgb(lab_r), lab_to_rgb(lab_s)


def field_cache_key(row: object, args: argparse.Namespace) -> str:
    payload = {
        "version": 2,
        "point_path": str(Path(row.point_path).resolve()),
        "point_mtime_ns": Path(row.point_path).stat().st_mtime_ns,
        "xyz_key": args.xyz_key,
        "rgb_key": args.rgb_key,
        "normals_key": args.normals_key,
        "k_standard": args.k_standard,
        "k_strong": args.k_strong,
        "standard_sigma_space": args.standard_sigma_space,
        "standard_sigma_color": args.standard_sigma_color,
        "standard_sigma_normal": args.standard_sigma_normal,
        "strong_sigma_space": args.strong_sigma_space,
        "strong_sigma_color": args.strong_sigma_color,
        "strong_sigma_normal": args.strong_sigma_normal,
        # CPU cKDTree and GPU KNN caches must never be confused. Even when
        # sampled verification passes, tie ordering can differ at equal XYZ.
        "knn_backend": args.knn_backend,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_or_build_fields(
    row: object,
    xyz: np.ndarray,
    rgb_d: np.ndarray,
    normals: Optional[np.ndarray],
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Path, bool]:
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_dataset = str(row.dataset).replace("/", "_")
    safe_sample = str(row.sample_id).replace("/", "_")
    path = cache_dir / safe_dataset / f"{safe_sample}.npz"
    key = field_cache_key(row, args)
    if path.is_file() and not args.rebuild_fields:
        with np.load(path, allow_pickle=False) as z:
            cached_key = str(np.asarray(z["cache_key"]).item()) if "cache_key" in z else ""
            if cached_key == key and "rgb_r" in z and "rgb_s" in z:
                rgb_r = np.asarray(z["rgb_r"], dtype=np.float32)
                rgb_s = np.asarray(z["rgb_s"], dtype=np.float32)
                if rgb_r.shape == rgb_d.shape and rgb_s.shape == rgb_d.shape:
                    return rgb_r, rgb_s, path, True
    rgb_r, rgb_s = make_color_fields(xyz, rgb_d, normals, args)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rgb_r=rgb_r.astype(np.float16), rgb_s=rgb_s.astype(np.float16), cache_key=key)
    return rgb_r, rgb_s, path, False


def render_variant(original: Image.Image, id_map: np.ndarray, rgb: np.ndarray) -> Image.Image:
    base = np.asarray(original.convert("RGB"), dtype=np.uint8).copy()
    if base.shape[:2] != id_map.shape:
        fail(f"image/id-map size mismatch: image={base.shape[:2]}, idmap={id_map.shape}")
    valid = id_map >= 0
    if valid.any():
        max_index = int(id_map[valid].max())
        if max_index >= len(rgb):
            fail(f"id map maximum {max_index} >= number of points {len(rgb)}")
        base[valid] = np.rint(np.clip(rgb[id_map[valid]], 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")

def add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--samples-csv", type=Path, required=True)
    p.add_argument("--views-csv", type=Path, required=True)
    p.add_argument(
        "--project-root", type=Path, default=Path("."),
        help="base for relative paths stored inside both CSV files",
    )
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--limit-samples", type=int, default=None, help="per dataset")
    p.add_argument("--xyz-key", default="xyz")
    p.add_argument("--rgb-key", default="rgb")
    p.add_argument("--normals-key", default="normals")
    p.add_argument(
        "--membership-key",
        default="pd_idx",
        help="Point-MAE [anchors, neighbours] Pd point-index array",
    )
    p.add_argument("--idmap-key", default="point_index")



# ============ e25_qualiclip_directional_patch.py ============
# Keep only the two pure-geometry functions: anchor -> 2D support, square context crop.

def projected_patch_supports(
    id_map: np.ndarray,
    membership: np.ndarray,
    crop_min_side: int,
    crop_context_scale: float,
    crop_max_side: int,
) -> List[dict]:
    """Return exact visible support and one context crop box per 3D anchor.

    Pixel splatting is prevented from shifting the crop centre: every visible
    3D member first contributes one 2D centroid, then the crop centre is the
    median of those point centroids.  The projected member bbox controls the
    adaptive side length; ``crop_min_side`` supplies context for sparse patches.
    """
    if id_map.ndim != 2:
        fail(f"id map must be HxW, got {id_map.shape}")
    if membership.ndim != 2:
        fail(f"membership must be [anchors, members], got {membership.shape}")

    h, w = id_map.shape
    relevant = np.unique(membership)
    flat = id_map.reshape(-1)
    selected = np.isin(flat, relevant, assume_unique=False)
    if not selected.any():
        return [
            {
                "visible_points": 0,
                "visible_pixels": 0,
                "center_x": np.nan,
                "center_y": np.nan,
                "bbox_side": 0.0,
                "crop_side": 0,
                "crop_left": 0,
                "crop_top": 0,
                "crop_right": 0,
                "crop_bottom": 0,
                "crop_foreground_pixels": 0,
                "crop_foreground_ratio": 0.0,
            }
            for _ in range(len(membership))
        ]

    pixels = np.flatnonzero(selected)
    point_ids = flat[pixels]
    ys = pixels // w
    xs = pixels % w
    result: List[dict] = []

    for members in membership:
        take = np.isin(point_ids, members, assume_unique=False)
        if not take.any():
            result.append({
                "visible_points": 0,
                "visible_pixels": 0,
                "center_x": np.nan,
                "center_y": np.nan,
                "bbox_side": 0.0,
                "crop_side": 0,
                "crop_left": 0,
                "crop_top": 0,
                "crop_right": 0,
                "crop_bottom": 0,
                "crop_foreground_pixels": 0,
                "crop_foreground_ratio": 0.0,
            })
            continue

        local_ids = point_ids[take]
        local_x = xs[take].astype(np.float64)
        local_y = ys[take].astype(np.float64)
        unique_ids, inverse = np.unique(local_ids, return_inverse=True)
        counts = np.bincount(inverse).astype(np.float64)
        point_x = np.bincount(inverse, weights=local_x) / counts
        point_y = np.bincount(inverse, weights=local_y) / counts

        center_x = float(np.median(point_x))
        center_y = float(np.median(point_y))
        bbox_w = float(point_x.max() - point_x.min() + 1.0)
        bbox_h = float(point_y.max() - point_y.min() + 1.0)
        bbox_side = max(bbox_w, bbox_h)
        crop_side = max(crop_min_side, int(math.ceil(bbox_side * crop_context_scale)))
        if crop_max_side > 0:
            # Never cut away the projected members merely to respect the cap.
            crop_side = max(int(math.ceil(bbox_side)), min(crop_side, crop_max_side))
        crop_side = max(1, int(crop_side))

        left = int(math.floor(center_x - crop_side / 2.0))
        top = int(math.floor(center_y - crop_side / 2.0))
        # Shift the window inside the rendered image whenever its side fits.
        # This avoids adding artificial black padding merely because an anchor
        # is close to an image boundary. If the requested context is larger
        # than the image, centre the whole image and let PIL pad symmetrically.
        left = min(max(left, 0), w - crop_side) if crop_side <= w else (w - crop_side) // 2
        top = min(max(top, 0), h - crop_side) if crop_side <= h else (h - crop_side) // 2
        right = left + crop_side
        bottom = top + crop_side
        overlap_left = max(left, 0)
        overlap_top = max(top, 0)
        overlap_right = min(right, w)
        overlap_bottom = min(bottom, h)
        if overlap_right > overlap_left and overlap_bottom > overlap_top:
            crop_foreground_pixels = int(np.count_nonzero(
                id_map[overlap_top:overlap_bottom, overlap_left:overlap_right] >= 0
            ))
        else:
            crop_foreground_pixels = 0
        crop_foreground_ratio = crop_foreground_pixels / float(crop_side * crop_side)
        result.append({
            "visible_points": int(len(unique_ids)),
            "visible_pixels": int(take.sum()),
            "center_x": center_x,
            "center_y": center_y,
            "bbox_side": bbox_side,
            "crop_side": crop_side,
            "crop_left": left,
            "crop_top": top,
            "crop_right": right,
            "crop_bottom": bottom,
            "crop_foreground_pixels": crop_foreground_pixels,
            "crop_foreground_ratio": crop_foreground_ratio,
        })
    return result

def context_crop(image: Image.Image, support: dict, output_size: int) -> Image.Image:
    """Apply one square crop; PIL pads out-of-image areas with black."""
    box = (
        int(support["crop_left"]),
        int(support["crop_top"]),
        int(support["crop_right"]),
        int(support["crop_bottom"]),
    )
    crop = image.convert("RGB").crop(box)
    resampling = getattr(Image, "Resampling", Image)
    return crop.resize((output_size, output_size), resampling.BICUBIC)



# ============ e28_self_reference_joint_color.py ============
# Keep only two functions: crop mask and foreground Lab mean alignment.

def crop_mask(id_map: np.ndarray, support: dict, output_size: int) -> np.ndarray:
    """Crop the foreground mask with the exact E25 box and nearest resize."""
    binary = Image.fromarray((id_map >= 0).astype(np.uint8) * 255, mode="L")
    box = (
        int(support["crop_left"]), int(support["crop_top"]),
        int(support["crop_right"]), int(support["crop_bottom"]),
    )
    resampling = getattr(Image, "Resampling", Image)
    mask = binary.crop(box).resize((output_size, output_size), resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8) >= 128

def preserve_foreground_lab_mean(
    distorted: Image.Image,
    repaired: Image.Image,
    foreground: np.ndarray,
) -> Tuple[Image.Image, float, float]:
    """Match repaired foreground mean Lab to distorted foreground mean Lab."""
    if foreground.shape != (distorted.height, distorted.width):
        fail("internal foreground/image shape mismatch")
    if not foreground.any():
        return repaired, np.nan, np.nan
    try:
        import cv2
    except ImportError:
        fail("Lab mean preservation requires opencv-python-headless<5")

    d_rgb = np.asarray(distorted.convert("RGB"), dtype=np.float32) / 255.0
    r_rgb = np.asarray(repaired.convert("RGB"), dtype=np.float32) / 255.0
    d_lab = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2LAB)
    r_lab = cv2.cvtColor(r_rgb, cv2.COLOR_RGB2LAB)
    shift = d_lab[foreground].mean(axis=0) - r_lab[foreground].mean(axis=0)
    before = float(np.linalg.norm(shift))
    matched = r_lab.copy()
    matched[foreground] += shift
    matched[..., 0] = np.clip(matched[..., 0], 0.0, 100.0)
    matched[..., 1:] = np.clip(matched[..., 1:], -127.0, 127.0)
    out_rgb = cv2.cvtColor(matched, cv2.COLOR_LAB2RGB)
    out_rgb = np.clip(out_rgb, 0.0, 1.0)
    out = Image.fromarray(np.rint(out_rgb * 255.0).astype(np.uint8), mode="RGB")
    out_lab = cv2.cvtColor(np.asarray(out, dtype=np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    after = float(np.linalg.norm(d_lab[foreground].mean(axis=0) - out_lab[foreground].mean(axis=0)))
    return out, before, after



# ============ e30_hierarchical_adaptive_fusion.py ============
# Keep the reporting functions: SRCC convention + dataset/content metrics.

def safe_spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    try:
        from scipy.stats import spearmanr
    except ImportError:
        fail("evaluation requires scipy")
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x_array) & np.isfinite(y_array)
    x_array, y_array = x_array[finite], y_array[finite]
    if len(x_array) < 3 or np.ptp(x_array) == 0 or np.ptp(y_array) == 0:
        return np.nan, np.nan
    result = spearmanr(x_array, y_array)
    return float(result.statistic), float(result.pvalue)

def eta_squared_content(frame: pd.DataFrame, score: str) -> float:
    clean = frame.dropna(subset=[score]).copy()
    if clean.empty:
        return np.nan
    values = clean[score].to_numpy(dtype=np.float64)
    grand = float(values.mean())
    total = float(np.square(values - grand).sum())
    if total <= 0:
        return np.nan
    between = 0.0
    for _, group in clean.groupby("content", sort=False):
        between += len(group) * (float(group[score].mean()) - grand) ** 2
    return float(between / total)

def evaluate_scores(
    samples: pd.DataFrame,
    scores: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset_rows: List[dict] = []
    content_rows: List[dict] = []
    wpc_rows: List[dict] = []
    wpc_pattern = re.compile(r"^(.+)_geo_(\d+)_col_(\d+)$")

    for score in scores:
        clean = samples.dropna(subset=[score, "MOS"]).copy()
        for dataset, dataset_frame in clean.groupby("dataset", sort=False):
            global_rho, global_p = safe_spearman(dataset_frame[score], dataset_frame["MOS"])
            within_values: List[float] = []
            for content, group in dataset_frame.groupby("content", sort=False):
                rho, p_value = safe_spearman(group[score], group["MOS"])
                content_rows.append(
                    {
                        "dataset": dataset,
                        "content": content,
                        "score": score,
                        "samples": len(group),
                        "srcc": rho,
                        "p_value": p_value,
                    }
                )
                if np.isfinite(rho):
                    within_values.append(rho)
            within = np.asarray(within_values, dtype=np.float64)
            mean_within = float(within.mean()) if len(within) else np.nan
            dataset_rows.append(
                {
                    "dataset": dataset,
                    "score": score,
                    "samples": len(dataset_frame),
                    "global_srcc": global_rho,
                    "global_p_value": global_p,
                    "mean_within_srcc": mean_within,
                    "median_within_srcc_diagnostic": float(np.median(within))
                    if len(within)
                    else np.nan,
                    "gap": mean_within - global_rho
                    if np.isfinite(mean_within) and np.isfinite(global_rho)
                    else np.nan,
                    "positive_contents": int((within > 0).sum()),
                    "negative_contents": int((within < 0).sum()),
                    "zero_contents": int((within == 0).sum()),
                    "nan_contents": int(dataset_frame["content"].nunique() - len(within)),
                    "eta2_content": eta_squared_content(dataset_frame, score),
                }
            )

        wpc = clean[clean["dataset"].eq("wpc2")].copy()
        if not wpc.empty:
            parsed = wpc["sample_id"].str.extract(wpc_pattern)
            if parsed.notna().all(axis=1).all():
                wpc["geo_qp"] = pd.to_numeric(parsed[1], errors="raise").astype(int)
                wpc["col_qp"] = pd.to_numeric(parsed[2], errors="raise").astype(int)
                for (content, geo_qp), group in wpc.groupby(
                    ["content", "geo_qp"], sort=False
                ):
                    rho, p_value = safe_spearman(group[score], group["MOS"])
                    wpc_rows.append(
                        {
                            "dataset": "wpc2",
                            "content": content,
                            "geo_qp": int(geo_qp),
                            "score": score,
                            "samples": len(group),
                            "srcc": rho,
                            "p_value": p_value,
                        }
                    )
    return pd.DataFrame(dataset_rows), pd.DataFrame(content_rows), pd.DataFrame(wpc_rows)



# ============ e38_single_liqe_dual_scope.py ============
# Scoring core: a single LIQE-mix model in global-quality / local-artifact roles.
# Removed e24./e25./e28./e30. prefixes (same file); probe/fuse subcommands removed.

def finite_mean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else np.nan


def response(x_d: float, x_r: float, x_s: float, color_lambda: float) -> float:
    return float((x_d - x_r) + color_lambda * (x_r - x_s))


def output_paths(output_dir: Path) -> Dict[str, Path]:
    return {
        "view_patch": output_dir / "e38_view_patch_scores.csv",
        "patch": output_dir / "e38_patch_scores.csv",
        "sample": output_dir / "e38_sample_scores.csv",
        "diagnostics": output_dir / "e38_diagnostics.csv",
        "dataset_metrics": output_dir / "e38_dataset_metrics.csv",
        "content_metrics": output_dir / "e38_content_metrics.csv",
        "wpc_coloronly": output_dir / "e38_wpc_coloronly.csv",
        "config": output_dir / "e38_config.json",
    }

def image_tensor(image: Image.Image, torch_module: object) -> object:
    array = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    return torch_module.from_numpy(array).permute(2, 0, 1).contiguous()


def ensure_min_side(image: Image.Image, minimum: int = 224) -> Image.Image:
    """Upscale only when LIQE's required short side is below 224."""
    if min(image.width, image.height) >= minimum:
        return image.convert("RGB")
    scale = minimum / float(min(image.width, image.height))
    size = (
        max(minimum, int(math.ceil(image.width * scale))),
        max(minimum, int(math.ceil(image.height * scale))),
    )
    resampling = getattr(Image, "Resampling", Image)
    return image.convert("RGB").resize(size, resampling.BICUBIC)

def unwrap_liqe_net(metric: object) -> object:
    net = getattr(metric, "net", None)
    if net is None:
        fail("pyiqa LIQE wrapper has no .net attribute")
    if hasattr(net, "module"):
        net = net.module
    required = (
        "clip_model",
        "text_features",
        "default_mean",
        "default_std",
        "step",
        "num_patch",
        "mtl",
    )
    missing = [name for name in required if not hasattr(net, name)]
    if missing:
        fail(f"installed pyiqa LIQE interface is incompatible; missing {missing}")
    if not bool(net.mtl):
        fail("LIQE is not in multitask mode; use metric name 'liqe_mix'")
    expected_texts = len(LIQE_QUALITIES) * len(LIQE_SCENES) * len(LIQE_DISTORTIONS)
    if int(net.text_features.shape[0]) != expected_texts:
        fail(
            f"LIQE text feature count is {int(net.text_features.shape[0])}, "
            f"expected {expected_texts}; category order cannot be trusted"
        )
    return net


def liqe_joint_forward(net: object, tensor: object) -> Tuple[object, object, object]:
    """Reproduce pyiqa 0.1.16 LIQE forward and retain its task marginals."""
    import torch
    import torch.nn.functional as functional

    batch_size, _, height, width = tensor.shape
    if min(height, width) < 224:
        fail(f"LIQE input short side is below 224: {(height, width)}")
    x = (tensor - net.default_mean.to(tensor)) / net.default_std.to(tensor)
    x = (
        x.unfold(2, 224, int(net.step))
        .unfold(3, 224, int(net.step))
        .permute(0, 2, 3, 1, 4, 5)
        .reshape(batch_size, -1, 3, 224, 224)
    )
    patch_count = min(int(net.num_patch), int(x.size(1)))
    if patch_count < 1:
        fail("LIQE produced zero image patches")
    selection_step = max(1, int(x.size(1)) // patch_count)
    selection = torch.arange(patch_count, device=x.device) * selection_step
    if int(selection.max()) >= int(x.size(1)):
        fail("LIQE deterministic patch selection exceeded available patches")
    x = x[:, selection.long(), ...]
    x = x.reshape(batch_size * patch_count, 3, 224, 224)
    text_features = net.text_features.to(x)
    image_features = net.clip_model.encode_image(x, pos_embedding=True)
    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    logits = net.clip_model.logit_scale.exp() * image_features @ text_features.t()
    logits = logits.view(batch_size, patch_count, -1).mean(1)
    joint = functional.softmax(logits, dim=1).view(
        batch_size,
        len(LIQE_QUALITIES),
        len(LIQE_SCENES),
        len(LIQE_DISTORTIONS),
    )
    quality_probability = joint.sum(dim=(2, 3))
    scene_probability = joint.sum(dim=(1, 3))
    distortion_probability = joint.sum(dim=(1, 2))
    levels = torch.arange(1, 6, device=joint.device, dtype=joint.dtype)
    quality = (quality_probability * levels[None, :]).sum(dim=1, keepdim=True)
    return quality, scene_probability, distortion_probability

def load_liqe(device: object, weight_path: Path) -> Tuple[object, object]:
    try:
        import pyiqa
    except ImportError as exc:
        fail("pyiqa is missing; activate the qualiclip environment")
        raise exc
    resolved = weight_path.expanduser().resolve()
    if not resolved.is_file():
        fail(f"LIQE-mix weight not found: {resolved}")
    print(f"LIQE-mix weight: {resolved}", flush=True)
    metric = pyiqa.create_metric(
        "liqe_mix",
        device=device,
        as_loss=False,
        pretrained_model_path=str(resolved),
    )
    metric.eval()
    net = unwrap_liqe_net(metric)
    net.eval()
    return metric, net


def verify_liqe_wrapper(metric: object, net: object, device: object) -> float:
    """Fail if task-marginal extraction no longer matches pyiqa's scalar."""
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260826)
    probe = torch.rand((1, 3, 224, 224), generator=generator).to(device)
    with torch.inference_mode():
        official = metric(probe).reshape(-1)
        extracted, _, _ = liqe_joint_forward(net, probe)
        extracted = extracted.reshape(-1)
    error = float((official - extracted).abs().max().detach().cpu())
    if not np.isfinite(error) or error > 1e-5:
        fail(
            "LIQE marginal wrapper does not reproduce pyiqa scalar; "
            f"max absolute error={error:.3e}"
        )
    print(f"LIQE marginal wrapper check passed: max_abs_error={error:.3e}", flush=True)
    return error

def liqe_scores_batch(
    net: object,
    images: Sequence[Image.Image],
    device: object,
    requested_batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return quality, scene probabilities and distortion probabilities."""
    if not images:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, len(LIQE_SCENES)), dtype=np.float64),
            np.empty((0, len(LIQE_DISTORTIONS)), dtype=np.float64),
        )
    import torch

    qualities: List[np.ndarray] = []
    scenes: List[np.ndarray] = []
    distortions: List[np.ndarray] = []
    start = 0
    batch_size = min(requested_batch_size, len(images))
    while start < len(images):
        current = min(batch_size, len(images) - start)
        batch_images = images[start : start + current]
        sizes = {(image.width, image.height) for image in batch_images}
        if len(sizes) != 1:
            fail(f"LIQE batch contains different image sizes: {sorted(sizes)}")
        tensor = torch.stack(
            [image_tensor(image, torch) for image in batch_images], dim=0
        ).to(device=device, dtype=torch.float32, non_blocking=True)
        try:
            with torch.inference_mode():
                q, scene, distortion = liqe_joint_forward(net, tensor)
            q_np = q.reshape(-1).detach().float().cpu().numpy()
            scene_np = scene.detach().float().cpu().numpy()
            distortion_np = distortion.detach().float().cpu().numpy()
            if len(q_np) != current:
                fail(f"LIQE returned {len(q_np)} scores for {current} images")
            if not (
                np.isfinite(q_np).all()
                and np.isfinite(scene_np).all()
                and np.isfinite(distortion_np).all()
            ):
                fail("LIQE returned NaN or Inf")
            qualities.append(q_np)
            scenes.append(scene_np)
            distortions.append(distortion_np)
            start += current
            del tensor, q, scene, distortion
        except RuntimeError as exc:
            del tensor
            if "out of memory" not in str(exc).lower() or current == 1:
                raise
            torch.cuda.empty_cache()
            batch_size = max(1, current // 2)
            print(
                f"WARNING: CUDA OOM; retrying LIQE with batch_size={batch_size}",
                flush=True,
            )
    return (
        np.concatenate(qualities).astype(np.float64, copy=False),
        np.concatenate(scenes).astype(np.float64, copy=False),
        np.concatenate(distortions).astype(np.float64, copy=False),
    )


def parse_artifact_classes(value: str) -> Tuple[str, ...]:
    classes = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not classes:
        fail("--artifact-classes is empty")
    unknown = sorted(set(classes) - set(LIQE_DISTORTIONS))
    if unknown:
        fail(
            f"unknown LIQE artifact classes {unknown}; choices={list(LIQE_DISTORTIONS)}"
        )
    if len(set(classes)) != len(classes):
        fail("--artifact-classes contains duplicates")
    return classes

def artifact_probability(probabilities: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return probabilities[:, list(indices)].sum(axis=1)


def path_stamp(path: Path) -> dict:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }

def sample_cache_key(
    sample: object,
    sample_views: pd.DataFrame,
    args: argparse.Namespace,
    artifact_classes: Sequence[str],
) -> str:
    payload = {
        "version": METHOD_VERSION,
        "point": path_stamp(Path(sample.point_path)),
        "membership": path_stamp(Path(sample.patch_npz)),
        "views": [
            {
                "view": row.view,
                "image": path_stamp(Path(row.image_path)),
                "idmap": path_stamp(Path(row.id_map_path)),
            }
            for row in sample_views.sort_values("view").itertuples(index=False)
        ],
        "weight": path_stamp(args.weight_path.expanduser().resolve()),
        "field": {
            "k_standard": args.k_standard,
            "k_strong": args.k_strong,
            "standard_sigma_space": args.standard_sigma_space,
            "standard_sigma_color": args.standard_sigma_color,
            "standard_sigma_normal": args.standard_sigma_normal,
            "strong_sigma_space": args.strong_sigma_space,
            "strong_sigma_color": args.strong_sigma_color,
            "strong_sigma_normal": args.strong_sigma_normal,
            "knn_backend": args.knn_backend,
        },
        "crop": {
            "min_side": args.crop_min_side,
            "context_scale": args.crop_context_scale,
            "max_side": args.crop_max_side,
            "output_size": args.crop_output_size,
            "min_visible_points": args.min_visible_points,
            "min_foreground_ratio": args.min_crop_foreground_ratio,
            "preserve_foreground_lab_mean": args.preserve_foreground_lab_mean,
        },
        "formula": {
            "color_lambda": args.color_lambda,
            "artifact_classes": list(artifact_classes),
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sample_cache_paths(root: Path, dataset: str, sample_id: str) -> Tuple[Path, Path]:
    safe_dataset = str(dataset).replace("/", "_").replace("\\", "_")
    safe_sample = str(sample_id).replace("/", "_").replace("\\", "_")
    base = root / safe_dataset / safe_sample
    return base.with_suffix(".csv"), base.with_suffix(".json")


def load_sample_score_cache(
    csv_path: Path,
    json_path: Path,
    expected_key: str,
) -> Optional[Tuple[pd.DataFrame, dict]]:
    if not csv_path.is_file() or not json_path.is_file():
        return None
    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        if metadata.get("cache_key") != expected_key:
            return None
        frame = pd.read_csv(csv_path, dtype={"sample_id": str})
        require_columns(
            frame,
            [*META_KEYS, "view", "anchor_id", "valid", *VIEW_SCORE_COLUMNS],
            str(csv_path),
        )
        if len(frame) != 384 or frame.duplicated(list(VIEW_PATCH_KEYS)).any():
            return None
        return frame, dict(metadata.get("diagnostic", {}))
    except Exception:
        return None


def save_sample_score_cache(
    frame: pd.DataFrame,
    diagnostic: dict,
    csv_path: Path,
    json_path: Path,
    cache_key: str,
) -> None:
    atomic_csv(frame, csv_path)
    atomic_json(
        {
            "version": METHOD_VERSION,
            "cache_key": cache_key,
            "rows": len(frame),
            "diagnostic": diagnostic,
        },
        json_path,
    )


def blank_view_row(sample: object, view: str, anchor_id: int, support: dict) -> dict:
    row = {
        "dataset": sample.dataset,
        "sample_id": sample.sample_id,
        "content": sample.content,
        "MOS": sample.MOS,
        "view": view,
        "anchor_id": anchor_id,
        **support,
        "valid": 0,
    }
    numeric = (
        "q_global_d",
        "q_global_r",
        "q_global_s",
        "artifact_global_d",
        "artifact_global_r",
        "artifact_global_s",
        "scene_confidence_global_d",
        "q_local_d",
        "q_local_r",
        "q_local_s",
        "artifact_local_d",
        "artifact_local_r",
        "artifact_local_s",
        "rho_support",
        "rho_artifact_gate",
        *VIEW_SCORE_COLUMNS,
    )
    for column in numeric:
        row[column] = np.nan
    for column in (
        "scene_label_global_d",
        "distortion_label_global_d",
        "distortion_label_local_d",
        "distortion_label_local_r",
        "distortion_label_local_s",
    ):
        row[column] = ""
    return row


def preserve_view_lab_mean(
    distorted: Image.Image,
    repaired: Image.Image,
    id_map: np.ndarray,
    enabled: bool,
) -> Image.Image:
    if not enabled:
        return repaired
    matched, _, _ = preserve_foreground_lab_mean(
        distorted, repaired, id_map >= 0
    )
    return matched

def score_one_sample(
    sample: object,
    sample_views: pd.DataFrame,
    args: argparse.Namespace,
    net: object,
    device: object,
    artifact_indices: Sequence[int],
) -> Tuple[pd.DataFrame, dict]:
    started = time.perf_counter()
    xyz, rgb_d, normals, membership = load_sample_arrays(
        sample,
        args.xyz_key,
        args.rgb_key,
        args.normals_key,
        args.membership_key,
    )
    if membership.shape != (64, 32):
        fail(
            f"{sample.dataset}/{sample.sample_id}: expected pd_idx shape (64,32), "
            f"got {membership.shape}"
        )
    rgb_r, rgb_s, field_cache_path, field_cache_hit = load_or_build_fields(
        sample, xyz, rgb_d, normals, args
    )

    view_order = {name: index for index, name in enumerate(VIEWS)}
    sample_views = sample_views.copy()
    sample_views["_order"] = sample_views["view"].map(view_order)
    sample_views = sample_views.sort_values("_order")
    if len(sample_views) != 6 or set(sample_views["view"]) != set(VIEWS):
        fail(f"{sample.dataset}/{sample.sample_id}: expected exactly six views")

    rows: List[dict] = []
    valid_anchor_views = 0
    global_inference_seconds = 0.0
    local_inference_seconds = 0.0
    crop_seconds = 0.0
    saved = 0
    local_artifact_d_values: List[float] = []
    support_values: List[float] = []

    for view in sample_views.itertuples(index=False):
        id_map = load_id_map(Path(view.id_map_path), args.idmap_key)
        with Image.open(view.image_path) as opened:
            image_d = opened.convert("RGB")
        if (image_d.height, image_d.width) != id_map.shape:
            fail(f"{view.image_path}: image/id-map shape mismatch")
        # Keep the raw reconstructed views for local crops.  The global and
        # local branches each receive exactly one foreground-Lab mean match at
        # their own spatial scale; reusing an already matched full view here
        # would apply the correction twice to the local crop.
        image_r_raw = render_variant(image_d, id_map, rgb_r)
        image_s_raw = render_variant(image_d, id_map, rgb_s)
        image_r_global = preserve_view_lab_mean(
            image_d, image_r_raw, id_map, args.preserve_foreground_lab_mean
        )
        image_s_global = preserve_view_lab_mean(
            image_d, image_s_raw, id_map, args.preserve_foreground_lab_mean
        )

        global_images = [
            ensure_min_side(image_d),
            ensure_min_side(image_r_global),
            ensure_min_side(image_s_global),
        ]
        global_started = time.perf_counter()
        g_quality, g_scene, g_distortion = liqe_scores_batch(
            net, global_images, device, min(args.batch_size, 3)
        )
        global_inference_seconds += time.perf_counter() - global_started
        if len(g_quality) != 3:
            fail("internal global LIQE output count mismatch")
        g_quality_norm = (g_quality - 1.0) / 4.0
        g_artifact = artifact_probability(g_distortion, artifact_indices)
        c_global = response(
            float(g_quality_norm[0]),
            float(g_quality_norm[1]),
            float(g_quality_norm[2]),
            args.color_lambda,
        )
        global_scene_index = int(np.argmax(g_scene[0]))
        global_distortion_index = int(np.argmax(g_distortion[0]))

        crop_started = time.perf_counter()
        supports = projected_patch_supports(
            id_map,
            membership,
            args.crop_min_side,
            args.crop_context_scale,
            args.crop_max_side,
        )
        inference_images: List[Image.Image] = []
        pending: List[Tuple[int, dict]] = []
        rows_for_view: Dict[int, dict] = {}
        for anchor_id, support in enumerate(supports):
            row = blank_view_row(sample, view.view, anchor_id, support)
            row.update(
                {
                    "q_global_d": float(g_quality_norm[0]),
                    "q_global_r": float(g_quality_norm[1]),
                    "q_global_s": float(g_quality_norm[2]),
                    "artifact_global_d": float(g_artifact[0]),
                    "artifact_global_r": float(g_artifact[1]),
                    "artifact_global_s": float(g_artifact[2]),
                    "scene_confidence_global_d": float(g_scene[0, global_scene_index]),
                    "scene_label_global_d": LIQE_SCENES[global_scene_index],
                    "distortion_label_global_d": LIQE_DISTORTIONS[
                        global_distortion_index
                    ],
                    "C_global_quality": c_global,
                }
            )
            rows_for_view[anchor_id] = row
            valid = (
                support["visible_points"] >= args.min_visible_points
                and support["crop_foreground_ratio"]
                >= args.min_crop_foreground_ratio
            )
            if not valid:
                continue
            crop_d = context_crop(image_d, support, args.crop_output_size)
            crop_r = context_crop(image_r_raw, support, args.crop_output_size)
            crop_s = context_crop(image_s_raw, support, args.crop_output_size)
            if args.preserve_foreground_lab_mean:
                mask = crop_mask(id_map, support, args.crop_output_size)
                crop_r, _, _ = preserve_foreground_lab_mean(crop_d, crop_r, mask)
                crop_s, _, _ = preserve_foreground_lab_mean(crop_d, crop_s, mask)
            inference_images.extend((crop_d, crop_r, crop_s))
            pending.append((anchor_id, support))
            if args.save_example_images and saved < args.max_saved_anchors_per_sample:
                target = (
                    args.output_dir
                    / "example_images"
                    / sample.dataset
                    / sample.sample_id
                )
                target.mkdir(parents=True, exist_ok=True)
                stem = f"{view.view}_a{anchor_id:02d}"
                crop_d.save(target / f"{stem}_d.png")
                crop_r.save(target / f"{stem}_r.png")
                crop_s.save(target / f"{stem}_s.png")
                saved += 1
        crop_seconds += time.perf_counter() - crop_started

        local_started = time.perf_counter()
        l_quality, _, l_distortion = liqe_scores_batch(
            net, inference_images, device, args.batch_size
        )
        local_inference_seconds += time.perf_counter() - local_started
        if len(l_quality) != 3 * len(pending):
            fail("internal local LIQE output count mismatch")
        l_quality_norm = (l_quality - 1.0) / 4.0
        l_artifact = artifact_probability(l_distortion, artifact_indices)

        for index, (anchor_id, support) in enumerate(pending):
            offset = 3 * index
            q_d, q_r, q_s = map(float, l_quality_norm[offset : offset + 3])
            a_d, a_r, a_s = map(float, l_artifact[offset : offset + 3])
            c_local_quality = response(q_d, q_r, q_s, args.color_lambda)
            c_local_artifact = -response(a_d, a_r, a_s, args.color_lambda)
            rho_support = min(
                float(support["visible_points"]) / float(membership.shape[1]), 1.0
            )
            rho_artifact = rho_support * a_d
            c_dual = (c_global + rho_support * c_local_artifact) / (
                1.0 + rho_support
            )
            c_quality_multiscope = (
                c_global + rho_support * c_local_quality
            ) / (1.0 + rho_support)
            c_artifact_gated = (
                c_global + rho_artifact * c_local_quality
            ) / (1.0 + rho_artifact)
            d_indices = [
                int(np.argmax(l_distortion[offset + item])) for item in range(3)
            ]
            row = rows_for_view[anchor_id]
            row.update(
                {
                    "valid": 1,
                    "q_local_d": q_d,
                    "q_local_r": q_r,
                    "q_local_s": q_s,
                    "artifact_local_d": a_d,
                    "artifact_local_r": a_r,
                    "artifact_local_s": a_s,
                    "distortion_label_local_d": LIQE_DISTORTIONS[d_indices[0]],
                    "distortion_label_local_r": LIQE_DISTORTIONS[d_indices[1]],
                    "distortion_label_local_s": LIQE_DISTORTIONS[d_indices[2]],
                    "rho_support": rho_support,
                    "rho_artifact_gate": rho_artifact,
                    "C_local_quality": c_local_quality,
                    "C_local_artifact": c_local_artifact,
                    "C_LIQE_dual": c_dual,
                    "C_LIQE_quality_multiscope": c_quality_multiscope,
                    "C_LIQE_artifact_gated_quality": c_artifact_gated,
                }
            )
            valid_anchor_views += 1
            local_artifact_d_values.append(a_d)
            support_values.append(rho_support)
        rows.extend(rows_for_view[index] for index in range(64))

    frame = pd.DataFrame(rows)
    if len(frame) != 384 or frame.duplicated(list(VIEW_PATCH_KEYS)).any():
        fail(f"internal E38 row construction failed for {sample.sample_id}")
    diagnostic = {
        "dataset": sample.dataset,
        "sample_id": sample.sample_id,
        "content": sample.content,
        "valid_anchor_views": valid_anchor_views,
        "association_rate": valid_anchor_views / 384.0,
        "field_cache_hit": int(field_cache_hit),
        "field_cache_path": str(field_cache_path),
        "rho_support_mean": finite_mean(support_values),
        "artifact_probability_d_mean": finite_mean(local_artifact_d_values),
        "crop_seconds": crop_seconds,
        "global_liqe_seconds": global_inference_seconds,
        "local_liqe_seconds": local_inference_seconds,
        "sample_seconds": time.perf_counter() - started,
        "score_cache_hit": 0,
    }
    return frame, diagnostic

def aggregate_patches(
    view_frame: pd.DataFrame,
    min_views_per_anchor: int,
) -> pd.DataFrame:
    rows: List[dict] = []
    extra_values = (
        "rho_support",
        "rho_artifact_gate",
        "artifact_local_d",
        "artifact_local_r",
        "artifact_local_s",
    )
    for key, group in view_frame.groupby([*META_KEYS, "anchor_id"], sort=False):
        if len(group) != 6 or group["view"].nunique() != 6:
            fail(f"patch {key} does not contain six views")
        valid_group = group[group["valid"].eq(1)]
        valid = len(valid_group) >= min_views_per_anchor
        row = {
            **dict(zip((*META_KEYS, "anchor_id"), key)),
            "valid_views": len(valid_group),
            "valid": int(valid),
        }
        for column in (*VIEW_SCORE_COLUMNS, *extra_values):
            row[column] = (
                finite_mean(valid_group[column].to_numpy(dtype=float))
                if valid
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)

def aggregate_samples(
    patch_frame: pd.DataFrame,
    min_valid_anchors: int,
) -> pd.DataFrame:
    rows: List[dict] = []
    for key, group in patch_frame.groupby(list(META_KEYS), sort=False):
        if len(group) != 64 or group["anchor_id"].nunique() != 64:
            fail(f"sample {key} does not contain exactly 64 anchors")
        valid_group = group[group["valid"].eq(1)]
        valid = len(valid_group) >= min_valid_anchors
        row = {
            **dict(zip(META_KEYS, key)),
            "valid": int(valid),
            "valid_anchors": len(valid_group),
            "total_anchors": 64,
            "anchor_coverage": len(valid_group) / 64.0,
        }
        for column in VIEW_SCORE_COLUMNS:
            row[SAMPLE_SCORE_NAMES[column]] = (
                finite_mean(valid_group[column].to_numpy(dtype=float))
                if valid
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def validate_known_counts(sample_frame: pd.DataFrame, strict: bool, subset: bool) -> None:
    counts = sample_frame.groupby("dataset").size()
    print("E38 sample counts:")
    print(counts.to_string())
    if not strict or subset:
        return
    errors = []
    for dataset, count in counts.items():
        expected = KNOWN_COUNTS.get(dataset)
        if expected is not None and int(count) != expected:
            errors.append(f"{dataset}: observed={int(count)}, expected={expected}")
    if errors:
        fail("known full-dataset count check failed: " + "; ".join(errors))

def run(args: argparse.Namespace) -> None:
    try:
        import torch
        from tqdm import tqdm
    except ImportError:
        fail("run requires torch and tqdm")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        fail("CUDA was requested but torch.cuda.is_available() is False")
    if args.knn_backend != "scipy" and device.type != "cuda":
        fail(f"--knn-backend {args.knn_backend} requires CUDA")
    args.resolved_device = str(device)
    args.weight_path = args.weight_path.expanduser().resolve()

    samples, views = load_manifests(
        args.samples_csv,
        args.views_csv,
        args.project_root,
        args.xyz_key,
        args.rgb_key,
        args.membership_key,
        args.idmap_key,
        args.limit_samples,
        args.datasets,
    )
    args.output_dir = resolve_path(args.output_dir, ROOT)
    args.cache_dir = resolve_path(args.cache_dir, ROOT)
    args.score_cache_dir = resolve_path(args.score_cache_dir, ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.score_cache_dir.mkdir(parents=True, exist_ok=True)
    outputs = output_paths(args.output_dir)
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        fail("outputs exist; inspect them or add --overwrite:\n" + "\n".join(map(str, existing)))

    artifact_classes = parse_artifact_classes(args.artifact_classes)
    artifact_indices = tuple(LIQE_DISTORTIONS.index(name) for name in artifact_classes)
    metric, net = load_liqe(device, args.weight_path)
    wrapper_error = verify_liqe_wrapper(metric, net, device)
    print(
        f"device={device}, torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"samples={len(samples)}, batch={args.batch_size}, "
        f"artifact_classes={artifact_classes}",
        flush=True,
    )

    all_view_frames: List[pd.DataFrame] = []
    diagnostics: List[dict] = []
    for sample in tqdm(
        samples.itertuples(index=False), total=len(samples), desc="E38 LIQE samples"
    ):
        sample_views = views[
            views["dataset"].eq(sample.dataset)
            & views["sample_id"].eq(sample.sample_id)
        ].copy()
        cache_key = sample_cache_key(sample, sample_views, args, artifact_classes)
        cache_csv, cache_json = sample_cache_paths(
            args.score_cache_dir, sample.dataset, sample.sample_id
        )
        cached = None if args.rebuild_score_cache else load_sample_score_cache(
            cache_csv, cache_json, cache_key
        )
        if cached is not None:
            frame, diagnostic = cached
            diagnostic["score_cache_hit"] = 1
        else:
            frame, diagnostic = score_one_sample(
                sample,
                sample_views,
                args,
                net,
                device,
                artifact_indices,
            )
            save_sample_score_cache(
                frame, diagnostic, cache_csv, cache_json, cache_key
            )
        all_view_frames.append(frame)
        diagnostics.append(diagnostic)

    view_frame = pd.concat(all_view_frames, ignore_index=True)
    if view_frame.duplicated(list(VIEW_PATCH_KEYS)).any():
        fail("duplicate E38 view-patch keys after concatenation")
    patch_frame = aggregate_patches(view_frame, args.min_views_per_anchor)
    sample_frame = aggregate_samples(patch_frame, args.min_valid_anchors)
    diagnostics_frame = pd.DataFrame(diagnostics)
    validate_known_counts(
        sample_frame, args.strict_known_counts, args.limit_samples is not None
    )
    invalid = sample_frame[~sample_frame["valid"].eq(1)]
    if args.strict_full_coverage and not invalid.empty:
        fail(
            f"E38 would exclude {len(invalid)} samples; examples:\n"
            + invalid[["dataset", "sample_id", "valid_anchors"]]
            .head(20)
            .to_string(index=False)
        )

    metric_columns = tuple(SAMPLE_SCORE_NAMES.values())
    dataset_metrics, content_metrics, wpc_coloronly = evaluate_scores(
        sample_frame, metric_columns
    )
    atomic_csv(view_frame, outputs["view_patch"])
    atomic_csv(patch_frame, outputs["patch"])
    atomic_csv(sample_frame, outputs["sample"])
    atomic_csv(diagnostics_frame, outputs["diagnostics"])
    atomic_csv(dataset_metrics, outputs["dataset_metrics"])
    atomic_csv(content_metrics, outputs["content_metrics"])
    atomic_csv(wpc_coloronly, outputs["wpc_coloronly"])
    atomic_json(
        {
            "method": METHOD_VERSION,
            "iqa_model": "one pretrained LIQE-mix model",
            "weight_path": str(args.weight_path),
            "liqe_wrapper_max_absolute_error": wrapper_error,
            "quality_range_alignment": "q_norm=(E[quality]-1)/4",
            "response": "Delta(x)=x_d-x_r+lambda_C*(x_r-x_s)",
            "color_lambda": args.color_lambda,
            "artifact_classes": list(artifact_classes),
            "local_artifact_score": "C_local_artifact=-Delta(sum target distortion probability)",
            "primary_formula": "C_LIQE_dual=(C_global+rho_support*C_local_artifact)/(1+rho_support)",
            "rho_support": "min(visible Point-MAE members / 32, 1)",
            "ablation_quality_multiscope": "(C_global+rho*C_local_quality)/(1+rho)",
            "ablation_artifact_gate": "(C_global+rho*a_d*C_local_quality)/(1+rho*a_d)",
            "full_view_role": "LIQE quality marginal on whole projection",
            "local_role": "LIQE distortion marginal and quality marginal on Point-MAE-aligned crop",
            "preserve_foreground_lab_mean": args.preserve_foreground_lab_mean,
            "aggregation": "arithmetic mean over valid views, then arithmetic mean over valid Point-MAE anchors",
            "target_mos_used_for_scoring_or_parameters": False,
            "target_mos_used_for_reporting_only": True,
            "external_pretrained_iqa_weight_used": True,
            "min_views_per_anchor": args.min_views_per_anchor,
            "min_valid_anchors": args.min_valid_anchors,
            "score_cache_dir": str(args.score_cache_dir),
        },
        outputs["config"],
    )

    primary = dataset_metrics[
        dataset_metrics["score"].isin(
            [
                "Q_C_global_quality",
                "Q_C_local_artifact",
                "Q_C_LIQE_dual",
                "Q_C_LIQE_quality_multiscope",
                "Q_C_LIQE_artifact_gated_quality",
            ]
        )
    ]
    print("\nE38 colour-only metrics:")
    print(primary.to_string(index=False))
    print("\nE38 diagnostics:")
    print(
        diagnostics_frame.groupby("dataset").agg(
            samples=("sample_id", "size"),
            score_cache_hit_rate=("score_cache_hit", "mean"),
            field_cache_hit_rate=("field_cache_hit", "mean"),
            association_rate=("association_rate", "mean"),
            rho_support_mean=("rho_support_mean", "mean"),
            artifact_probability_d_mean=("artifact_probability_d_mean", "mean"),
            global_liqe_seconds_mean=("global_liqe_seconds", "mean"),
            local_liqe_seconds_mean=("local_liqe_seconds", "mean"),
            sample_seconds_mean=("sample_seconds", "mean"),
        ).to_string()
    )
    for name, path in outputs.items():
        print(f"{name:16s}: {path}")

def add_field_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/e24_field_cache_gpu_full"),
    )
    parser.add_argument("--rebuild-fields", action="store_true")
    parser.add_argument("--k-standard", type=int, default=32)
    parser.add_argument("--k-strong", type=int, default=128)
    parser.add_argument("--standard-sigma-space", type=float, default=0.55)
    parser.add_argument("--standard-sigma-color", type=float, default=12.0)
    parser.add_argument("--standard-sigma-normal", type=float, default=0.20)
    parser.add_argument("--strong-sigma-space", type=float, default=0.85)
    parser.add_argument("--strong-sigma-color", type=float, default=40.0)
    parser.add_argument("--strong-sigma-normal", type=float, default=0.50)
    parser.add_argument("--filter-chunk-size", type=int, default=4096)
    parser.add_argument("--knn-workers", type=int, default=-1)
    parser.add_argument(
        "--knn-backend",
        choices=["scipy", "cuml-rbc", "cuml-brute", "cuml-auto"],
        default="cuml-rbc",
    )
    parser.add_argument("--gpu-knn-query-chunk-size", type=int, default=65536)
    parser.add_argument("--gpu-filter-chunk-size", type=int, default=32768)
    parser.add_argument("--gpu-progress", action="store_true")
    parser.add_argument("--knn-verify-queries", type=int, default=0)
    parser.add_argument("--knn-verify-seed", type=int, default=20260820)
    parser.add_argument("--knn-min-recall", type=float, default=0.99)
    parser.add_argument("--knn-max-radius-rel-error", type=float, default=1e-3)
    parser.add_argument("--knn-max-filter-deltae-p99", type=float, default=0.5)


# ---- build_parser / validate_args (probe and fuse subcommands removed) ----
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E38 single LIQE-mix global-quality/local-artifact colour branch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    job = sub.add_parser(
        "run", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_input_args(job)
    job.add_argument(
        "--weight-path",
        type=Path,
        default=Path.home() / ".cache/torch/hub/pyiqa/liqe_mix.pt",
    )
    job.add_argument("--output-dir", type=Path, default=Path("outputs/e38_full"))
    job.add_argument(
        "--score-cache-dir",
        type=Path,
        default=Path("outputs/e38_score_cache"),
    )
    job.add_argument("--rebuild-score-cache", action="store_true")
    job.add_argument("--device", default=None)
    job.add_argument("--batch-size", type=int, default=64)
    job.add_argument("--overwrite", action="store_true")
    job.add_argument("--save-example-images", action="store_true")
    job.add_argument("--max-saved-anchors-per-sample", type=int, default=8)
    job.add_argument("--crop-min-side", type=int, default=96)
    job.add_argument("--crop-context-scale", type=float, default=2.0)
    job.add_argument("--crop-max-side", type=int, default=0)
    job.add_argument("--crop-output-size", type=int, default=224)
    job.add_argument("--min-visible-points", type=int, default=1)
    job.add_argument("--min-crop-foreground-ratio", type=float, default=0.0)
    job.add_argument("--min-views-per-anchor", type=int, default=1)
    job.add_argument("--min-valid-anchors", type=int, default=32)
    job.add_argument("--color-lambda", type=float, default=0.25)
    job.add_argument(
        "--artifact-classes",
        default=",".join(DEFAULT_ARTIFACT_CLASSES),
        help="comma-separated frozen LIQE distortion categories",
    )
    job.add_argument(
        "--preserve-foreground-lab-mean",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    job.add_argument(
        "--strict-known-counts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    job.add_argument(
        "--strict-full-coverage",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    add_field_args(job)

    return parser

def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command == "run":
        if args.batch_size < 1 or args.max_saved_anchors_per_sample < 0:
            parser.error("batch/save counts are invalid")
        if args.crop_output_size != 224:
            parser.error("LIQE local crops are frozen at --crop-output-size 224")
        if args.crop_min_side < 1 or args.crop_context_scale < 1.0:
            parser.error("crop size/scale is invalid")
        if args.crop_max_side < 0:
            parser.error("--crop-max-side must be >=0")
        if args.min_visible_points < 1:
            parser.error("--min-visible-points must be >=1")
        if not 0.0 <= args.min_crop_foreground_ratio <= 1.0:
            parser.error("foreground ratio must be in [0,1]")
        if args.min_views_per_anchor not in range(1, 7):
            parser.error("--min-views-per-anchor must be in 1..6")
        if args.min_valid_anchors not in range(1, 65):
            parser.error("--min-valid-anchors must be in 1..64")
        if args.color_lambda < 0:
            parser.error("--color-lambda must be >=0")
        if args.k_standard < 2 or args.k_strong < args.k_standard:
            parser.error("require 2 <= k-standard <= k-strong")
        if args.gpu_knn_query_chunk_size < 1 or args.gpu_filter_chunk_size < 1:
            parser.error("GPU chunk sizes must be >=1")
        if args.knn_verify_queries < 0:
            parser.error("--knn-verify-queries must be >=0")
        parse_artifact_classes(args.artifact_classes)


# ---- Driver: CLI entry ----
SCRIPT_DIR = Path(__file__).resolve().parent

def main() -> None:
    ap = argparse.ArgumentParser(description="CCRD step4: color score (single cloud)")
    ap.add_argument("--pd", type=Path, required=True, help="input Pd (.ply with colors)")
    ap.add_argument("--membership", type=Path, required=True,
                    help="step3 patch_membership.npz")
    ap.add_argument("--views-dir", type=Path, required=True,
                    help="directory with px..nz.png and id_maps/ (step2 sample directory)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="ccrd", help="used only for manifest naming; default ccrd")
    ap.add_argument("--sample-id", default=None, help="defaults to the Pd file name without extension")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="overwrite existing e38 artifacts")
    args = ap.parse_args()

    pd_path = args.pd.resolve()
    membership = args.membership.resolve()
    views_dir = args.views_dir.resolve()
    out_dir = args.out_dir.resolve()
    sample_id = args.sample_id or pd_path.stem
    dataset = args.dataset

    for tag, p in (("Pd", pd_path), ("patch_membership", membership)):
        if not p.is_file():
            raise SystemExit(f"FATAL: {tag} not found: {p}")
    if not views_dir.is_dir():
        raise SystemExit(f"FATAL: views directory not found: {views_dir}")

    weight = SCRIPT_DIR / "weights" / "liqe_mix.pt"
    if not weight.is_file():
        raise SystemExit(f"FATAL: LIQE weight missing: {weight}")

    precheck_pd(pd_path)

    samples_csv = out_dir / "samples" / f"{dataset}_samples.csv"
    views_csv = out_dir / "samples" / f"{dataset}_views.csv"
    write_manifests(samples_csv, views_csv, dataset, sample_id,
                    pd_path, membership, views_dir)
    print(f"[step4] manifests: {samples_csv.name} (1 row) + {views_csv.name} (6 rows),"
          f" MOS=0.0 (not used for scoring)", flush=True)

    argv = [
        "run",
        "--samples-csv", str(samples_csv),
        "--views-csv", str(views_csv),
        "--project-root", str(SCRIPT_DIR),
        "--datasets", dataset,
        "--weight-path", str(weight),
        "--output-dir", str(out_dir),
        "--cache-dir", str(out_dir / "field_cache"),
        "--score-cache-dir", str(out_dir / "score_cache"),
        "--device", args.device,
        "--knn-backend", "scipy",
        "--batch-size", str(args.batch_size),
        "--min-views-per-anchor", "1",
        "--min-valid-anchors", "1",
        "--color-lambda", "0.25",
        "--no-strict-known-counts",
        "--no-strict-full-coverage",
    ]
    if args.force:
        argv.append("--overwrite")

    parser = build_parser()
    parsed = parser.parse_args(argv)
    validate_args(parser, parsed)
    run(parsed)

    patch_csv = out_dir / "e38_patch_scores.csv"
    if not patch_csv.is_file():
        raise SystemExit(f"FATAL: e38 did not produce {patch_csv}")
    print(f"[step4] ✅ {patch_csv}", flush=True)


if __name__ == "__main__":
    main()
