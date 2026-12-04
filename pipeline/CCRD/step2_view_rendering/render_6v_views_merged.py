#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified six-view projection for SJTU / ICIP / WPC2.0.

It outputs:

1. six orthographic projection PNGs;
2. a pixel-to-point index map exactly aligned with the cropped PNGs;
3. point_index[y, x] in each NPZ is the index into the original point array;
4. background and hole-filled pixels are recorded as -1.

Output layout:

    {output_root}/{dataset}_6v_views/{sample_id}/{view}.png
    {output_root}/{dataset}_6v_views/{sample_id}/id_maps/{view}.npz

where view is normally:

    px, nx, py, ny, pz, nz

Point-MAE patch experiments must use:

    --target pd
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import multiprocessing as mp
import sys
import types
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent

# Loaded dynamically from the projection backend run.py.
IMG_SIZE = None
MARGIN = None
VIEWS_6 = None
fill_internal_small_holes = None
load_icip = None
load_sjtu = None
load_wpc = None
read_ply_with_color = None
render_view = None
view_name = None
RUN_PY_PATH = None


WPC_LEGACY_8 = {
    "bag",
    "ping-pong_bat",
    "stone",
    "biscuits",
    "mushroom",
    "pumpkin",
    "tool_box",
    "house",
}


# Read-only configuration used by worker processes.
_CFG: Dict[str, object] = {}


def load_projection_backend(run_dir_arg: Path | None) -> Path:
    """Locate and load the projection backend run.py."""
    global IMG_SIZE
    global MARGIN
    global VIEWS_6
    global fill_internal_small_holes
    global load_icip
    global load_sjtu
    global load_wpc
    global read_ply_with_color
    global render_view
    global view_name
    global RUN_PY_PATH

    candidates: List[Path] = []

    if run_dir_arg is not None:
        run_dir = run_dir_arg.expanduser()

        if not run_dir.is_absolute():
            run_dir = (Path.cwd() / run_dir).resolve()

        candidates.append(run_dir)

    else:
        candidates.extend(
            [
                SCRIPT_DIR,
                SCRIPT_DIR.parent / "e18_experiment",
                Path.cwd(),
                Path.cwd() / "e18_experiment",
                Path.cwd().parent / "e18_experiment",
            ]
        )

    unique_candidates: List[Path] = []
    seen = set()

    for candidate in candidates:
        candidate = candidate.resolve()

        if candidate not in seen:
            unique_candidates.append(candidate)
            seen.add(candidate)

    run_path = next(
        (
            directory / "run.py"
            for directory in unique_candidates
            if (directory / "run.py").is_file()
        ),
        None,
    )

    if run_path is None:
        checked = "\n".join(
            f"  {directory / 'run.py'}"
            for directory in unique_candidates
        )

        raise SystemExit(
            "FATAL: projection backend run.py not found.\n"
            f"Checked:\n{checked}\n\n"
            "Use:\n"
            "  --run-dir <directory containing run.py>"
        )

    # run.py may import other Python files from its directory.
    run_dir_text = str(run_path.parent)

    if run_dir_text not in sys.path:
        sys.path.insert(0, run_dir_text)

    spec = importlib.util.spec_from_file_location(
        "e18_projection_run",
        run_path,
    )

    if spec is None or spec.loader is None:
        raise SystemExit(
            f"FATAL: cannot load {run_path}"
        )

    # run.py may import piq.brisque.
    # This program only uses projection functions and never calls BRISQUE, so a stub is safe.
    piq_stubbed = False

    try:
        importlib.import_module("piq")

    except ModuleNotFoundError as exc:
        if exc.name != "piq":
            raise

        piq_stub = types.ModuleType("piq")

        def unavailable_brisque(*_args, **_kwargs):
            raise RuntimeError(
                "projection-only mode: PIQ/BRISQUE is unavailable"
            )

        piq_stub.brisque = unavailable_brisque
        sys.modules["piq"] = piq_stub
        piq_stubbed = True

    module = importlib.util.module_from_spec(spec)

    try:
        spec.loader.exec_module(module)

    finally:
        if piq_stubbed:
            sys.modules.pop("piq", None)

    if piq_stubbed:
        print(
            "projection backend: PIQ is not installed in this environment; "
            "BRISQUE is disabled because this program only projects.",
            file=sys.stderr,
            flush=True,
        )

    required = [
        "IMG_SIZE",
        "MARGIN",
        "VIEWS_6",
        "fill_internal_small_holes",
        "load_icip",
        "load_sjtu",
        "load_wpc",
        "read_ply_with_color",
        "render_view",
        "view_name",
    ]

    missing = [
        name
        for name in required
        if not hasattr(module, name)
    ]

    if missing:
        raise SystemExit(
            f"FATAL: {run_path} is missing required objects: {missing}"
        )

    IMG_SIZE = module.IMG_SIZE
    MARGIN = module.MARGIN
    VIEWS_6 = module.VIEWS_6
    fill_internal_small_holes = module.fill_internal_small_holes
    load_icip = module.load_icip
    load_sjtu = module.load_sjtu
    load_wpc = module.load_wpc
    read_ply_with_color = module.read_ply_with_color
    render_view = module.render_view
    view_name = module.view_name
    RUN_PY_PATH = run_path

    return run_path


def six_view_names() -> List[str]:
    """Return the six view names."""
    return [
        view_name(i, len(VIEWS_6))
        for i in range(len(VIEWS_6))
    ]


def expected_paths(
    sample_dir: Path,
) -> Tuple[List[Path], List[Path]]:
    """Return the six PNGs and six NPZs expected for one sample."""
    names = six_view_names()

    pngs = [
        sample_dir / f"{name}.png"
        for name in names
    ]

    idmaps = [
        sample_dir / "id_maps" / f"{name}.npz"
        for name in names
    ]

    return pngs, idmaps


def sample_complete(sample_dir: Path) -> bool:
    """Check that one sample has all six images and six ID maps."""
    if bool(_CFG["overwrite_png"]):
        return False

    if bool(_CFG["overwrite_idmaps"]):
        return False

    pngs, idmaps = expected_paths(sample_dir)

    return (
        all(path.is_file() for path in pngs)
        and all(path.is_file() for path in idmaps)
    )


def save_id_map(
    path: Path,
    point_index: np.ndarray,
    point_count: int,
    crop_xyxy: Sequence[int],
    view_id: int,
) -> None:
    """Save the pixel-to-point index map aligned with the projected image."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp_path = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        tmp_path,
        point_index=np.asarray(
            point_index,
            dtype=np.int32,
        ),
        point_count=np.asarray(
            point_count,
            dtype=np.int64,
        ),
        crop_xyxy=np.asarray(
            crop_xyxy,
            dtype=np.int32,
        ),
        view_id=np.asarray(
            view_id,
            dtype=np.int16,
        ),
    )

    tmp_path.replace(path)


def make_cropped_id_map(
    id_img: np.ndarray,
    crop_mask: np.ndarray,
    crop_xyxy: Sequence[int],
    point_count: int,
) -> np.ndarray:
    """Crop the ID map and validate its indices."""
    x0, y0, x1, y1 = map(
        int,
        crop_xyxy,
    )

    id_img = np.asarray(id_img)

    if id_img.shape != (IMG_SIZE, IMG_SIZE):
        raise ValueError(
            f"id_img size is {id_img.shape}, "
            f"but expected {(IMG_SIZE, IMG_SIZE)}"
        )

    source = np.asarray(
        id_img[y0:y1, x0:x1],
        dtype=np.int64,
    )

    if source.shape != crop_mask.shape:
        raise ValueError(
            "cropped ID map and foreground mask sizes differ: "
            f"{source.shape} vs {crop_mask.shape}"
        )

    foreground_values = source[crop_mask]

    if foreground_values.size:
        value_min = int(
            foreground_values.min()
        )

        value_max = int(
            foreground_values.max()
        )

        if value_min < 0 or value_max >= point_count:
            raise ValueError(
                "invalid foreground point indices: "
                f"[{value_min}, {value_max}]，"
                f"point_count={point_count}"
            )

    # Background and hole-filled pixels have no real point, so keep -1.
    cropped = np.full(
        crop_mask.shape,
        -1,
        dtype=np.int32,
    )

    cropped[crop_mask] = foreground_values.astype(
        np.int32,
        copy=False,
    )

    return cropped


def crop_bounds(
    fg_mask: np.ndarray,
) -> Tuple[int, int, int, int]:
    """Compute the crop box from the foreground and the frozen margin."""
    ys, xs = np.where(fg_mask)

    if len(xs) == 0:
        raise ValueError(
            "foreground mask is empty"
        )

    xmin = int(xs.min())
    xmax = int(xs.max())
    ymin = int(ys.min())
    ymax = int(ys.max())

    box_width = xmax - xmin + 1
    box_height = ymax - ymin + 1

    margin_x = int(box_width * MARGIN)
    margin_y = int(box_height * MARGIN)

    x0 = max(
        0,
        xmin - margin_x,
    )

    y0 = max(
        0,
        ymin - margin_y,
    )

    x1 = min(
        IMG_SIZE,
        xmax + margin_x + 1,
    )

    y1 = min(
        IMG_SIZE,
        ymax + margin_y + 1,
    )

    return x0, y0, x1, y1


def save_or_verify_png(
    path: Path,
    crop: np.ndarray,
) -> str:
    """Save a PNG; existing frozen projections are not overwritten by default."""
    expected_size = (
        int(crop.shape[1]),
        int(crop.shape[0]),
    )

    if (
        path.is_file()
        and not bool(_CFG["overwrite_png"])
    ):
        with Image.open(path) as existing:
            if existing.size != expected_size:
                raise ValueError(
                    f"existing PNG size is {existing.size}, "
                    f"new cropped size is {expected_size}: {path}"
                )

        return "preserved"

    Image.fromarray(crop).save(path)

    return "written"


def point_path_for_sample(sample: dict) -> str:
    """Resolve absolute and relative paths for Pd or Pr."""
    key = (
        "pd_path"
        if _CFG["target"] == "pd"
        else "pr_path"
    )

    if key not in sample or not str(sample[key]).strip():
        raise KeyError(
            f"sample has no {key}: "
            f"{sample.get('sample_id', '<unknown>')}"
        )

    raw_path = Path(
        str(sample[key])
    ).expanduser()

    # Case 1: run.py returned an absolute path.
    if raw_path.is_absolute():
        if raw_path.is_file():
            return str(raw_path.resolve())

        raise FileNotFoundError(
            f"absolute point-cloud path does not exist: {raw_path}"
        )

    # Case 2: the user specified a dataset parent via --data-root.
    bases: List[Path] = [
        Path(path)
        for path in _CFG.get(
            "data_roots",
            [],
        )
    ]

    # Case 3: search upward from the location of run.py.
    #
    # For example, run.py is at:
    # <some path>/e18_experiment/run.py
    #
    # SJTU may be at:
    # <some path>/SJTU
    if RUN_PY_PATH is not None:
        run_dir = Path(
            RUN_PY_PATH
        ).resolve().parent

        bases.extend(
            [
                run_dir,
                run_dir.parent,
                run_dir.parent.parent,
            ]
        )

    # Case 4: search upward from the current and program directories.
    current_dir = Path.cwd().resolve()
    script_dir = SCRIPT_DIR.resolve()

    bases.extend(
        [
            current_dir,
            current_dir.parent,
            current_dir.parent.parent,
            script_dir,
            script_dir.parent,
            script_dir.parent.parent,
        ]
    )

    seen = set()
    checked_paths: List[Path] = []

    for base in bases:
        base = base.expanduser().resolve()

        if base in seen:
            continue

        seen.add(base)

        candidate = (
            base / raw_path
        ).resolve()

        checked_paths.append(candidate)

        if candidate.is_file():
            print(
                f"resolved point-cloud path: {candidate}",
                flush=True,
            )

            return str(candidate)

    checked_text = "\n".join(
        f"  {path}"
        for path in checked_paths
    )

    raise FileNotFoundError(
        f"relative point-cloud path not found: {raw_path}\n"
        f"Checked:\n{checked_text}\n\n"
        "If SJTU lives elsewhere, use:\n"
        "  --data-root <parent directory containing the SJTU folder>"
    )


def process_one(sample: dict) -> tuple:
    """Process six projections and six ID maps for one sample."""
    sample_id = str(
        sample["sample_id"]
    )

    suffix = (
        ""
        if _CFG["target"] == "pd"
        else "_pr"
    )

    output_root = Path(
        str(_CFG["output_root"])
    )

    sample_dir = (
        output_root
        / f"{_CFG['dataset']}_6v_views{suffix}"
        / sample_id
    )

    if sample_complete(sample_dir):
        return "skip", sample_id

    try:
        point_path = point_path_for_sample(
            sample
        )

        points, rgb = read_ply_with_color(
            point_path
        )

        if rgb is None:
            return (
                "no_color",
                sample_id,
                point_path,
            )

    except Exception as exc:
        return (
            "failed",
            sample_id,
            f"read: {exc!r}",
        )

    sample_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    sizes: List[Tuple[int, int]] = []

    png_written = 0
    png_preserved = 0
    idmaps_written = 0

    sparse_views: List[str] = []

    try:
        for view_id, view_direction in enumerate(VIEWS_6):
            name = view_name(
                view_id,
                len(VIEWS_6),
            )

            rgb_img, depth_img, id_img = render_view(
                points,
                rgb,
                view_direction,
            )

            depth_img = np.asarray(
                depth_img
            )

            fg_mask = (
                depth_img > -np.inf
            )

            fg_ratio = float(
                fg_mask.mean()
            )

            if fg_ratio < float(
                _CFG["fg_threshold"]
            ):
                sparse_views.append(
                    f"{name}:{fg_ratio:.6f}"
                )

                continue

            x0, y0, x1, y1 = crop_bounds(
                fg_mask
            )

            crop = np.asarray(
                rgb_img[y0:y1, x0:x1]
            ).copy()

            crop_mask = fg_mask[
                y0:y1,
                x0:x1,
            ]

            cropped_ids = make_cropped_id_map(
                id_img=id_img,
                crop_mask=crop_mask,
                crop_xyxy=(
                    x0,
                    y0,
                    x1,
                    y1,
                ),
                point_count=len(points),
            )

            # Only modify the RGB projection.
            # Hole-filled pixels stay -1 in the ID map.
            if crop_mask.mean() < 1.0:
                crop, _, _ = fill_internal_small_holes(
                    crop,
                    crop_mask,
                )

            png_path = (
                sample_dir
                / f"{name}.png"
            )

            png_state = save_or_verify_png(
                png_path,
                crop,
            )

            png_written += int(
                png_state == "written"
            )

            png_preserved += int(
                png_state == "preserved"
            )

            idmap_path = (
                sample_dir
                / "id_maps"
                / f"{name}.npz"
            )

            if (
                bool(_CFG["overwrite_idmaps"])
                or not idmap_path.is_file()
                or png_state == "written"
            ):
                save_id_map(
                    path=idmap_path,
                    point_index=cropped_ids,
                    point_count=len(points),
                    crop_xyxy=(
                        x0,
                        y0,
                        x1,
                        y1,
                    ),
                    view_id=view_id,
                )

                idmaps_written += 1

            sizes.append(
                (
                    int(crop.shape[1]),
                    int(crop.shape[0]),
                )
            )

    except Exception as exc:
        return (
            "failed",
            sample_id,
            f"render: {exc!r}",
        )

    if (
        sparse_views
        or len(sizes) != len(VIEWS_6)
    ):
        return (
            "incomplete",
            sample_id,
            len(sizes),
            ";".join(sparse_views),
        )

    return (
        "ok",
        sample_id,
        sizes,
        png_written,
        png_preserved,
        idmaps_written,
    )


def load_pairs(
    args: argparse.Namespace,
) -> List[dict]:
    """Load sample information for the requested dataset."""
    if args.target == "pr":
        try:
            import pandas as pd

        except ImportError:
            raise SystemExit(
                "FATAL: --target pr requires pandas"
            )

        pairs_dir = args.pr_pairs_dir

        if not pairs_dir.is_absolute():
            pairs_dir = (
                SCRIPT_DIR / pairs_dir
            ).resolve()

        pairs_path = (
            pairs_dir
            / f"pairs_{args.dataset}.csv"
        )

        if not pairs_path.is_file():
            raise SystemExit(
                f"FATAL: Pr pairs CSV not found: {pairs_path}"
            )

        pairs = pd.read_csv(
            pairs_path
        ).to_dict("records")

    else:
        loader = {
            "sjtu": load_sjtu,
            "icip": load_icip,
            "wpc": load_wpc,
        }[args.dataset]

        pairs = list(loader())

    if (
        args.dataset == "wpc"
        and args.wpc_contents == "legacy8"
    ):
        pairs = [
            sample
            for sample in pairs
            if str(
                sample.get(
                    "content",
                    "",
                )
            ) in WPC_LEGACY_8
        ]

    return pairs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Unified six-view projection and pixel-to-point index export for SJTU / ICIP / WPC"
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "sjtu",
            "icip",
            "wpc",
        ],
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "directory containing the projection backend run.py"
        ),
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=[],
        help=(
            "dataset parent directory; may be given multiple times. "
            "If the relative path is SJTU/a/b.ply, "
            "pass the directory containing the SJTU folder."
        ),
    )

    parser.add_argument(
        "--target",
        default="pd",
        choices=[
            "pd",
            "pr",
        ],
        help=(
            "must be pd for Point-MAE patch experiments"
        ),
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=SCRIPT_DIR,
        help=(
            "output root for projections and ID maps"
        ),
    )

    parser.add_argument(
        "--pr-pairs-dir",
        type=Path,
        default=Path(
            "../e21a_experiment"
        ),
    )

    parser.add_argument(
        "--wpc-contents",
        choices=[
            "all",
            "legacy8",
        ],
        default="all",
        help=(
            "WPC only"
        ),
    )

    parser.add_argument(
        "--legacy-wpc-e19a",
        action="store_true",
        help=(
            "use the legacy WPC E19-A foreground threshold 0.01"
        ),
    )

    parser.add_argument(
        "--fg-threshold",
        type=float,
        default=None,
        help=(
            "foreground ratio threshold; the unified default is 0.001"
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=max(
            1,
            min(
                8,
                (mp.cpu_count() or 1) // 2,
            ),
        ),
    )

    parser.add_argument(
        "--limit-samples",
        type=int,
        default=None,
        help=(
            "process only the first N samples (for testing)"
        ),
    )

    parser.add_argument(
        "--overwrite-png",
        action="store_true",
        help=(
            "overwrite existing PNG projections"
        ),
    )

    parser.add_argument(
        "--overwrite-idmaps",
        action="store_true",
        help=(
            "regenerate existing NPZ index maps"
        ),
    )

    return parser


def main() -> None:
    global _CFG

    parser = build_parser()
    args = parser.parse_args()

    if (
        args.legacy_wpc_e19a
        and args.dataset != "wpc"
    ):
        parser.error(
            "--legacy-wpc-e19a is only valid with --dataset wpc"
        )

    if (
        args.wpc_contents != "all"
        and args.dataset != "wpc"
    ):
        parser.error(
            "--wpc-contents is only valid with --dataset wpc"
        )

    if args.workers < 1:
        parser.error(
            "--workers must be >= 1"
        )

    if (
        args.limit_samples is not None
        and args.limit_samples < 1
    ):
        parser.error(
            "--limit-samples must be >= 1"
        )

    run_py_path = load_projection_backend(
        args.run_dir
    )

    fg_threshold = args.fg_threshold

    if fg_threshold is None:
        fg_threshold = (
            0.01
            if args.legacy_wpc_e19a
            else 0.001
        )

    if not 0.0 <= fg_threshold < 1.0:
        parser.error(
            "--fg-threshold must be in [0, 1)"
        )

    output_root = args.output_root.expanduser()

    if not output_root.is_absolute():
        output_root = (
            SCRIPT_DIR / output_root
        ).resolve()

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    pairs = load_pairs(args)

    if args.limit_samples is not None:
        pairs = pairs[
            :args.limit_samples
        ]

    if not pairs:
        raise SystemExit(
            "FATAL: no samples selected"
        )

    data_roots: List[str] = []

    for data_root in args.data_root:
        data_root = data_root.expanduser()

        if not data_root.is_absolute():
            data_root = (
                Path.cwd() / data_root
            ).resolve()
        else:
            data_root = data_root.resolve()

        data_roots.append(
            str(data_root)
        )

    _CFG = {
        "dataset": args.dataset,
        "target": args.target,
        "output_root": str(output_root),
        "fg_threshold": float(fg_threshold),
        "overwrite_png": bool(
            args.overwrite_png
        ),
        "overwrite_idmaps": bool(
            args.overwrite_idmaps
        ),
        "data_roots": data_roots,
    }

    suffix = (
        ""
        if args.target == "pd"
        else "_pr"
    )

    destination = (
        output_root
        / f"{args.dataset}_6v_views{suffix}"
    )

    print(
        f"dataset={args.dataset}, "
        f"target={args.target}, "
        f"samples={len(pairs)}, "
        f"fg_threshold={fg_threshold}, "
        f"workers={args.workers}",
        flush=True,
    )

    print(
        f"projection backend: {run_py_path}",
        flush=True,
    )

    print(
        f"PNG/ID-map destination: {destination}",
        flush=True,
    )

    if data_roots:
        print(
            "explicit data roots:",
            flush=True,
        )

        for path in data_roots:
            print(
                f"  {path}",
                flush=True,
            )

    if args.target == "pr":
        print(
            "WARNING: Point-MAE membership for E24 "
            "cannot use the Pr ID map.",
            flush=True,
        )

    # Read the first cloud before starting multiprocessing.
    # So path or dependency errors are reported only once.
    preflight_path = point_path_for_sample(
        pairs[0]
    )

    try:
        preflight_points, preflight_rgb = (
            read_ply_with_color(
                preflight_path
            )
        )

        if preflight_rgb is None:
            raise RuntimeError(
                "the first point cloud has no colors"
            )

        print(
            f"preflight read OK: "
            f"{pairs[0]['sample_id']}, "
            f"points={len(preflight_points)}",
            flush=True,
        )

        del preflight_points
        del preflight_rgb

    except ModuleNotFoundError as exc:
        if exc.name == "click":
            raise SystemExit(
                "FATAL: the PLY reader requires click.\n"
                "Install it in the current environment:\n"
                "  python -m pip install 'click==8.1.7'"
            ) from exc

        raise SystemExit(
            f"FATAL: PLY reader is missing dependency: {exc.name!r}"
        ) from exc

    except Exception as exc:
        raise SystemExit(
            "FATAL: failed to pre-read the point cloud:\n"
            f"  path={preflight_path}\n"
            f"  error={exc!r}"
        ) from exc

    all_sizes: List[
        Tuple[int, int]
    ] = []

    failures: List[tuple] = []

    skipped = 0
    png_written = 0
    png_preserved = 0
    idmaps_written = 0

    with mp.Pool(
        args.workers
    ) as pool:
        iterator: Iterable[tuple] = (
            pool.imap_unordered(
                process_one,
                pairs,
            )
        )

        for result in tqdm(
            iterator,
            total=len(pairs),
            desc=args.dataset,
        ):
            status = result[0]

            if status == "ok":
                all_sizes.extend(
                    result[2]
                )

                png_written += int(
                    result[3]
                )

                png_preserved += int(
                    result[4]
                )

                idmaps_written += int(
                    result[5]
                )

            elif status == "skip":
                skipped += 1

            else:
                failures.append(result)

                print(
                    "  "
                    + " | ".join(
                        map(
                            str,
                            result,
                        )
                    ),
                    flush=True,
                )

    print(
        f"done: "
        f"skipped_samples={skipped}, "
        f"png_written={png_written}, "
        f"png_preserved={png_preserved}, "
        f"idmaps_written={idmaps_written}",
        flush=True,
    )

    if all_sizes:
        size_array = np.asarray(
            all_sizes
        )

        small = int(
            (
                (size_array[:, 0] < 224)
                | (size_array[:, 1] < 224)
            ).sum()
        )

        print(
            f"crop min={size_array.min(0)}, "
            f"max={size_array.max(0)}, "
            f"views with a dimension <224: "
            f"{small}/{len(size_array)}",
            flush=True,
        )

    if failures:
        raise SystemExit(
            f"FATAL: {len(failures)} samples failed or have incomplete views"
        )


if __name__ == "__main__":
    main()