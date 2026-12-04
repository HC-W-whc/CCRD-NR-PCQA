#!/usr/bin/env python3
"""our_method: Point-MAE geometry branch + LIQE colour branch, fixed fusion.

Post-processing only; no model inference.  Consumes:

1. Frozen geometry patch CSVs (Point-MAE geometric branch), providing
   d_pr_l, d_prps_l and Q_l per Point-MAE anchor.
2. Frozen E38 colour patch scores (single LIQE-mix dual-scope branch),
   providing the per-anchor colour response C_l and valid_views.

Frozen equations (defaults):

    G_l = -d_pr_l + 0.25 * d_prps_l              (geometry response)
    R_l = min(valid_views_l / 2, 1)              (colour reliability)
    F_l = 0.6 * G_l + 0.4 * R_l * C_l            (fixed fusion)
    Q_s = mean_{l=1..64}(F_l)

If a colour patch is unavailable (missing row, invalid, or non-finite C_l),
that patch falls back to its complete geometry score G_l.  Q_geometry
(mean G_l) and Q_colour_reliable (mean R_l*C_l) are emitted as controls.

Usage:

    python our_method/fuse.py run \
        --geometry-patch sjtu=../e12r_experiment_geometricbranch/patch_scores/sjtu_patch_level.csv \
        --geometry-patch wpc2=../e12r_experiment_geometricbranch/patch_scores/wpc_patch_level.csv \
        --geometry-patch icip=../e12r_experiment_geometricbranch/patch_scores/icip_patch_level.csv \
        --colour-patch-csv ../E20A_QualiCLIP_colorbranch/outputs/e38_full/e38_patch_scores.csv \
        --datasets sjtu wpc2 icip \
        --output-dir outputs
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


META_KEYS = ["dataset", "sample_id", "content", "MOS"]
SAMPLE_KEYS = ["dataset", "sample_id"]
PATCH_KEYS = ["dataset", "sample_id", "anchor_id"]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent


def fatal(message: str) -> "NoReturn":
    raise SystemExit(f"FATAL: {message}")


def normalize_dataset(value: object) -> str:
    name = str(value).strip().lower()
    return {"wpc": "wpc2", "wpc2.0": "wpc2"}.get(name, name)


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in ("dataset", "sample_id", "content"):
        if column in out:
            out[column] = out[column].astype(str).str.strip()
    if "dataset" in out:
        out["dataset"] = out["dataset"].map(normalize_dataset)
    if "MOS" in out:
        out["MOS"] = pd.to_numeric(out["MOS"], errors="raise")
    return out


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        fatal(f"{source} missing columns: {missing}")


def numeric(frame: pd.DataFrame, columns: Iterable[str], source: Path) -> None:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[list(columns)].to_numpy(dtype=np.float64)).all():
        fatal(f"{source} contains NaN or Inf in numeric columns: {list(columns)}")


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


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 2 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, np.nan
    result = spearmanr(pair["x"], pair["y"])
    return float(result.statistic), float(result.pvalue)


def eta_squared_content(frame: pd.DataFrame, score: str) -> float:
    clean = frame.dropna(subset=[score, "content"]).copy()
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


def parse_geometry_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        fatal(f"--geometry-patch must be DATASET=CSV, got: {spec}")
    dataset, filename = spec.split("=", 1)
    dataset = normalize_dataset(dataset)
    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        fatal(f"geometry CSV does not exist: {path}")
    return dataset, path


def choose_anchor_column(frame: pd.DataFrame, source: Path) -> str:
    found = [c for c in ("anchor_id", "patch_id", "patch_idx") if c in frame]
    if len(found) != 1:
        fatal(
            f"{source} must contain exactly one of anchor_id/patch_id/patch_idx; "
            f"found {found}"
        )
    return found[0]


def load_geometry(
    specs: Sequence[str],
    datasets: set[str],
    geometry_lambda: float,
    tolerance: float,
) -> tuple[pd.DataFrame, dict[str, str], float]:
    parts: list[pd.DataFrame] = []
    sources: dict[str, str] = {}
    max_error = 0.0

    for spec in specs:
        dataset, path = parse_geometry_spec(spec)
        if dataset not in datasets:
            continue
        if dataset in sources:
            fatal(f"duplicate geometry specification for dataset={dataset}")

        frame = normalize_frame(pd.read_csv(path, dtype={"sample_id": str}))
        anchor_col = choose_anchor_column(frame, path)
        require_columns(
            frame,
            ["sample_id", "content", "MOS", anchor_col, "d_pr_l", "d_prps_l", "Q_l"],
            path,
        )
        frame = frame.rename(
            columns={anchor_col: "anchor_id", "d_prps_l": "d_rs_l", "Q_l": "G_l"}
        )
        frame["dataset"] = dataset
        numeric(frame, ["MOS", "anchor_id", "d_pr_l", "d_rs_l", "G_l"], path)
        frame["anchor_id"] = frame["anchor_id"].astype(np.int64)

        if (frame[["d_pr_l", "d_rs_l"]] < 0).any(axis=None):
            fatal(f"{path} contains negative geometry distances")
        expected = -frame["d_pr_l"] + geometry_lambda * frame["d_rs_l"]
        error = np.abs(frame["G_l"] - expected)
        source_max = float(error.max())
        max_error = max(max_error, source_max)
        if source_max > tolerance:
            bad = frame.loc[
                error > tolerance,
                ["sample_id", "anchor_id", "d_pr_l", "d_rs_l", "G_l"],
            ].head(10).copy()
            bad["expected_G_l"] = expected.loc[bad.index]
            bad["abs_error"] = error.loc[bad.index]
            fatal(
                f"{path}: Q_l does not match -d_pr_l + {geometry_lambda}*d_prps_l; "
                f"max error={source_max:.3e}\n{bad.to_string(index=False)}"
            )

        parts.append(frame[META_KEYS + ["anchor_id", "d_pr_l", "d_rs_l", "G_l"]])
        sources[dataset] = str(path)

    missing = sorted(datasets - set(sources))
    if missing:
        fatal(f"missing geometry CSVs for datasets: {missing}")
    geometry = pd.concat(parts, ignore_index=True)

    if geometry.duplicated(PATCH_KEYS).any():
        fatal("geometry inputs contain duplicate dataset/sample_id/anchor_id keys")
    counts = geometry.groupby(SAMPLE_KEYS)["anchor_id"].agg(["size", "nunique", "min", "max"])
    malformed = counts[
        (counts["size"] != 64)
        | (counts["nunique"] != 64)
        | (counts["min"] != 0)
        | (counts["max"] != 63)
    ]
    if not malformed.empty:
        fatal(
            "each geometry sample must contain anchor_id 0..63 exactly once:\n"
            + malformed.head(20).to_string()
        )
    return geometry, sources, max_error


def load_colour_patch(path: Path, datasets: set[str], score_col: str) -> pd.DataFrame:
    frame = normalize_frame(pd.read_csv(path, dtype={"sample_id": str}))
    require_columns(
        frame,
        META_KEYS + ["anchor_id", "valid_views", "valid", score_col],
        path,
    )
    frame = frame[frame["dataset"].isin(datasets)].copy()
    numeric(frame, ["MOS", "anchor_id", "valid_views", "valid"], path)
    frame[score_col] = pd.to_numeric(frame[score_col], errors="coerce")
    frame["anchor_id"] = frame["anchor_id"].astype(np.int64)
    frame["valid"] = frame["valid"].astype(np.int64)
    if frame.duplicated(PATCH_KEYS).any():
        fatal(f"{path} contains duplicate dataset/sample_id/anchor_id keys")
    return frame[META_KEYS + ["anchor_id", "valid_views", "valid", score_col]].rename(
        columns={score_col: "C_l"}
    )


def assert_metadata_consistency(frame: pd.DataFrame) -> None:
    for column in ("content", "MOS"):
        left = frame[f"{column}_geometry"]
        right = frame[f"{column}_colour"]
        if column == "MOS":
            bad = ~np.isclose(left, right, rtol=0, atol=1e-10)
        else:
            bad = left.astype(str) != right.astype(str)
        if bad.any():
            show = frame.loc[bad, PATCH_KEYS + [f"{column}_geometry", f"{column}_colour"]]
            fatal(f"metadata mismatch between geometry and colour:\n{show.head(20).to_string(index=False)}")


def evaluate(
    samples: pd.DataFrame,
    score_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset_rows: list[dict] = []
    content_rows: list[dict] = []
    wpc_rows: list[dict] = []
    wpc_pattern = re.compile(r"^(.+)_geo_(\d+)_col_(\d+)$")

    for score in score_columns:
        for dataset, data in samples.groupby("dataset", sort=False):
            rho, p_value = safe_spearman(data[score], data["MOS"])
            within: list[float] = []
            for content, group in data.groupby("content", sort=False):
                crho, cp = safe_spearman(group[score], group["MOS"])
                content_rows.append(
                    {
                        "dataset": dataset,
                        "content": content,
                        "score": score,
                        "samples": len(group),
                        "srcc": crho,
                        "p_value": cp,
                    }
                )
                if np.isfinite(crho):
                    within.append(crho)
            array = np.asarray(within, dtype=np.float64)
            dataset_rows.append(
                {
                    "dataset": dataset,
                    "score": score,
                    "samples": len(data),
                    "global_srcc": rho,
                    "global_p_value": p_value,
                    "mean_within_srcc": float(array.mean()) if len(array) else np.nan,
                    "median_within_srcc_diagnostic": float(np.median(array)) if len(array) else np.nan,
                    "gap": float(array.mean()) - rho if len(array) and np.isfinite(rho) else np.nan,
                    "positive_contents": int((array > 0).sum()),
                    "negative_contents": int((array < 0).sum()),
                    "zero_contents": int((array == 0).sum()),
                    "nan_contents": int(data["content"].nunique() - len(array)),
                    "eta2_content": eta_squared_content(data, score),
                }
            )

            if dataset == "wpc2":
                parsed = data["sample_id"].str.extract(wpc_pattern)
                if parsed.notna().all(axis=1).all():
                    wpc = data.copy()
                    wpc["geo_qp"] = pd.to_numeric(parsed[1], errors="raise").astype(int)
                    wpc["col_qp"] = pd.to_numeric(parsed[2], errors="raise").astype(int)
                    for (content, geo_qp), group in wpc.groupby(["content", "geo_qp"], sort=False):
                        wrho, wp = safe_spearman(group[score], group["MOS"])
                        wpc_rows.append(
                            {
                                "dataset": "wpc2",
                                "content": content,
                                "geo_qp": int(geo_qp),
                                "score": score,
                                "samples": len(group),
                                "srcc": wrho,
                                "p_value": wp,
                            }
                        )

    return pd.DataFrame(dataset_rows), pd.DataFrame(content_rows), pd.DataFrame(wpc_rows)


def run(args: argparse.Namespace) -> None:
    datasets = {normalize_dataset(value) for value in args.datasets}
    if abs(args.geometry_weight + args.colour_weight - 1.0) > 1e-12:
        fatal("geometry weight and colour weight must sum to 1")
    if args.geometry_weight < 0 or args.colour_weight < 0:
        fatal("fusion weights must be non-negative")
    if args.reliability_views <= 0:
        fatal("--reliability-views must be positive")

    colour_path = Path(args.colour_patch_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not colour_path.is_file():
        fatal(f"colour patch CSV does not exist: {colour_path}")

    geometry, geometry_sources, geometry_max_error = load_geometry(
        args.geometry_patch,
        datasets,
        args.geometry_lambda,
        args.geometry_check_tolerance,
    )
    colour = load_colour_patch(colour_path, datasets, args.colour_score_col)

    merged = geometry.merge(
        colour,
        on=PATCH_KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_geometry", "_colour"),
        indicator="colour_merge",
    )
    both = merged["colour_merge"].eq("both")
    if both.any():
        assert_metadata_consistency(merged.loc[both])

    merged["content"] = merged["content_geometry"]
    merged["MOS"] = merged["MOS_geometry"]
    merged["colour_available"] = (
        merged["colour_merge"].eq("both")
        & merged["valid"].fillna(0).eq(1)
        & np.isfinite(merged["C_l"])
    )
    merged["R_l"] = np.minimum(
        merged["valid_views"].fillna(0).astype(float) / args.reliability_views,
        1.0,
    )
    merged["colour_term"] = merged["R_l"] * merged["C_l"]
    merged["F_l"] = (
        args.geometry_weight * merged["G_l"]
        + args.colour_weight * merged["colour_term"]
    )
    # Frozen fallback: incomplete colour must never delete a complete geometry patch.
    unavailable = ~merged["colour_available"]
    merged.loc[unavailable, "F_l"] = merged.loc[unavailable, "G_l"]

    # colour_term stays NaN where colour is unavailable by construction;
    # only the scores that feed the final Q must be finite everywhere.
    if not np.isfinite(
        merged[["G_l", "F_l"]].to_numpy(dtype=np.float64)
    ).all():
        fatal("non-finite final patch score after fusion")

    patch_columns = [
        "dataset",
        "sample_id",
        "content",
        "MOS",
        "anchor_id",
        "d_pr_l",
        "d_rs_l",
        "G_l",
        "valid_views",
        "colour_available",
        "C_l",
        "R_l",
        "colour_term",
        "F_l",
    ]
    patch_scores = merged[patch_columns].sort_values(PATCH_KEYS).reset_index(drop=True)

    sample_scores = (
        patch_scores.groupby(META_KEYS, as_index=False)
        .agg(
            Q_our_method=("F_l", "mean"),
            Q_geometry=("G_l", "mean"),
            Q_colour_reliable=("colour_term", "mean"),
            valid_colour_patches=("colour_available", "sum"),
            mean_R_l=("R_l", "mean"),
            anchors=("anchor_id", "size"),
        )
        .sort_values(SAMPLE_KEYS)
        .reset_index(drop=True)
    )
    malformed_samples = sample_scores[sample_scores["anchors"] != 64]
    if not malformed_samples.empty:
        fatal("sample aggregation failed the 64-anchor check")

    score_columns = ["Q_our_method", "Q_geometry", "Q_colour_reliable"]
    dataset_metrics, content_metrics, wpc_coloronly = evaluate(sample_scores, score_columns)

    diagnostic_rows: list[dict] = []
    for dataset, group in sample_scores.groupby("dataset", sort=True):
        source_patch = patch_scores[patch_scores["dataset"].eq(dataset)]
        diagnostic_rows.append(
            {
                "dataset": dataset,
                "samples": len(group),
                "patches": len(source_patch),
                "colour_available_patches": int(source_patch["colour_available"].sum()),
                "colour_missing_patches": int((~source_patch["colour_available"]).sum()),
                "mean_R_l": source_patch["R_l"].mean(),
                "geometry_formula_max_abs_error": geometry_max_error,
            }
        )
    diagnostics = pd.DataFrame(diagnostic_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "patch_scores": output_dir / "our_method_patch_scores.csv",
        "sample_scores": output_dir / "our_method_sample_scores.csv",
        "dataset_metrics": output_dir / "our_method_dataset_metrics.csv",
        "content_metrics": output_dir / "our_method_content_metrics.csv",
        "wpc_coloronly": output_dir / "our_method_wpc_coloronly.csv",
        "diagnostics": output_dir / "our_method_diagnostics.csv",
        "config": output_dir / "our_method_config.json",
    }
    atomic_csv(patch_scores, paths["patch_scores"])
    atomic_csv(sample_scores, paths["sample_scores"])
    atomic_csv(dataset_metrics, paths["dataset_metrics"])
    atomic_csv(content_metrics, paths["content_metrics"])
    atomic_csv(wpc_coloronly, paths["wpc_coloronly"])
    atomic_csv(diagnostics, paths["diagnostics"])
    atomic_json(
        {
            "method": "our_method: Point-MAE geometry + single-LIQE colour, fixed fusion",
            "equations": {
                "geometry": f"G_l = -d_pr_l + {args.geometry_lambda} * d_prps_l",
                "reliability": f"R_l = min(valid_views / {args.reliability_views}, 1)",
                "fusion": f"F_l = {args.geometry_weight}*G_l + {args.colour_weight}*R_l*C_l",
                "sample_pooling": "Q = mean of exactly 64 patch scores",
            },
            "datasets": sorted(datasets),
            "colour_patch_csv": str(colour_path),
            "colour_score_col": args.colour_score_col,
            "geometry_sources": geometry_sources,
            "geometry_lambda": args.geometry_lambda,
            "geometry_check_tolerance": args.geometry_check_tolerance,
            "geometry_weight": args.geometry_weight,
            "colour_weight": args.colour_weight,
            "reliability_views": args.reliability_views,
            "missing_colour_fallback": "G_l",
            "target_mos_used_for_weights": False,
            "target_mos_used_for_reporting_only": True,
        },
        paths["config"],
    )

    print("\nour_method metrics (fixed "
          f"{args.geometry_weight:g}/{args.colour_weight:g} fusion):")
    print(
        dataset_metrics[
            [
                "dataset",
                "score",
                "samples",
                "global_srcc",
                "mean_within_srcc",
                "gap",
                "eta2_content",
            ]
        ].to_string(index=False)
    )
    print("\nFusion diagnostics:")
    print(
        diagnostics[
            [
                "dataset",
                "samples",
                "colour_available_patches",
                "colour_missing_patches",
                "mean_R_l",
            ]
        ].to_string(index=False)
    )
    print("\nOutputs:")
    for name, path in paths.items():
        print(f"  {name:16s}: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="our_method fixed Point-MAE geometry / LIQE colour fusion"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    job = subparsers.add_parser("run", help="run our_method post-processing and evaluation")
    job.add_argument(
        "--geometry-patch",
        action="append",
        required=True,
        metavar="DATASET=CSV",
        help="repeat once per dataset",
    )
    job.add_argument("--datasets", nargs="+", default=["sjtu", "wpc2", "icip"])
    job.add_argument(
        "--colour-patch-csv",
        default=str(SCRIPT_DIR / "inputs_colour/e38_patch_scores.csv"),
    )
    job.add_argument("--colour-score-col", default="C_local_quality")
    job.add_argument("--output-dir", default=str(SCRIPT_DIR / "outputs"))
    job.add_argument("--geometry-lambda", type=float, default=0.25)
    job.add_argument("--geometry-check-tolerance", type=float, default=2e-8)
    job.add_argument("--geometry-weight", type=float, default=0.6)
    job.add_argument("--colour-weight", type=float, default=0.4)
    job.add_argument("--reliability-views", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        run(args)
    else:
        fatal(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
