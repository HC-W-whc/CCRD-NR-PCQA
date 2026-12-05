#!/usr/bin/env python3
"""CCRD optional evaluation: SRCC between predicted scores Q and subjective MOS.

**The only place in the package where MOS appears.** The prediction pipeline
(predict.py and steps 1-5) never reads MOS, and no parameter is fitted from
MOS. MOS is used only after scores are computed, to measure ranking quality.

Usage (any environment with pandas / numpy / scipy):
    python evaluate_srcc.py --scores-csv scores.csv
    python evaluate_srcc.py --scores-csv our_method_sample_scores.csv \
        --score-col Q_our_method --out-dir report

The input CSV must contain: dataset, sample_id, content (optional), MOS, <score column>.
  * Produced by this repo: {"dataset": ..., "sample_id": ..., "MOS": ..., "Q": ...}
  * Per-sample score tables: use the score column Q_our_method (content/MOS included).

Reporting convention: signed SRCC; fewer than 3 samples or zero variance on
either side is reported as NaN. |SRCC| is also reported for convenience.
"""
import argparse
import json
import sys
from pathlib import Path


def safe_spearman(x, y):
    """Signed SRCC; returns NaN when there are too few samples or no variance."""
    import numpy as np
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan"), int(len(x))
    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue), int(len(x))


def main() -> None:
    ap = argparse.ArgumentParser(description="CCRD: SRCC between Q and MOS (optional; the only MOS entry point)")
    ap.add_argument("--scores-csv", type=Path, required=True)
    ap.add_argument("--score-col", default=None,
                    help="auto-detects Q / Q_our_method by default")
    ap.add_argument("--dataset-col", default="dataset")
    ap.add_argument("--content-col", default="content")
    ap.add_argument("--mos-col", default="MOS")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="if given, writes srcc_report.csv / srcc_by_content.csv")
    args = ap.parse_args()

    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        raise SystemExit("FATAL: pandas / numpy / scipy required (conda activate ccrd-step5)")

    path = args.scores_csv.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"FATAL: file not found: {path}")
    frame = pd.read_csv(path)

    score_col = args.score_col
    if score_col is None:
        for cand in ("Q", "Q_our_method", "q", "pred"):
            if cand in frame.columns:
                score_col = cand
                break
        else:
            raise SystemExit(
                f"FATAL: cannot identify the score column; columns are {list(frame.columns)}; use --score-col")
    for col in (args.mos_col, score_col):
        if col not in frame.columns:
            raise SystemExit(f"FATAL: {path} is missing column {col}; columns are {list(frame.columns)}")

    mos = pd.to_numeric(frame[args.mos_col], errors="coerce")
    score = pd.to_numeric(frame[score_col], errors="coerce")
    frame = frame.assign(_mos=mos, _score=score)

    print(f"score file : {path}")
    print(f"score col  : {score_col}   MOS col: {args.mos_col}")
    print(f"samples    : {len(frame)}")
    print()

    rows, content_rows = [], []

    def report(scope: str, name: str, sub: "pd.DataFrame") -> None:
        rho, p, n = safe_spearman(sub["_score"], sub["_mos"])
        rows.append({"scope": scope, "name": name, "samples": n,
                     "srcc": rho, "abs_srcc": abs(rho) if rho == rho else float("nan"),
                     "p_value": p})
        return rho

    if args.content_col in frame.columns:
        # within-content SRCC groups contents inside each dataset
        # (SJTU and ICIP share content names such as longdress; never merge across datasets)
        group_keys = ([args.dataset_col] if args.dataset_col in frame.columns
                      else []) + [args.content_col]
        for key, group in frame.groupby(group_keys, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            rho, p, n = safe_spearman(group["_score"], group["_mos"])
            content_rows.append({
                "dataset": key[0] if len(key) > 1 else "",
                "content": key[-1], "samples": n, "srcc": rho, "p_value": p})

    def fmt(v):
        return "  nan " if v != v else f"{v:+.4f}"

    print(f"{'dataset':<16}{'samples':>6}{'SRCC':>10}{'|SRCC|':>10}{'p':>12}")
    print("-" * 54)
    if args.dataset_col in frame.columns:
        for dataset, group in frame.groupby(args.dataset_col, sort=True):
            rho = report("dataset", str(dataset), group)
            r = rows[-1]
            print(f"{str(dataset):<16}{r['samples']:>6}{fmt(rho):>10}"
                  f"{fmt(r['abs_srcc']):>10}{r['p_value']:>12.3e}")
    rho = report("global", "ALL", frame)
    r = rows[-1]
    print("-" * 54)
    print(f"{'global':<16}{r['samples']:>6}{fmt(rho):>10}"
          f"{fmt(r['abs_srcc']):>10}{r['p_value']:>12.3e}")

    valid = [c for c in content_rows if c["srcc"] == c["srcc"]]
    if valid:
        mean_within = float(np.mean([c["srcc"] for c in valid]))
        print()
        print(f"within-content mean SRCC: {mean_within:+.4f}"
              f"  (computable contents {len(valid)}/{len(content_rows)}, each with >=3 samples)")
        if rho == rho:
            print(f"gap (within-content mean - global): {mean_within - rho:+.4f}")
        rows.append({"scope": "within_content_mean", "name": "ALL",
                     "samples": sum(c["samples"] for c in valid),
                     "srcc": mean_within, "abs_srcc": abs(mean_within),
                     "p_value": float("nan")})

    if args.out_dir:
        out = args.out_dir.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "srcc_report.csv", index=False)
        if content_rows:
            pd.DataFrame(content_rows).to_csv(out / "srcc_by_content.csv", index=False)
        summary = {"scores_csv": str(path), "score_col": score_col,
                   "samples": int(len(frame)),
                   "global_srcc": rows[-2]["srcc"] if len(rows) >= 2 else rho,
                   "rows": rows}
        (out / "srcc_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
        print()
        print(f"report: {out}/srcc_report.csv")
        if content_rows:
            print(f"      {out}/srcc_by_content.csv")
        print(f"      {out}/srcc_summary.json")


if __name__ == "__main__":
    main()
