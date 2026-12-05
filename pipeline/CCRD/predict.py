#!/usr/bin/env python3
"""CCRD end-to-end entry: one colored point cloud (.ply) -> predicted score Q.

    Usage (this file imports no heavy libraries; it can run in any environment):
        python predict.py input.ply
        python predict.py input.ply --work-dir runs/foo --gpu 1 --force

Pipeline (each step runs as a subprocess in its own conda env; logs are written per step):
    step1  ccrd-step1   NKSR:  Pd -> Pr (standard reconstruction), Pr -> Ps (strong smoothing)
    step2  ccrd-step23  six orthographic views PNG + id_map
    step3  ccrd-step23  64 anchors + Point-MAE per-anchor geometry score G_l
    step4  ccrd-step4   bilateral color field + LIQE per-anchor color score C_local_quality
    step5  ccrd-step5   R_l / F_l fusion -> Q

Work directory layout:
    <work>/step1/{pr,ps}.ply
    <work>/step2/<dataset>_6v_views/<sample_id>/{px..nz}.png + id_maps/
    <work>/step3/{patch_membership.npz,patch_centers.npy,patch_geometry.csv}
    <work>/step4/{e38_*.csv,field_cache/,samples/}
    <work>/step5/{our_method_*.csv,result.json}
    <work>/logs/step{1..5}.log

MOS never participates: only the optional evaluate_srcc.py uses it, at the end, for SRCC.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

CCRD_DIR = Path(__file__).resolve().parent
VIEWS = ("px", "nx", "py", "ny", "pz", "nz")


def die(msg: str) -> "None":
    raise SystemExit(f"FATAL: {msg}")


class Step:
    def __init__(self, key, title, env, script, argv, outputs, tail_lines=40):
        self.key = key            # "1".."5"
        self.title = title
        self.env = env            # conda env name (overridable via CLI)
        self.script = script      # absolute path
        self.argv = argv          # args after the script name (absolute paths/literals)
        self.outputs = outputs    # completion markers: skip if all exist and are non-empty
        self.tail_lines = tail_lines

    @property
    def done(self) -> bool:
        return all(p.is_file() and p.stat().st_size > 0 for p in self.outputs)


def build_steps(args, work: Path, pd_path: Path) -> list:
    sid, ds = args.sample_id, args.dataset
    pr, ps = work / "step1/pr.ply", work / "step1/ps.ply"
    views_dir = work / f"step2/{ds}_6v_views/{sid}"
    membership = work / "step3/patch_membership.npz"
    geometry = work / "step3/patch_geometry.csv"
    colour = work / "step4/e38_patch_scores.csv"
    e38_outputs = [
        work / "step4" / name for name in (
            "e38_view_patch_scores.csv", "e38_patch_scores.csv",
            "e38_sample_scores.csv", "e38_diagnostics.csv",
            "e38_dataset_metrics.csv", "e38_content_metrics.csv",
            "e38_wpc_coloronly.csv", "e38_config.json")
    ]
    device = args.device

    return [
        Step(
            "1", "NKSR reconstruction (Pr + Ps)", args.env_step1,
            CCRD_DIR / "step1_nksr_reconstruction/step1_run.py",
            ["--input", str(pd_path), "--pr-out", str(pr), "--ps-out", str(ps),
             "--device", device],
            [pr, ps],
        ),
        Step(
            "2", "Six orthographic views + id_map", args.env_step2,
            CCRD_DIR / "step2_view_rendering/step2_run.py",
            ["--input", str(pd_path), "--output-root", str(work / "step2"),
             "--dataset", ds, "--sample-id", sid],
            [views_dir / f"{v}.png" for v in VIEWS]
            + [views_dir / "id_maps" / f"{v}.npz" for v in VIEWS],
        ),
        Step(
            "3", "Anchors + Point-MAE geometry score G_l", args.env_step3,
            CCRD_DIR / "step3_geometry/step3_run.py",
            ["--pd", str(pd_path), "--pr", str(pr), "--ps", str(ps),
             "--out-dir", str(work / "step3"), "--device", device],
            [membership, work / "step3/patch_centers.npy", geometry],
        ),
        Step(
            "4", "Color field + LIQE color score", args.env_step4,
            CCRD_DIR / "step4_colour/step4_run.py",
            ["--pd", str(pd_path), "--membership", str(membership),
             "--views-dir", str(views_dir), "--out-dir", str(work / "step4"),
             "--dataset", ds, "--sample-id", sid, "--device", device,
             # e38 FATALs if outputs exist; predict handles step-level skipping, so always overwrite here.
             "--force"],
            e38_outputs,
        ),
        Step(
            "5", "Fusion -> Q", args.env_step5,
            CCRD_DIR / "step5_fusion/step5_run.py",
            ["--geometry", str(geometry), "--colour", str(colour),
             "--out-dir", str(work / "step5"), "--dataset", ds,
             "--sample-id", sid],
            [work / "step5/result.json",
             work / "step5/our_method_sample_scores.csv"],
        ),
    ]


def run_step(step: Step, work: Path, gpu: str) -> float:
    log = work / f"logs/step{step.key}.log"
    cmd = ["conda", "run", "-n", step.env, "--no-capture-output",
           "--cwd", str(work), "python", str(step.script), *step.argv]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"    $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)

    started = time.time()
    with log.open("w") as fh:
        fh.write(f"# {' '.join(shlex.quote(c) for c in cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              cwd=str(work), env=env)
    elapsed = time.time() - started
    if proc.returncode != 0:
        print(f"\n----- last {step.tail_lines} lines of {log} -----", flush=True)
        lines = log.read_text(errors="replace").splitlines()
        print("\n".join(lines[-step.tail_lines:]), flush=True)
        print("------------------------------", flush=True)
        die(f"step{step.key} failed (env={step.env}, exit={proc.returncode}, log={log})")
    return elapsed


def main() -> None:
    ap = argparse.ArgumentParser(
        description="CCRD: one point cloud -> predicted score Q",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", type=Path, help="input cloud (.ply with red/green/blue)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="default: <input dir>/ccrd_runs/<sample-id>")
    ap.add_argument("--sample-id", default=None, help="defaults to the input file name without extension")
    ap.add_argument("--dataset", default="ccrd", help="used only for directory/manifest naming")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES, e.g. 0 or 1")
    ap.add_argument("--env-step1", default="ccrd-step1")
    ap.add_argument("--env-step2", default="ccrd-step23")
    ap.add_argument("--env-step3", default="ccrd-step23")
    ap.add_argument("--env-step4", default="ccrd-step4")
    ap.add_argument("--env-step5", default="ccrd-step5")
    ap.add_argument("--force", action="store_true", help="ignore existing artifacts and rerun everything")
    args = ap.parse_args()

    pd_path = args.input.expanduser().resolve()
    if not pd_path.is_file():
        die(f"input not found: {pd_path}")
    if pd_path.suffix.lower() != ".ply":
        die(f"input must be .ply (requires x/y/z + red/green/blue): {pd_path}")
    args.sample_id = args.sample_id or pd_path.stem
    work = (args.work_dir.expanduser().resolve() if args.work_dir
            else pd_path.parent / "ccrd_runs" / args.sample_id)
    (work / "logs").mkdir(parents=True, exist_ok=True)

    print(f"[CCRD] input     : {pd_path}")
    print(f"[CCRD] sample/dataset: {args.sample_id} / {args.dataset}")
    print(f"[CCRD] work dir  : {work}")
    print(f"[CCRD] envs      : s1={args.env_step1} s2={args.env_step2} "
          f"s3={args.env_step3} s4={args.env_step4} s5={args.env_step5}")
    print("[CCRD] MOS does not participate in prediction (only in optional evaluate_srcc.py)", flush=True)

    steps = build_steps(args, work, pd_path)
    total = time.time()
    for step in steps:
        if step.done and not args.force:
            print(f"[{step.key}/5] {step.title} — artifacts exist, skipping"
                  f"(use --force to rerun)", flush=True)
            continue
        print(f"[{step.key}/5] {step.title} (env={step.env}) …", flush=True)
        elapsed = run_step(step, work, args.gpu)
        if not step.done:
            missing = [str(p) for p in step.outputs
                       if not (p.is_file() and p.stat().st_size > 0)]
            die(f"step{step.key} exited 0 but outputs are missing: {missing}")
        print(f"[{step.key}/5] ✅ {elapsed:.1f}s", flush=True)

    result_path = work / "step5/result.json"
    result = json.loads(result_path.read_text())
    elapsed = time.time() - total
    print()
    print(f"================ Q = {result['Q']!r} ================")
    print(f"dataset/sample : {result['dataset']} / {result['sample_id']}")
    print(f"geometry term  : {result['Q_geometry']!r}")
    print(f"color term     : {result['Q_colour_reliable']!r}"
          f"  (valid color anchors {result['valid_colour_patches']}/64)")
    print(f"total time     : {elapsed:.1f}s")
    print(f"result file    : {result_path}")
    print("=" * (18 + len(repr(result['Q'])) + 14), flush=True)


if __name__ == "__main__":
    main()
