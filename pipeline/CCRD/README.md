# CCRD: one point cloud → one predicted score

This directory is the complete portable implementation of the pd-only quality assessment method. Given one colored point cloud, it produces a predicted score `Q`. It does not depend on any dataset CSV, does not read MOS, and does not require precomputed anchors, id maps, or field caches — all intermediates are computed at run time.

```
python predict.py your_cloud.ply
```

---

## 1. Quick start

```bash
cd pipeline/CCRD
python predict.py /path/to/cloud.ply                 # writes ccrd_runs/<name>/ next to the input
python predict.py cloud.ply --work-dir runs/a --gpu 1
python predict.py cloud.ply --force                  # ignore existing artifacts and rerun everything
```

`predict.py` uses only the Python standard library and can run in any environment (it defaults to `ccrd-step5`). It launches each step as a `conda run -n <env>` subprocess and writes per-step logs to `<work>/logs/step{1..5}.log`. On success it prints:

```
================ Q = 0.0295606905150149 ================
```

Optional evaluation (the **only** place where MOS appears; see §6):

```bash
python evaluate_srcc.py --scores-csv your_scores.csv --out-dir report
```

## 2. Input requirements

| Item | Requirement | If violated |
|---|---|---|
| Format | `.ply`; point cloud or triangle mesh | hard FATAL |
| Attributes | vertices need `x y z` + `red green blue` | step2/step4 precheck FATAL and reports the missing attribute |
| Finiteness | **no NaN/Inf coordinates** | precheck FATAL; clean the cloud first |
| Point count | ≥ 32 (KNN-32 in step3); tens of thousands recommended | step3 fails |
| Color range | PLY `red/green/blue` stored as 0–255 | color scores are distorted |

Why non-finite points are rejected instead of silently removed: the `id_map` from step2 and the `patch_membership` from step3 index arrays **after Open3D filters non-finite points**, while step4 (e24) reads the same file with `plyfile` **in original order**. The two only agree when no point is filtered out; otherwise every index is shifted and color scores are assigned to the wrong points. `step2_run.py` and `step4_run.py` both check this before running.

The input does not need normalization, centering, or denoising; orientation and scale are arbitrary (step1 normalizes by bbox internally, step3 normalizes by centroid + max radius internally).

## 3. Environment

The steps run in four conda environments (validated versions):

| Step | Example env | Python | torch | Other key packages |
|---|---|---|---|---|
| step1 NKSR | `ccrd-step1` | 3.10.20 | 2.7.0+cu128 | open3d 0.19.0, pykdtree, bundled nksr |
| step2 views | `ccrd-step23` | 3.8.20 | 1.10.2+cu113 | open3d 0.17.0 |
| step3 geometry | `ccrd-step23` | same | same | timm 0.4.5, scipy 1.10.1 |
| step4 color | `ccrd-step4` | 3.10.20 | 2.1.1+cu118 | pyiqa 0.1.16, plyfile |
| step5 fusion | `ccrd-step5` | 3.13.5 | no GPU needed | pandas 2.3.3, scipy 1.16.2 |

**The names above are examples and the defaults in `predict.py`**; override them with `--env-step1..5`. Per-step requirements are in [`../../envs/`](../../envs/); environment contents and CUDA/driver notes are in [`../../docs/ENVIRONMENT.md`](../../docs/ENVIRONMENT.md). **step2 and step3 must share the same environment** (step3 imports the same Point-MAE dependency chain).

## 4. Five steps and frozen formulas

```
step1  Pd ──NKSR──▶ Pr ──NKSR (30k subsample, depth 8)──▶ Ps
step2  Pd ──6 orthographic views──▶ {px,nx,py,ny,pz,nz}.png + id_map
step3  Pd,Pr,Ps ──shared normalization + FPS (seed 1998, 64 anchors) + KNN-32 + Point-MAE──▶ G_l
step4  six views + color field (bilateral filtering) + LIQE──▶ C_local_quality
step5  fusion ──▶ Q
```

Frozen formulas (executed unchanged in `step5_fusion/fuse.py`):

```
G_l = -d_pr_l + 0.25 * d_rs_l              d_pr_l = D_loc(P_d,l, P_r,l)
                                           d_rs_l = D_loc(P_r,l, P_s,l)
R_l = min(valid_views_l / 2, 1)            color reliability
F_l = 0.6 * G_l + 0.4 * R_l * C_l          fall back to F_l = G_l if color is missing/invalid
Q   = mean(F_1 .. F_64)
```

Key frozen parameters: NKSR `knn=64`; Pr `max_depth=11`; Ps `max_depth=8, detail_level=0.0`, `mise_iter=2, trim=True`; views `512×512`, camera plane `±1.2`, holes `≤5e-4·H·W and ≤2px`, foreground bbox crop `margin=0.05`; 64 anchors, patch `K=32`, cap `MAX_PTS=200000`, `seed=1998`; bilateral filtering `k=32→rgb_r`, `k=128→rgb_s` with σspace/σcolor/σnormal = `0.55/12.0/0.20` (standard) and `0.85/40.0/0.50` (strong); LIQE crop `96/2.0→224`.

**The RNG consumption order is part of the frozen behavior** (it determines bit-identical anchors): for each cloud, create `default_rng(1998)` → if the point count exceeds `200000`, **first** truncate with `rng.choice` → **then** run `cpu_fps`. Reversing the order changes the anchors.

## 5. Directory

```
CCRD/
├── predict.py                    end-to-end entry (stdlib, no heavy imports)
├── evaluate_srcc.py              optional: SRCC between Q and MOS (only MOS entry point)
├── step1_nksr_reconstruction/
│   ├── step1_run.py              [new] thin driver: Pr + Ps
│   ├── nksr/                     [copied] nksr package (includes _C.so)
│   └── weights/ks.pth            [download] 57.6 MB
├── step2_view_rendering/
│   ├── step2_run.py              [new] thin driver
│   ├── run.py                    [copied] projection backend
│   └── render_6v_views_merged.py [copied] crop / hole fill / id_map
├── step3_geometry/
│   ├── step3_run.py              [new] driver + inlined d_loc_per_anchor
│   ├── run.py                    [copied; public subset drops dataset-level examples]
│   ├── tools/ utils/ models/ datasets/ cfgs/   [copied]
│   └── ckpts/pretrain.pth        [download] 348 MB
├── step4_colour/
│   ├── step4_run.py              [merged] single file: driver + e38/e24/e25/e27/e28/e30
│   └── weights/liqe_mix.pt       [download] 354 MB
└── step5_fusion/
    ├── step5_run.py              [new] thin driver: rename columns → fuse.run()
    └── fuse.py                   [copied] frozen fusion formula
```

**Design principle: copy verbatim + thin drivers.** Frozen numerical code is preserved byte-for-byte; drivers only do wiring. Two adaptations:

- `step3_run.py` inlines `d_loc_per_anchor` and the single-sample main loop **line by line** (that function was coupled to dataset traversal) and moves constants such as `AL/BE` to the device.
- `step4_run.py` is a **single-file merge of six modules**: the original driver and `e38/e24/e25/e27/e28/e30` are combined into one program. Only dead code is removed (QualiCLIP/TOPIQ scoring chains, `probe`/`fuse` subcommands, the whole `e27` module, and each module's own `run`/`main`/`parser`); **live function bodies are unchanged**. The CLI and output files are identical to the pre-merge version, and `field_cache_key` / `sample_cache_key` / `METHOD_VERSION` are untouched, so existing caches are still hit.

**Public-subset difference (does not affect single-cloud numbers)**: `step3_geometry/run.py` drops the dataset-level `load_sjtu/load_icip/load_wpc` and `main()` used only for dataset traversal (the CCRD single-cloud path never calls them, and they contained local absolute paths); numerical functions `cpu_fps` / `read_ply` / `load_pmae` are unchanged.

The code is ~14 MiB (**0 symlinks**). The three model weights are not shipped (`ks.pth` 57.6 MB + `pretrain.pth` 348 MB + `liqe_mix.pt` 354 MB); download them per [docs/WEIGHTS.md](../../docs/WEIGHTS.md) and place them at the paths marked `[download]`. Without the weights, `predict.py` reports a missing file at the corresponding step.

Per-step CLIs (useful for debugging):

```bash
conda run -n ccrd-step1  python step1_nksr_reconstruction/step1_run.py \
    --input Pd.ply --pr-out pr.ply --ps-out ps.ply --device cuda
conda run -n ccrd-step23  python step2_view_rendering/step2_run.py \
    --input Pd.ply --output-root OUT --dataset ccrd --sample-id X
conda run -n ccrd-step23  python step3_geometry/step3_run.py \
    --pd Pd.ply --pr pr.ply --ps ps.ply --out-dir OUT --device cuda
conda run -n ccrd-step4  python step4_colour/step4_run.py \
    --pd Pd.ply --membership OUT/patch_membership.npz --views-dir VIEWS --out-dir OUT
conda run -n ccrd-step5       python step5_fusion/step5_run.py \
    --geometry OUT/patch_geometry.csv --colour OUT/e38_patch_scores.csv --out-dir OUT
```

## 6. Where MOS appears

**The prediction pipeline never touches MOS.** `predict.py` and steps 1–5 read no MOS file, and no parameter is fitted from MOS. In the manifests passed to step4, the `MOS` column is always the finite value `0.0`; it is copied verbatim into the output CSV by `fuse.py` and enters no formula. (It must be finite: `load_manifests` cross-checks MOS between the two manifests with `np.allclose(..., equal_nan=False)`, and NaN would be rejected as a mismatch.)

MOS appears only in `evaluate_srcc.py`, **after** scores have been computed, to measure ranking quality:

```bash
# summary table with {"dataset","sample_id","MOS","Q"} produced by your own batch run
python evaluate_srcc.py --scores-csv scores.csv --out-dir report
# or feed a per-sample score table directly (score column Q_our_method)
python evaluate_srcc.py --scores-csv my_sample_scores.csv
```

Reporting convention: signed SRCC; pairs with fewer than 3 samples or zero variance on either side are reported as NaN; within-content SRCC groups contents **within each dataset**.

## 7. Reproducibility

- **Repeated runs on the same input**: Q differs by ~`1e-5` (measured 1.3e-5, ~0.045%).
- Parts that depend only on Pd (step2 views/id maps, step3 anchors, step4 color scores) are **bit-identical**.
- `G_l` in step3 depends on Pr/Ps. NKSR uses marching-cubes on the GPU, so a few vertices can flip near the topology threshold; the 30k random subsampling for `Ps` also depends on the vertex count. This gives `G_l` a local jitter of ~`3e-3`.
- Recomputing under a different torch/CUDA version can change end-to-end Q by up to ~`4e-4`; this is far below the effective SRCC resolution.
- The step4 color-field cache is keyed by `Pd path + mtime + all filtering parameters`; caches built in the same environment are bit-reproducible.

## 8. Results

| Dataset | SRCC | PLCC |
|---|---|---|
| **SJTU-PCQA** (378) | **0.730** | **0.762** |
| **WPC2.0** (400) | **0.678** | **0.694** |
| **ICIP** (90) | **0.747** | **0.811** |

Three-fold content-isolated cross-validation. SRCC uses raw predictions; PLCC is computed after a per-fold 5-parameter logistic fit; values are the mean over three folds. Per-fold values are in [`../ccrd_3fold_metrics.csv`](../ccrd_3fold_metrics.csv).

Score tables and SRCC reports are in [`../ccrd_sjtu_result/`](../ccrd_sjtu_result/) and [`../ccrd_icip_result/`](../ccrd_icip_result/).

## 9. Known limitations

- **Single-cloud mode**: SRCC-type columns in `e38_dataset_metrics.csv` / `e38_content_metrics.csv` / `e38_wpc_coloronly.csv` are `NaN` — those are dataset-level statistics that a single cloud cannot provide. The per-sample `Q` is in `step5/result.json` and `step5/our_method_sample_scores.csv`.
- **The first step4 run is slow** (about 27 s to build the color field for an example 610k-point cloud); later runs hit the cache and take about 9 s. The cache key is `Pd path + mtime + all filtering parameters`.
- **`knn_cuda` stub**: the first block of `step3_run.py` replaces `knn_cuda` with a stub. The top-level `from knn_cuda import KNN` in `models/Point_MAE.py` hangs in the current test environment; that extension is only used for training-time masking/grouping, not by the frozen encoder inference path.
- **Scale of `Q`**: the absolute value has no physical meaning (it is built from differences such as `-d + 0.25·d`). What matters is the relative ranking of clouds from the same batch; evaluate with SRCC rather than MSE.
