# CCRD: Complexity-Calibrated Reconstruction Discrepancy for No-Reference Point Cloud Quality Assessment

**Input: one colored point cloud. Output: one quality score Q.**

This repository is the portable end-to-end implementation of CCRD (Complexity-Calibrated Reconstruction Discrepancy), a pd-only no-reference point cloud quality assessment method. It does not read dataset CSVs or MOS, and it does not require precomputed anchors, id maps, or field caches — every intermediate is computed at run time.

```bash
cd pipeline/CCRD
python predict.py /path/to/cloud.ply --work-dir runs/a --gpu 0
# ================ Q = 0.0295606905150149 ================
```

---

## Method overview

```
Pd (colored point cloud)
  └─ step1 NKSR reconstruction   → Pr / Ps
  └─ step2 six orthographic views → 6 images + id maps
  └─ step3 Point-MAE anchors      → anchor neighborhoods + geometry scores
  └─ step4 LIQE color branch      → local/global responses on Id / Ir / Is
  └─ step5 fusion                 → Q
```

- **Geometry branch**: after reconstructing Pd into Pr/Ps, compare geometry locally on anchor patches.
- **Color branch**: run two-stage geometry-guided Lab bilateral filtering on the same points (k=32 standard, k=128 strong), redraw `I_r` and `I_s` through the id maps, and score `I_d`, `I_r`, `I_s` with a frozen LIQE-mix model.
- **MOS never participates in prediction**; it appears only in the optional `evaluate_srcc.py`.

## Repository layout

```
pipeline/
├── CCRD/                       # end-to-end implementation (code; weights downloaded separately)
│   ├── predict.py              # entry point: point cloud → Q
│   ├── evaluate_srcc.py        # optional: SRCC between Q and MOS
│   ├── step1_nksr_reconstruction/
│   ├── step2_view_rendering/
│   ├── step3_geometry/
│   ├── step4_colour/           # single file (merged from e24/e25/e27/e28/e30/e38)
│   └── step5_fusion/
├── ccrd_sjtu_result/           # scores + SRCC report on SJTU (378 samples)
├── ccrd_wpc2_result/           # scores + SRCC report on WPC2.0 (400 samples)
└── ccrd_icip_result/           # scores + SRCC report on ICIP (90 samples)
docs/
├── WEIGHTS.md                  # download and placement of the three model weights
└── ENVIRONMENT.md              # environment contents, CUDA/driver notes
envs/
├── step1-nksr-requirements.txt       # per-step pip requirements
├── step2-3-point-mae-requirements.txt
├── step4-colour-requirements.txt
└── step5-fusion-requirements.txt
```

## Quick start

### 1. Environment

The five steps run in four conda environments. **The names below are the example names used by the setup commands and the defaults in `predict.py`**; any environment names work via `--env-step1..5`:

| Step | Example env | Python / torch |
|---|---|---|
| step1 NKSR | `ccrd-step1` | 3.10 / 2.7.0+cu128 |
| step2/3 rendering & Point-MAE | `ccrd-step23` | 3.8 / 1.10.2+cu113 |
| step4 LIQE | `ccrd-step4` | 3.10 / 2.1.1+cu118 |
| step5 fusion | `ccrd-step5` | any; numpy/pandas/scipy only |

Per-step pip requirements are in `envs/`; each file already points at the official PyTorch / PyG indexes:

```bash
conda create -n ccrd-step1  python=3.10 -y
conda create -n ccrd-step23   python=3.8  -y
conda create -n ccrd-step4  python=3.10 -y
conda create -n ccrd-step5 python=3.10 -y

conda run -n ccrd-step1  pip install -r envs/step1-nksr-requirements.txt
conda run -n ccrd-step23  pip install -r envs/step2-3-point-mae-requirements.txt
conda run -n ccrd-step4 pip install -r envs/step4-colour-requirements.txt
conda run -n ccrd-step5 pip install -r envs/step5-fusion-requirements.txt
```

> `torch==...+cuXXX` and `torch-scatter` are not on the default PyPI index. The requirements files use `--extra-index-url` / `--find-links` to reach PyTorch / PyG. If no PyG wheel exists for your torch/CUDA combination, see [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for the full environment contents, CUDA/driver notes, and how to rebuild the NKSR `_C.so`.

### 2. Download weights

Model weights are hosted externally (three files, ~724 MiB total). Download links and checksums are in [`docs/WEIGHTS.md`](docs/WEIGHTS.md); place them here:

```
pipeline/CCRD/step1_nksr_reconstruction/weights/ks.pth
pipeline/CCRD/step3_geometry/ckpts/pretrain.pth
pipeline/CCRD/step4_colour/weights/liqe_mix.pt
```

### 3. Run

```bash
cd pipeline/CCRD
python predict.py /path/to/cloud.ply --work-dir runs/a --gpu 0
```

`predict.py` uses only the standard library and launches each step with `conda run`; per-step logs go to `<work>/logs/step{1..5}.log`.

## Results

SRCC measured in the validation environment (scores and reports under `pipeline/ccrd_*_result/`):

| Dataset | SRCC | PLCC |
|---|---|---|
| SJTU-PCQA (378) | **0.730** | **0.762** |
| WPC2.0 (400) | **0.678** | **0.694** |
| ICIP (90) | **0.747** | **0.811** |

Three-fold content-isolated cross-validation; SRCC is computed on raw predictions, PLCC after a per-fold 5-parameter logistic fit; the table reports the mean of the three folds. Per-fold values are in [`pipeline/ccrd_3fold_metrics.csv`](pipeline/ccrd_3fold_metrics.csv).

## Comparison with prior methods

![Comparison with prior methods](ComparativeExperiments.png)

SRCC / PLCC of representative FR-PCQA, supervised NR-PCQA, and training-free IQA methods on SJTU-PCQA, WPC2.0, and ICIP2020. This figure summarizes published baselines; CCRD's own measured scores are reported in the Results table above.

## Notes

- This repository publishes only the **portable end-to-end implementation**; the three source datasets, MOS tables, and dataset-level experiment scripts are not included.
- Frozen numerical code is preserved byte-for-byte; `step3_run.py` is a line-by-line inline port, and `step4_run.py` is a single-file merge of the original six modules (dead code removed, live function bodies unchanged).
- Numbers above were measured in the validation environment; GPU nondeterminism can move Q by ~1e-4.

## License and third-party components

- The license for the code authored in this repository is to be added by the author.
- Licenses and sources of NKSR, Point-MAE, LIQE / IQA-PyTorch and other third-party components are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
