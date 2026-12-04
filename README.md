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
├── step2-3-pointmae-requirements.txt
├── step4-qualiclip-requirements.txt
└── step5-base-requirements.txt
```

## Quick start

### 1. Environment

The five steps run in four conda environments. **The names below are the defaults used during validation, not a requirement**; override them with `--env-step1..5`:

| Step | Default env | Python / torch |
|---|---|---|
| step1 NKSR | `nksrtest` | 3.10 / 2.7.0+cu128 |
| step2/3 rendering & Point-MAE | `pointmae` | 3.8 / 1.10.2+cu113 |
| step4 LIQE | `qualiclip` | 3.10 / 2.1.1+cu118 |
| step5 fusion | `base` | any; numpy/pandas/scipy only |

Per-step pip requirements are in `envs/`; each file already points at the official PyTorch / PyG indexes:

```bash
conda create -n nksrtest  python=3.10 -y
conda create -n pointmae   python=3.8  -y
conda create -n qualiclip  python=3.10 -y
conda create -n ccrd-step5 python=3.10 -y

conda run -n nksrtest  pip install -r envs/step1-nksr-requirements.txt
conda run -n pointmae  pip install -r envs/step2-3-pointmae-requirements.txt
conda run -n qualiclip pip install -r envs/step4-qualiclip-requirements.txt
conda run -n ccrd-step5 pip install -r envs/step5-base-requirements.txt
```

> `torch==...+cuXXX` and `torch-scatter` are not on the default PyPI index. The requirements files use `--extra-index-url` / `--find-links` to reach PyTorch / PyG. If no PyG wheel exists for your torch/CUDA combination, see [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for the full environment contents, CUDA/driver notes, and how to rebuild the NKSR `_C.so`.

### 2. Download weights

The repository does not ship model weights (three files, ~724 MiB total, above GitHub's per-file limit). Follow [`docs/WEIGHTS.md`](docs/WEIGHTS.md) and place them here:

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

### 4. Input requirements

- Format: `.ply`; point cloud or triangle mesh
- Attributes: vertices need `x y z` + `red green blue` (colors stored as 0–255)
- No NaN/Inf coordinates; at least 32 points (tens of thousands recommended)
- No normalization, centering, or denoising required

## Results

SRCC measured in the validation environment (scores and reports under `pipeline/ccrd_*_result/`):

| Dataset | SRCC |
|---|---|
| SJTU-PCQA (378) | **+0.7205** |
| WPC2.0 (400) | **+0.6754** |
| ICIP (90) | **+0.7348** |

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
