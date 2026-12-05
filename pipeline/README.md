# pipeline/: one point cloud → one quality score

| Directory | Contents |
|---|---|
| [`CCRD/`](CCRD/) | **Portable end-to-end implementation** of the pd-only method (code; weights downloaded separately; 0 symlinks) |
| [`ccrd_icip_result/`](ccrd_icip_result/) | CCRD results on ICIP (90 samples): score table + SRCC report |
| [`ccrd_sjtu_result/`](ccrd_sjtu_result/) | CCRD results on SJTU (378 samples): score table + SRCC report |
| [`ccrd_wpc2_result/`](ccrd_wpc2_result/) | CCRD results on WPC2.0 (400 samples): score table + SRCC report |

Measured results (final scores and reports only, no intermediate artifacts):

| Dataset | SRCC | PLCC |
|---|---|---|
| SJTU (378) | **0.730** | **0.762** |
| WPC2.0 (400) | **0.678** | **0.694** |
| ICIP (90) | **0.747** | **0.811** |

Three-fold content-isolated CV: SRCC on raw scores, PLCC after a per-fold 5-parameter logistic fit, mean over the three folds. Per-fold values: [`ccrd_3fold_metrics.csv`](ccrd_3fold_metrics.csv).

Entry point:

```bash
cd CCRD
python predict.py your_cloud.ply      # → Q, and writes <work>/step5/result.json
```

Full documentation: [CCRD/README.md](CCRD/README.md). Key points:

- **Input**: one colored `.ply` (point cloud or mesh; needs `x y z` + `red green blue`; no NaN/Inf coordinates). No dataset CSV, precomputed anchors, id maps, or field caches required.
- **Output**: a single score `Q` (per-anchor details in `step5/our_method_patch_scores.csv`).
- **Weights are downloaded separately**: NKSR `ks.pth`, Point-MAE `pretrain.pth`, LIQE `liqe_mix.pt`, ~724 MiB total; see [docs/WEIGHTS.md](../docs/WEIGHTS.md). The code itself has **0 symlinks**.
- **MOS is not used for prediction**; it appears only in the optional `evaluate_srcc.py` for SRCC.
- **Code provenance**: frozen numerical code is preserved byte-for-byte (the two step2 rendering files, the numerical functions in step3 `run.py`, and step5 `fuse.py`); only thin per-step drivers and the two top-level entries are new. The step3 geometry function is a line-by-line inline port; the step4 driver and its six modules (`e38/e24/e25/e27/e28/e30`) are merged into a single `step4_run.py` with dead code removed and live function bodies unchanged.
- **Environment**: step1 `ccrd-step1`, step2/step3 `ccrd-step23`, step4 `ccrd-step4`, step5 `ccrd-step5`; override with `--env-step1..5`.

Reproducibility boundaries and known limitations: [CCRD/README.md](CCRD/README.md) §7 and §9.
