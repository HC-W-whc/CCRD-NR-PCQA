# Runtime environments

`predict.py` runs the five steps in separate conda environments. **The names below are the example names used by the setup commands and the defaults in `predict.py`**; any names work via `--env-step1..5`:

| Step | Example env | Purpose |
|---|---|---|
| step1 | `ccrd-step1` | NKSR reconstruction (Pr + Ps) |
| step2 | `ccrd-step23` | six views + id maps |
| step3 | `ccrd-step23` | anchors + Point-MAE geometry scores |
| step4 | `ccrd-step4` | color fields + LIQE |
| step5 | `ccrd-step5` | pure CSV fusion (no GPU) |

If your environments use different names, override them with `--env-step1..5`:

```bash
python predict.py cloud.ply \
  --env-step1 my-nksr --env-step2 my-views --env-step3 my-views \
  --env-step4 my-colour --env-step5 my-fusion
```

`predict.py` itself uses only the Python standard library and can run in any environment; it only launches each step via `conda run -n <env>`.

## What is installed in the validation environments

The versions below are a **validation snapshot** (Linux x86_64), not a hard requirement. Matching the Python/torch major versions is enough; patch versions can follow the platform. The three CUDA environments bundle their own runtimes (cu128 / cu113 / cu118), so **no system CUDA toolkit or nvcc is required**.

| Step | Python | torch | Key packages |
|---|---|---|---|
| step1 | 3.10.20 | **2.7.0+cu128** | open3d 0.19.0, pykdtree 1.4.3, python-pycg 1.0.3, torch-scatter 2.1.2+pt27cu128, numpy 2.2.6, scipy 1.15.3 |
| step2/3 | 3.8.20 | **1.10.2+cu113** | torchvision 0.11.3, open3d 0.17.0, opencv-python 4.8.1.78, timm 0.4.5, easydict 1.13, pyyaml 6.0.1, scipy 1.10.1, scikit-learn 1.3.2 |
| step4 | 3.10.20 | **2.1.1+cu118** | torchvision 0.16.1, pyiqa 0.1.16, opencv-python 4.10.0.84, timm 1.0.28, numpy 1.26.4, pandas 2.1.3 |
| step5 | ≥3.8 | not needed | numpy, pandas, scipy |

Per-step install lists are in [`../envs/`](../envs/) (`*-requirements.txt`); each file already contains the PyTorch / PyG `--extra-index-url` / `--find-links`:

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

- These requirements list direct dependencies only; pip resolves transitive ones. The pinned versions are a validated combination, not the only one.
- If PyG has no `torch-scatter` wheel for your torch/CUDA combination, run
  `pip install torch-scatter --no-build-isolation` (requires a CUDA build environment), or switch to a torch series that has wheels.
- If you create the environments with the names above (the defaults in `predict.py`), no `--env-step*` flags are needed; otherwise pass the five names explicitly.

## Common pitfalls

### 1. NKSR `_C.so` and the torch version

`step1_nksr_reconstruction/nksr/_C.so` is a **prebuilt binary** built for **cp310 + torch 2.7.0 + cu128**. If importing it raises ABI/symbol errors:

- use a matching torch environment (torch 2.7.0 + cu128; install command above);
- or rebuild the `nksr` extension for your torch/CUDA from <https://github.com/nv-tlabs/NKSR> and replace `_C.so`.
- The `nksr/` directory in this repository is a source copy; `step1_run.py` imports it from the script directory, so **no separate `pip install nksr` is needed** (the PyPI package is deliberately not installed).

`python-pycg` is an import dependency of NKSR. The message “Customized build of Open3D is not detected” is a pycg notice and does not affect results.

### 2. `knn_cuda` is not required

Before importing Point-MAE, `step3_run.py` replaces `knn_cuda` with a stub; the frozen encoder inference path never calls it. You do not need to install `knn_cuda`, and it will not hang on driver issues during inference.

### 3. step4 does not need cuML

CCRD step4 always uses `--knn-backend scipy` internally; `cupy` / `cuml` are not required and are not in the requirements.

### 4. step2 and step3 must share the same environment

step3 imports the same Point-MAE dependency chain as step2 (timm, easydict, torch 1.10.2, etc.). Splitting them into two environments leaves packages missing.

### 5. Driver and CUDA versions

The three environments use cu128 / cu113 / cu118 respectively; CUDA runtime comes with the torch wheels, so **no system nvcc is required**. The NVIDIA driver must meet the minimum version for the chosen CUDA runtime (cu128 needs a relatively recent driver). If the driver is too old, switch to a torch wheel built for an older CUDA version, or upgrade the driver.

### 6. step5 is fully independent

`step5_fusion` only fuses CSV files on the CPU and needs only `numpy`, `pandas`, and `scipy`. Any Python ≥3.8 environment works.

## Weights

The three model weights are not in the repository; see [`WEIGHTS.md`](WEIGHTS.md). Place `ks.pth` (step1), `pretrain.pth` (step3), and `liqe_mix.pt` (step4) at the documented paths.
