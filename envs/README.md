# envs: per-step dependency lists

These `requirements.txt` files are a **validated version combination**, not the only one; matching the Python/torch/CUDA major versions is enough.

| File | Default env | Python | torch |
|---|---|---|---|
| `step1-nksr-requirements.txt` | nksrtest | 3.10 | 2.7.0 + cu128 |
| `step2-3-pointmae-requirements.txt` | pointmae | 3.8 | 1.10.2 + cu113 |
| `step4-qualiclip-requirements.txt` | qualiclip | 3.10 | 2.1.1 + cu118 |
| `step5-base-requirements.txt` | ccrd-step5 | ≥3.8 | not needed |

Install:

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

Notes:

- Each requirements file contains the PyTorch `--extra-index-url` and PyG `--find-links`, so torch / torchvision / torch-scatter are fetched from the official indexes with the matching CUDA build.
- If PyG has no `torch-scatter` wheel for your torch/CUDA combination, run
  `pip install torch-scatter --no-build-isolation` (requires a CUDA build environment), or switch to a torch series that has wheels.
- These files list direct dependencies only; pip resolves transitive ones. The full validation snapshot is not distributed with the repository.
- Environment names are defaults; use `predict.py --env-step1..5` to point at any environment name.
- step2 and step3 must share the same environment.
