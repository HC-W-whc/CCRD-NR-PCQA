# Third-party components and licenses

The runnable code in this repository includes the following third-party components. Read each upstream license before use, modification, or redistribution.

| Component | Use | Upstream | License / notes |
|---|---|---|---|
| **NKSR** | step1 neural kernel surface reconstruction (`nksr/` and `_C.so`) | <https://github.com/nv-tlabs/NKSR> | NVIDIA Source Code License; copy in [`NKSR-LICENSE.txt`](THIRD_PARTY/NKSR-LICENSE.txt) |
| **Point-MAE** | step3 anchor neighborhoods and geometry features | Official Point-MAE repository | See upstream repository |
| **LIQE / IQA-PyTorch** | frozen scoring model for the step4 color branch | <https://github.com/chaofengc/IQA-PyTorch> | See upstream repository and weight release page |
| **PyTorch / Open3D / NumPy / SciPy / pandas / Pillow** | runtime dependencies | their official repositories | respective licenses |

## Code authored in this repository

The license for the code authored here (thin drivers, fusion, merged step4, etc.) is to be added by the author.

## Model weights

The three model weights are not distributed with this repository; see [`docs/WEIGHTS.md`](docs/WEIGHTS.md). Their terms of use follow the upstream release pages.
