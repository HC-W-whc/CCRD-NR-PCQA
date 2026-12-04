# Model weights

This repository does not include model weights. Download them from their upstream release pages and place them at the paths below; file names must match exactly.

| File | Destination | Bytes | SHA-256 |
|---|---|---|---|
| `ks.pth` | `pipeline/CCRD/step1_nksr_reconstruction/weights/ks.pth` | 57,601,367 | `c2edb6437d6485c2ed48a756523849628f0c34e232c601113ff657db8714e955` |
| `pretrain.pth` | `pipeline/CCRD/step3_geometry/ckpts/pretrain.pth` | 348,288,755 | `27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20` |
| `liqe_mix.pt` | `pipeline/CCRD/step4_colour/weights/liqe_mix.pt` | 353,540,357 | `9bafcedc6df9ab703f88cc61c4985bf8b71add7f2bfa5c98717fb502d43c25cd` |

## Sources

| Weight | Upstream |
|---|---|
| `ks.pth` | NKSR (NVIDIA Toronto AI Lab): <https://github.com/nv-tlabs/NKSR> |
| `pretrain.pth` | Point-MAE pretrained checkpoint (official repository) |
| `liqe_mix.pt` | LIQE-mix via pyiqa / IQA-PyTorch: <https://github.com/chaofengc/IQA-PyTorch> |

`liqe_mix` can be downloaded by pyiqa directly:

```bash
python -c "import pyiqa; pyiqa.create_metric('liqe_mix', device='cpu')"
# The weight usually lands in ~/.cache/torch/hub/pyiqa/liqe_mix.pt; copy it to the path above.
```

## Verification

```bash
sha256sum pipeline/CCRD/step1_nksr_reconstruction/weights/ks.pth \
          pipeline/CCRD/step3_geometry/ckpts/pretrain.pth \
          pipeline/CCRD/step4_colour/weights/liqe_mix.pt
```

If a hash does not match, check the upstream version first; do not simply rename and overwrite.

## Using Git LFS?

`.gitignore` ignores `*.pth` and `*.pt` by default. If you must commit the weights, install Git LFS, add a `.gitattributes`, and remove the two corresponding lines from `.gitignore`. The three files total about 724 MiB, and `pretrain.pth` / `liqe_mix.pt` exceed GitHub's 100 MiB per-file limit for regular repositories.

## Licenses

The terms of use for the three weights follow their upstream release pages. A copy of the NKSR code license is at [`../THIRD_PARTY/NKSR-LICENSE.txt`](../THIRD_PARTY/NKSR-LICENSE.txt).
