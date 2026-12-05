# Model weights

The model weights are hosted externally; they are **not** stored in this repository. Download them from the links below and place each file at the listed path. File names must match exactly.

| File | Download | Destination | Bytes | SHA-256 |
|---|---|---|---|---|
| `ks.pth` | [Hugging Face — NKSR ks.pth](https://huggingface.co/heiwang1997/nksr-checkpoints/resolve/main/checkpoints/ks.pth) | `pipeline/CCRD/step1_nksr_reconstruction/weights/ks.pth` | 57,601,367 | `c2edb6437d6485c2ed48a756523849628f0c34e232c601113ff657db8714e955` |
| `pretrain.pth` | [GitHub release — Point-MAE pretrain.pth](https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth) | `pipeline/CCRD/step3_geometry/ckpts/pretrain.pth` | 348,288,755 | `27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20` |
| `liqe_mix.pt` | [Hugging Face — pyiqa liqe_mix.pt](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/liqe_mix.pt) | `pipeline/CCRD/step4_colour/weights/liqe_mix.pt` | 353,540,357 | `9bafcedc6df9ab703f88cc61c4985bf8b71add7f2bfa5c98717fb502d43c25cd` |

Download with `curl`:

```bash
mkdir -p pipeline/CCRD/step1_nksr_reconstruction/weights \
         pipeline/CCRD/step3_geometry/ckpts \
         pipeline/CCRD/step4_colour/weights

curl -L -o pipeline/CCRD/step1_nksr_reconstruction/weights/ks.pth \
  https://huggingface.co/heiwang1997/nksr-checkpoints/resolve/main/checkpoints/ks.pth

curl -L -o pipeline/CCRD/step3_geometry/ckpts/pretrain.pth \
  https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth

curl -L -o pipeline/CCRD/step4_colour/weights/liqe_mix.pt \
  https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/liqe_mix.pt
```

Alternatively, `liqe_mix.pt` can be fetched through pyiqa:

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

If a hash does not match, re-download from the link above; do not rename an unrelated checkpoint.

## Notes

- The weights are external assets, so **no Git LFS and no GitHub Release are required** for this repository.
- A download may require access to Hugging Face / GitHub. If you use a mirror, verify the SHA-256 values above.

## Licenses

The terms of use for the three weights follow their upstream release pages. A copy of the NKSR code license is at [`../THIRD_PARTY/NKSR-LICENSE.txt`](../THIRD_PARTY/NKSR-LICENSE.txt).
