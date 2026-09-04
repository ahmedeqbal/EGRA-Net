# EGRA-Net: Edge-Gated Reverse-Attention Network for Breast Ultrasound Lesion Segmentation

Reference implementation of **EGRA-Net**, accompanying the paper *currently under review*.
This repository is shared for reviewer verification and reproducibility.

> Note: the manuscript is under double-blind review, so author and institution details are
> intentionally omitted. They will be added upon acceptance.

## Overview

EGRA-Net attacks the blurred-boundary problem in breast ultrasound (BUS) segmentation from two
complementary directions while remaining lightweight (~26M parameters):

- **Lightweight pretrained encoder.** An ImageNet-pretrained hierarchical PVTv2 backbone provides
  strong, data-efficient features instead of a transformer trained from scratch.
- **Explicitly-supervised edge stream + Edge-Gated Fusion (EGF).** A learned boundary map gates
  feature fusion at *every* decoder scale, amplifying boundary-consistent features and suppressing
  surrounding tissue.
- **Reverse-attention cascade.** Predictions are refined from coarse to fine by attending to the
  complement of the current mask, which erases the false positives that cause over-segmentation.
- **Boundary-aware objective with deep supervision** (BCE + Dice + precision-oriented Tversky, plus
  an edge loss and auxiliary deep-supervision losses).

## Files

| File | Description |
|------|-------------|
| `egra_net.py` | The EGRA-Net model (encoder, edge stream, EGF, dilated context, reverse-attention decoder). |
| `losses.py`   | Boundary-aware compound training loss. |
| `infer.py`    | Minimal single-image inference script. |
| `requirements.txt` | Dependencies. |

## Installation

```bash
pip install -r requirements.txt
```

## Quick start

```python
import torch
from egra_net import EGRANet

model = EGRANet(num_classes=1, pretrained=True)     # ImageNet-pretrained encoder
x = torch.randn(1, 3, 352, 352)
out = model(x)                                       # dict: 'out', 'edge', 'aux' (training)
prob = model.predict(x)                              # probability map (inference)
```

Parameter count:

```bash
python egra_net.py
# EGRA-Net parameters: ~26 M
```

Inference on an image (optionally with a trained checkpoint):

```bash
python infer.py --image sample.png --weights egra_net.pth --out mask.png
```

## Training (outline)

The model is trained with AdamW (lr 1e-4, cosine schedule), an EMA of the weights, and the
compound objective in `losses.py`. Edge targets are obtained from the mask by a morphological
gradient. See the paper for the full protocol.

```python
from losses import egra_loss
out = model(images)
loss = egra_loss(out, masks, edge_targets)
loss.backward()
```

## License

Released under the MIT License (see `LICENSE`).
