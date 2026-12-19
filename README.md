# EGRA-Net

**EGRA-Net: A Lightweight Edge-Gated Reverse-Attention Network for Generalizable Breast Ultrasound Segmentation**

Official implementation, trained weights, and reproduction scripts for the EGRA-Net paper
(under review at *Biomedical Signal Processing and Control*).

EGRA-Net couples an explicitly supervised edge stream with an edge-gated fusion module and a
reverse-attention decoder on top of a PVTv2-B2 encoder, to produce accurate, boundary-aware breast
ultrasound lesion masks at a low parameter count with strong cross-dataset generalization.

---

## Repository structure

```
EGRA-Net/
  models/            model definition (EGRA-Net) and baseline implementations
  data/              dataset loaders and the train/val/test split files
  weights/           trained checkpoints (see "Weights" below)
  preprocess.py      image/mask preprocessing (resize, normalize, boundary target)
  train.py           training entry point
  evaluate.py        evaluation: Precision, Recall, IoU, F1, HD95, ASSD
  postprocess.py     morphological post-processing (opening, hole filling, component removal)
  requirements.txt   Python dependencies
  README.md
```

> Adjust the names above to match your actual files before committing.

---

## Environment

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Core dependencies: `torch`, `torchvision`, `timm`, `numpy`, `scipy`, `pillow`, `pandas`.

---

## Datasets

All datasets are publicly available and de-identified.

| Dataset   | Images | Source |
|-----------|-------:|--------|
| BUSI      | 780 | Al-Dhabyani et al., Baheya Hospital (open access) |
| Dataset-B | 163 | Yap et al., UDIAT Diagnostic Centre (open access) |
| BUS-UC    | 811 | UltrasoundCases.info online library (SonoSkills / Hitachi), open access |
| STU-Hospital | 42 | Zhuang et al., Shantou University (external test only) |

Place each dataset under `data/<name>/images` and `data/<name>/masks`. The exact train/validation/test
split files used in the paper are provided in `data/splits/`.

---

## Preprocessing

- Images and masks are resized to a fixed resolution of **352 x 352** and intensity-normalized to `[0, 1]`.
- Ground-truth masks are binarized at 0.5.
- The boundary target is generated from the mask by a morphological gradient with a **3 x 3** max-pool kernel.

```bash
python preprocess.py --data_root data/BUSI
```

---

## Training

```bash
python train.py --dataset BUSI --epochs 100 --batch_size 4 --lr 1e-4 --size 352
```

Training settings used in the paper: AdamW, learning rate 1e-4 with cosine schedule, 100 epochs,
batch size 4, EMA decay 0.99, loss = BCE + Dice + Tversky (alpha=0.3, beta=0.7) + edge loss + deep
supervision, random horizontal and vertical flips (p=0.5) with mild brightness/contrast jitter.

---

## Evaluation

```bash
python evaluate.py --dataset STU-Hospital --weights weights/EGRA-Net.pth
```

Reported metrics: Precision, Recall, IoU, F1, HD95 (95th-percentile Hausdorff distance) and ASSD
(average symmetric surface distance). All metrics are computed from a single confusion-matrix
accumulator, so IoU = F1 / (2 - F1) holds exactly.

- Test-time augmentation (optional): scales {0.75, 1.0, 1.25} combined with identity, horizontal-flip
  and vertical-flip transforms, averaged.
- Post-processing (optional): one morphological opening with a 3 x 3 kernel, hole filling
  (`scipy.ndimage.binary_fill_holes`), and removal of connected components smaller than a fraction
  eta = 0.1 of the largest component.
- The binarization threshold is tuned on the validation set over the grid {0.30, 0.35, ..., 0.70} by
  maximizing validation IoU, then applied unchanged to the test set.

---

## Weights

| File | Model |
|------|-------|
| `weights/EGRA-Net.pth` | proposed model |

Larger checkpoints may be hosted via GitHub Releases or an external link if they exceed the file-size
limit; see the Releases tab.

---

## Reproducing the reported results

1. Download the datasets and place them under `data/` as described above.
2. Run `preprocess.py` for each dataset.
3. Either train with `train.py` or use the provided weights in `weights/`.
4. Run `evaluate.py` to reproduce the Precision, Recall, IoU, F1, HD95 and ASSD tables.

---

## Citation

```bibtex
@article{iqbal_egranet,
  title   = {EGRA-Net: A Lightweight Edge-Gated Reverse-Attention Network for Generalizable Breast Ultrasound Segmentation},
  author  = {Iqbal, Ahmed and others},
  journal = {},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

Released for research use. See `LICENSE`.
