# HF-LINet: High-Frequency Enhanced Latent Invertible Network

Official standalone PyTorch implementation of **HF-LINet** for Multimodal Medical Image Fusion (CT–MRI, PET–MRI, SPECT–MRI).

## Overview

HF-LINet lifts invertible multi-scale wavelet fusion from 3-channel RGB pixel space into a **C = 32** latent feature space:

![HF-LINet Architecture](assets/hf_linet_architecture.png)

**Key highlights:**

- **Zero external experiment dependencies**: pure PyTorch (no `kornia`, no cross-folder imports).
- **Unified Fusion Loss (U2) + Latent Decomposition Loss ($\mathcal{L}_{\text{dec}}$)**: max-intensity $\ell_1$, symmetric max-gradient Sobel $\ell_1$, variance-selected luminance SSIM, and uniform full-$\ell_1$ $(Cb, Cr)$ chrominance supervision across all modalities.
- **Two-Phase Differential-LR Training**: Phase I (40 epochs, core frozen, autoencoder reconstruction warmup) + Phase II (80 epochs, $\text{LR}_{\text{core}} = 10^{-4}$, $\text{LR}_{\text{enc/dec}} = 10^{-5}$, cosine decay).

---

## Directory Structure

```
HF-LINet/
├── README.md
├── requirements.txt
├── assets/
│   └── hf_linet_architecture.png
├── config.py                  # HFLINetConfig dataclass (all hyperparameters)
├── net.py                     # Complete model (HaarDWT/IWT, Φ_E, Ψ, CFM, Φ_D, HFLINet)
├── losses.py                  # ReconLoss (Phase I), UnifiedFusionLoss U2, latent_decomp_loss
├── dataset.py                 # Harvard-AANLIB paired dataloader + dihedral augmentation
├── train.py                   # Two-phase FP32 training script
├── test_MIF.py                # Inference script for CT-MRI / PET-MRI / SPECT-MRI
├── utils/
│   ├── img_utils.py           # RGB tensor <-> PNG I/O
│   └── profile.py             # Parameters, GFLOPs, latency, FPS, peak VRAM profiler
├── models/
│   └── HF-LINet.pth           # Pretrained weights (2,699,779 params)
├── test_img/                  # Sample test pairs (CT-MRI, PET-MRI, SPECT-MRI)
├── runs/                      # Training runs grouped by device (pc/, colab/, kaggle/, laptop/)
└── results/                   # Inference outputs and benchmark results (bench/, bench_trunc/)
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Inference on Bundled Sample Images

```bash
python test_MIF.py --ckpt models/HF-LINet.pth --test_dir test_img --out_dir results
```

### 2. Inference on Full Harvard-AANLIB Test Set

```bash
python test_MIF.py \
  --ckpt models/HF-LINet.pth \
  --test_dir ../dataset/Harvard-AANLIB/MyDatasets \
  --split test \
  --out_dir results/harvard
```

### 3. Two-Phase Training from Scratch (40 + 80 Epochs, FP32)

```bash
python train.py \
  --data_root ../dataset/Harvard-AANLIB \
  --epochs 120 \
  --phase1_epochs 40 \
  --batch_size 4 \
  --crop_size 128 \
  --lr 1e-4 \
  --enc_dec_lr_mult 0.1 \
  --save_dir runs/hf_linet
```

### 4. Profile Parameters, GFLOPs & Speed

```bash
python utils/profile.py
```

---

## Quantitative Results (Harvard-AANLIB Test Set)

Official checkpoint: `models/HF-LINet.pth`

### HF-LINet Per-Modality Breakdown (15 Runs Multi-Device Mean)

| Modality               |          MLI ↑ |          AG ↑ |         PSNR ↑ |            EN ↑ |            MI ↑ |      FMI_edge ↑ |          QABF ↑ |       MS_SSIM ↑ |          VIFF ↑ |
| ---------------------- | --------------: | -------------: | --------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| **CT–MRI**      |           63.15 |           9.11 |           14.55 |           4.8268 |           2.8636 |           0.8688 |           0.8798 |           0.9308 |           0.4024 |
| **PET–MRI**     |           77.10 |          11.59 |           15.82 |           5.8211 |           3.1884 |           0.8742 |           0.9496 |           0.9469 |           0.5593 |
| **SPECT–MRI**   |           50.75 |           7.07 |           20.75 |           5.3497 |           3.2834 |           0.8870 |           0.9298 |           0.9641 |           0.6068 |
| **Overall Mean** | **63.67** | **9.26** | **17.04** | **5.3325** | **3.1118** | **0.8767** | **0.9197** | **0.9473** | **0.5228** |

### Top-10 Comparison (Overall Mean, 72 Pairs)

| Rank | Model                     | Year |          MLI ↑ |          AG ↑ |         PSNR ↑ |            EN ↑ |            MI ↑ |      FMI_edge ↑ |          QABF ↑ |       MS_SSIM ↑ |          VIFF ↑ |
| ---: | ------------------------- | ---: | --------------: | -------------: | --------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
|    1 | **HF-LINet (Ours)** |  --- |           63.67 |           9.26 |           17.04 |           5.3325 |           3.1118 | **0.8767** | **0.9197** |           0.9473 |           0.5228 |
|    2 | GeSeNet                   | 2023 |           67.26 |           8.88 |           16.95 |           5.5657 |           3.1604 |           0.8646 |           0.8926 |           0.9340 |           0.5101 |
|    3 | MFS-Fusion                | 2026 |           66.52 |           8.64 |           17.20 |           5.1118 |           3.3681 |           0.8711 |           0.8809 |           0.9461 |           0.5362 |
|    4 | CMMDL                     | 2026 |           71.23 | **9.29** |           15.89 |           5.5848 |           3.0570 |           0.8651 |           0.9024 |           0.9284 |           0.5342 |
|    5 | TSFI-Fusion               | 2025 |           72.91 |           8.14 |           15.80 | **5.7549** |           3.3576 |           0.8600 |           0.8523 |           0.9376 |           0.5406 |
|    6 | MMIF-CDDFuse              | 2023 |           64.26 |           8.88 | **18.97** |           5.1167 | **3.7255** |           0.8698 |           0.8887 |           0.9197 |           0.4768 |
|    7 | Diff-IF                   | 2024 |           66.21 |           9.18 |           17.44 |           4.9466 |           3.6800 |           0.8743 |           0.8964 |           0.9182 |           0.4908 |
|    8 | WaveFusion                | 2025 |           67.54 |           8.82 |           17.00 |           5.5417 |           3.2138 |           0.8696 |           0.9076 |           0.9297 |           0.5096 |
|    9 | SFMFusion                 | 2025 | **74.43** |           8.47 |           15.28 |           5.5636 |           3.3494 |           0.8638 |           0.8505 |           0.9298 |           0.5590 |
|   10 | MMIF-INet                 | 2025 |           66.62 |           9.14 |           16.09 |           5.2268 |           2.9487 |           0.8617 |           0.8829 | **0.9476** | **0.5805** |

#### HF-LINet Component Breakdown

| Component                            |                   Parameters |            Share |          GFLOPs |
| ------------------------------------ | ---------------------------: | ---------------: | --------------: |
| Shared Encoder $\Phi_E$ (2 passes) |                       37,888 |             1.4% |       2.47 × 2 |
| Latent Dual-Stream Core $\Psi$     |                    2,619,840 |            97.0% |           24.63 |
| Decoder $\Phi_D$                   |                       42,051 |             1.6% |            2.75 |
| **Total**                      | **2,699,779 (2.700M)** | **100.0%** | **32.30** |
