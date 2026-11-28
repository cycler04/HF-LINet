# HF-LINet: High-Frequency Enhanced Latent Invertible Network

Official standalone PyTorch implementation of **HF-LINet** for Multimodal Medical Image Fusion (CT–MRI, PET–MRI, SPECT–MRI).

## Overview

HF-LINet lifts invertible multi-scale wavelet fusion from 3-channel RGB pixel space into a **C = 32** latent feature space:

```
I_A (MRI), I_B (CT/PET/SPECT) [B, 3, H, W]
  └─► Shared ConvRes Encoder Φ_E (3 → 32, 2 ResBlocks) ──► F_A, F_B [B, 32, H, W]
        └─► Latent Dual-Stream Invertible Core Ψ (3-stage Haar DWT/IWT)
              ├─► LL Stream (C = 32):   IB-LL × (2, 1, 1), ResNet-Bottleneck (n=64, m=16)
              ├─► HF Stream (3C = 96):  IB-HF × (2, 1, 1), ResNet-Bottleneck (n=96, m=16)
              ├─► Subband-Isolated CFM: 1×1 sigmoid convex gates (LL: 64→32, HF: 192→96)
              └─► Top-Down Haar IWT Synthesis with 1×1 skip convolutions
        └─► ConvRes Decoder Φ_D (32 → 16 → 3, 2 ResBlocks, Sigmoid) ──► I_F [B, 3, H, W]
```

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
├── config.py                  # HFLINetConfig dataclass (all hyperparameters)
├── net.py                     # Complete model (HaarDWT/IWT, Φ_E, Ψ, CFM, Φ_D, HFLINet)
├── losses.py                  # ReconLoss (Phase I), UnifiedFusionLoss U2, latent_decomp_loss
├── dataset.py                 # Harvard-AANLIB paired dataloader + dihedral augmentation
├── train.py                   # Two-phase FP32 training script
├── test_MIF.py                # Inference script for CT-MRI / PET-MRI / SPECT-MRI
├── utils/
│   ├── img_utils.py           # RGB tensor <-> PNG I/O
│   └── profile.py             # Parameters, GFLOPs, latency, FPS, peak VRAM profiler
├── tools/
│   ├── convert_exp06_ckpt.py  # Converts Exp06/07 EncINetDec checkpoints -> HF-LINet.pth
│   └── verify_parity.py       # Verifies exact numerical parity (0.00e+00 max diff)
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

Official checkpoint: `models/HF-LINet.pth` (converted from `job_E1_conv_c32_u2_noeca_color_full_l1_fp32`, verified bit-exact parity `max|Δ| = 0.00e+00`).

| Modality | SSIM ↑ | MS-SSIM ↑ | VIFF ↑ | MI ↑ | EN ↑ | SCD ↑ | Qabf ↑ | Nabf ↓ | SD ↑ | SF ↑ | AG ↑ | PSNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CT–MRI** | 0.6614 | 0.9321 | 0.4048 | 2.8689 | 4.8284 | 1.3934 | 0.8788 | 0.0203 | 78.15 | 37.39 | 9.06 | 14.56 |
| **PET–MRI** | 0.6173 | 0.9474 | 0.5615 | 3.1815 | 5.8175 | 1.2038 | 0.9495 | 0.0136 | 85.49 | 35.20 | 11.60 | 15.80 |
| **SPECT–MRI** | 0.6103 | 0.9644 | 0.6067 | 3.2686 | 5.3437 | 1.4941 | 0.9297 | 0.0252 | 62.82 | 22.41 | 7.07 | 20.85 |
| **Overall Mean** | **0.6297** | **0.9479** | **0.5243** | **3.1064** | **5.3299** | **1.3638** | **0.9193** | **0.0197** | **75.49** | **31.67** | **9.25** | **17.07** |

### Complexity & Efficiency (FP32, 256×256)

| Component | Parameters | Share |
|---|---:|---:|
| Shared Encoder $\Phi_E$ | 37,888 | 1.4% |
| Latent Dual-Stream Core $\Psi$ | 2,619,840 | 97.0% |
| Decoder $\Phi_D$ | 42,051 | 1.6% |
| **Total** | **2,699,779 (2.700M)** | **100.0%** |
