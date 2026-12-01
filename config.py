"""
Configuration for HF-LINet (High-Frequency Enhanced Latent Invertible Network).

All defaults match the proposed model in Chapter 3 of the thesis and the
official trained run (`job_E1_conv_c32_u2_noeca_color_full_l1_fp32`,
2,699,779 trainable parameters).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class HFLINetConfig:
    """Hyperparameters for HF-LINet architecture, loss, and two-phase training."""

    # --- Architecture (2,699,779 parameters at defaults) ---
    img_channels: int = 3
    latent_dim: int = 32                           # C = 32 latent channels
    enc_blocks: int = 2                            # Shared ConvRes encoder blocks
    dec_blocks: int = 2                            # ConvRes decoder blocks
    block_num: Tuple[int, int, int] = (2, 1, 1)    # Dual-stream IBs per wavelet stage
    ll_nf: int = 64                                # LL subnet hidden width (2 * C)
    hf_nf: int = 96                                # HF subnet hidden width (3 * C)
    mid_c: int = 16                                # ResNet-Bottleneck inner width (m = 16)
    clamp: float = 2.0                             # Affine coupling scale clamp c = 2.0

    # --- Phase I: Autoencoder Reconstruction Loss ---
    coeff_mse_a: float = 1.0
    coeff_mse_b: float = 1.0
    coeff_ssim_recon: float = 5.0
    coeff_grad_recon: float = 5.0

    # --- Phase II: Unified Fusion Loss (U2) + Latent Decomposition Loss ---
    w_int: float = 1.0                             # Max-intensity L1 weight
    w_grad: float = 10.0                           # Max-gradient Sobel weight
    lambda_over: float = 1.0                       # Symmetric L1 gradient penalty
    w_ssim: float = 3.0                            # Variance-selected luminance SSIM weight
    w_color: float = 2.0                           # Full L1 Cb/Cr chrominance weight
    w_decomp: float = 2.0                          # Latent LL/HF correlation decomposition weight

    # --- Two-Phase Training Schedule (FP32) ---
    epochs: int = 120                              # Total epochs (40 Phase I + 80 Phase II)
    phase1_epochs: int = 40                        # Autoencoder warmup epochs (core frozen)
    batch_size: int = 4
    crop_size: int = 128
    lr: float = 1e-4                               # Base LR for Phase I and Phase II core
    enc_dec_lr_mult: float = 0.1                   # Differential LR multiplier for Enc/Dec in Phase II
    min_lr: float = 1e-6                           # Cosine decay floor
    decay_start_p2: int = 20                       # Flat LR epochs in Phase II before cosine decay
    betas: Tuple[float, float] = (0.5, 0.999)
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    init_scale: float = 0.02
    seed: int = 42
    use_amp: bool = False                          # Official run uses FP32 full precision

    # --- Dataset & Runtime ---
    dataset: str = "harvard"            # "harvard" or "msrs"
    data_root: str = "../dataset/Harvard-AANLIB"
    tasks: Tuple[str, ...] = ("PET-MRI", "SPECT-MRI", "CT-MRI")
    num_workers: int = 4
    preload_ram: bool = True
    save_dir: str = "runs/hf_linet"
    init_phase1_ckpt: Optional[str] = None         # Optional Phase-I checkpoint to warm-start Phase II
    save_freq: int = 20
