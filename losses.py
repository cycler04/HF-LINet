"""
Loss Functions for HF-LINet
===========================
Pure-PyTorch implementations (no kornia dependency) of:
  - ITU-R BT.601 RGB <-> YCbCr conversion
  - Phase-I Autoencoder Reconstruction Loss (MSE + SSIM + Sobel L1)
  - Phase-II Unified Fusion Loss U2:
        L_U2 = w_int  * ||Y_F - max(Y_A, Y_B)||_1
             + w_grad * mean(ReLU(G_max - G(Y_F)) + lambda_over * ReLU(G(Y_F) - G_max))
             + w_ssim * (1 - SSIM_var(Y_F, Y_A, Y_B))
             + w_color * (||Cb_F - Cb_B||_1 + ||Cr_F - Cr_B||_1)
  - Latent Frequency Decomposition Loss:
        L_dec = cc(HF_A, HF_B)^2 / (1.01 + cc(LL_A, LL_B))
"""

from math import exp
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Color-Space & Differentiable Primitives
# =============================================================================


def rgb2ycbcr(img_rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched ITU-R BT.601 RGB -> (Y, Cb, Cr) for tensors in [0, 1]."""
    r = img_rgb[:, 0:1, :, :]
    g = img_rgb[:, 1:2, :, :]
    b = img_rgb[:, 2:3, :, :]
    y = 0.29900 * r + 0.58700 * g + 0.11400 * b
    cb = -0.16874 * r - 0.33126 * g + 0.50000 * b + 128.0 / 255.0
    cr = 0.50000 * r - 0.41869 * g - 0.08131 * b + 128.0 / 255.0
    return y, cb, cr


class SobelXY(nn.Module):
    """3x3 Sobel gradient magnitude |G_x| + |G_y|."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=torch.float32)
        self.register_buffer("weightx", kx.view(1, 1, 3, 3))
        self.register_buffer("weighty", ky.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        wx = self.weightx.to(dtype=x.dtype).expand(c, 1, 3, 3)
        wy = self.weighty.to(dtype=x.dtype).expand(c, 1, 3, 3)
        gx = F.conv2d(x, wx, padding=1, groups=c)
        gy = F.conv2d(x, wy, padding=1, groups=c)
        return torch.abs(gx) + torch.abs(gy)


def _gaussian_window(window_size: int, channel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = [exp(-((i - window_size // 2) ** 2) / float(2 * 1.5**2)) for i in range(window_size)]
    g1d = torch.tensor(coords, device=device, dtype=dtype)
    g1d = (g1d / g1d.sum()).unsqueeze(1)
    g2d = g1d.mm(g1d.t()).unsqueeze(0).unsqueeze(0)
    return g2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim_2img(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Standard 2-image SSIM similarity in [-1, 1]."""
    c = img1.shape[1]
    win = _gaussian_window(window_size, c, img1.device, img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, win, padding=pad, groups=c)
    mu2 = F.conv2d(img2, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sig1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=c) - mu1_sq
    sig2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=c) - mu2_sq
    sig12 = F.conv2d(img1 * img2, win, padding=pad, groups=c) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2) + 1e-8
    )
    return ssim_map.mean()


def ssim_var_select(
    fused_y: torch.Tensor,
    mri_y: torch.Tensor,
    other_y: torch.Tensor,
    window_size: int = 11,
) -> torch.Tensor:
    """Variance-selected structural SSIM on luminance (selects higher local std)."""
    c = fused_y.shape[1]
    win = _gaussian_window(window_size, c, fused_y.device, fused_y.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(fused_y, win, padding=pad, groups=c)
    mu2 = F.conv2d(mri_y, win, padding=pad, groups=c)
    mu3 = F.conv2d(other_y, win, padding=pad, groups=c)

    sig1_sq = F.conv2d(fused_y * fused_y, win, padding=pad, groups=c) - mu1.pow(2)
    sig2_sq = F.conv2d(mri_y * mri_y, win, padding=pad, groups=c) - mu2.pow(2)
    sig3_sq = F.conv2d(other_y * other_y, win, padding=pad, groups=c) - mu3.pow(2)
    sig12 = F.conv2d(fused_y * mri_y, win, padding=pad, groups=c) - mu1 * mu2
    sig13 = F.conv2d(fused_y * other_y, win, padding=pad, groups=c) - mu1 * mu3

    c2 = 0.03**2
    std2 = torch.sqrt(torch.clamp(sig2_sq, min=1e-8))
    std3 = torch.sqrt(torch.clamp(sig3_sq, min=1e-8))

    s12 = (2.0 * sig12 + c2) / (sig1_sq + sig2_sq + c2)
    s13 = (2.0 * sig13 + c2) / (sig1_sq + sig3_sq + c2)

    return torch.where(torch.abs(std2) >= torch.abs(std3), s12, s13).mean()


def ms_ssim_var_select(
    fused_y: torch.Tensor,
    mri_y: torch.Tensor,
    other_y: torch.Tensor,
    window_size: int = 11,
) -> torch.Tensor:
    """3-scale (1x, 1/2x, 1/4x) variance-selected structural SSIM on luminance."""
    s1 = ssim_var_select(fused_y, mri_y, other_y, window_size=window_size)
    f2 = F.avg_pool2d(fused_y, 2)
    a2 = F.avg_pool2d(mri_y, 2)
    b2 = F.avg_pool2d(other_y, 2)
    s2 = ssim_var_select(f2, a2, b2, window_size=window_size)
    f4 = F.avg_pool2d(f2, 2)
    a4 = F.avg_pool2d(a2, 2)
    b4 = F.avg_pool2d(b2, 2)
    s3 = ssim_var_select(f4, a4, b4, window_size=window_size)
    return 0.5 * s1 + 0.3 * s2 + 0.2 * s3


# =============================================================================
# Phase I: Autoencoder Reconstruction Loss
# =============================================================================


class ReconLoss(nn.Module):
    """Phase-I reconstruction objective: MSE + gamma_ssim * (1-SSIM)/2 + gamma_grad * ||grad||_1."""

    def __init__(
        self,
        coeff_mse_a: float = 1.0,
        coeff_mse_b: float = 1.0,
        coeff_ssim: float = 5.0,
        coeff_grad: float = 5.0,
    ):
        super().__init__()
        self.coeff_mse_a = coeff_mse_a
        self.coeff_mse_b = coeff_mse_b
        self.coeff_ssim = coeff_ssim
        self.coeff_grad = coeff_grad
        self.sobel = SobelXY()

    def _single(self, rec: torch.Tensor, target: torch.Tensor):
        mse = F.mse_loss(rec, target)
        ssim_l = torch.clamp((1.0 - ssim_2img(rec, target)) * 0.5, min=0.0, max=1.0)
        grad_l = F.l1_loss(self.sobel(rec), self.sobel(target))
        return mse + self.coeff_ssim * ssim_l, mse, ssim_l, grad_l

    def forward(
        self,
        rec_a: torch.Tensor,
        img_a: torch.Tensor,
        rec_b: torch.Tensor,
        img_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        la, mse_a, ssim_a, grad_a = self._single(rec_a, img_a)
        lb, mse_b, ssim_b, grad_b = self._single(rec_b, img_b)
        total = self.coeff_mse_a * la + self.coeff_mse_b * lb + self.coeff_grad * (grad_a + grad_b)
        stats = {
            "loss_total": float(total.item()),
            "loss_mse": float((mse_a + mse_b).item() * 0.5),
            "loss_ssim": float((ssim_a + ssim_b).item() * 0.5),
            "loss_grad": float((grad_a + grad_b).item() * 0.5),
        }
        return total, stats


# =============================================================================
# Phase II: Unified Fusion Loss (U2) + Latent Decomposition Loss
# =============================================================================


def correlation_coeff(feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
    """Per-channel Pearson correlation coefficient."""
    eps = torch.finfo(torch.float32).eps
    f1 = feat1.float().reshape(feat1.shape[0], feat1.shape[1], -1)
    f2 = feat2.float().reshape(feat2.shape[0], feat2.shape[1], -1)
    f1 = f1 - f1.mean(dim=-1, keepdim=True)
    f2 = f2 - f2.mean(dim=-1, keepdim=True)
    num = torch.sum(f1 * f2, dim=-1)
    den = eps + torch.sqrt(torch.sum(f1 * f1, dim=-1)) * torch.sqrt(torch.sum(f2 * f2, dim=-1))
    return torch.clamp(num / den, -1.0, 1.0).mean()


def latent_decomp_loss(bands: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Latent LL/HF correlation decomposition loss: cc(HF1, HF2)^2 / (1.01 + cc(LL1, LL2))."""
    cc_lf = correlation_coeff(bands["lf1"], bands["lf2"])
    cc_hf = correlation_coeff(bands["hf1"], bands["hf2"])
    return (cc_hf**2) / (1.01 + cc_lf)


class UnifiedFusionLoss(nn.Module):
    """Unified Fusion Loss (U2) with full L1 Cb/Cr chrominance supervision."""

    def __init__(
        self,
        w_int: float = 1.0,
        w_grad: float = 10.0,
        lambda_over: float = 1.0,
        w_ssim: float = 3.0,
        w_color: float = 1.5,
        use_msssim: bool = True,
    ):
        super().__init__()
        self.w_int = float(w_int)
        self.w_grad = float(w_grad)
        self.lambda_over = float(lambda_over)
        self.w_ssim = float(w_ssim)
        self.w_color = float(w_color)
        self.use_msssim = bool(use_msssim)
        self.sobel = SobelXY()

    def forward(
        self,
        fused: torch.Tensor,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        f_y, f_cb, f_cr = rgb2ycbcr(fused)
        b_y, b_cb, b_cr = rgb2ycbcr(img_b)
        a_y = img_a[:, 0:1, :, :]

        loss_int = F.l1_loss(torch.max(a_y, b_y), f_y)
        g_max = torch.max(self.sobel(a_y), self.sobel(b_y))
        g_f = self.sobel(f_y)
        loss_grad = torch.mean(
            F.relu(g_max - g_f) + self.lambda_over * F.relu(g_f - g_max)
        )
        ssim_fn = ms_ssim_var_select if self.use_msssim else ssim_var_select
        loss_ssim = 1.0 - ssim_fn(f_y, a_y, b_y)
        loss_color = F.l1_loss(f_cb, b_cb) + F.l1_loss(f_cr, b_cr)

        total = (
            self.w_int * loss_int
            + self.w_grad * loss_grad
            + self.w_ssim * loss_ssim
            + self.w_color * loss_color
        )

        stats = {
            "loss_total": float(total.item()),
            "loss_int": float(loss_int.item()),
            "loss_grad": float(loss_grad.item()),
            "loss_ssim": float(loss_ssim.item()),
            "loss_color": float(loss_color.item()),
        }
        return total, stats
