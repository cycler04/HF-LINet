"""
HF-LINet: High-Frequency Enhanced Latent Invertible Network
===========================================================
Self-contained PyTorch implementation of HF-LINet for Multimodal Medical Image
Fusion (CT-MRI, PET-MRI, SPECT-MRI).

Pipeline:
    I_A, I_B in [0, 1]^(3 x H x W)
      -> Reflect pad to multiple of 8
      -> Shared ConvRes Encoder Phi_E (3 -> C=32, 2 residual blocks)
      -> 3-Stage Latent Dual-Stream Core Psi:
           * Parameter-free Haar DWT -> LL (C=32) and HF = [HL, LH, HH] (3C=96)
           * Invertible affine coupling blocks on LL (K = [2, 1, 1], ResNet-Bottleneck
             subnets, n=64, m=16, zero-init tail)
           * High-Frequency Detail Enhancement Module (HFDEM, mid=96, 2 ResBlocks,
             zero-init tail) on HF
           * Per-subband isolated 1x1 sigmoid Component Fusion Module (CFM)
           * Top-down Haar IWT synthesis with 3x3 residual skip convolutions
      -> ConvRes Decoder Phi_D (C=32 -> 16 -> 3, 2 residual blocks, Sigmoid)
      -> Crop back to (H, W) -> I_F in [0, 1]^(3 x H x W)

Total parameters (default C=32): 2,649,827.
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


# =============================================================================
# 1. Parameter-Free 2D Haar Wavelet Transform (DWT / IWT)
# =============================================================================


class HaarDWT(nn.Module):
    """2D Discrete Haar Wavelet Transform: [B, C, H, W] -> [B, 4C, H/2, W/2]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        x_ll = x1 + x2 + x3 + x4
        x_hl = -x1 - x2 + x3 + x4
        x_lh = -x1 + x2 - x3 + x4
        x_hh = x1 - x2 - x3 + x4

        return torch.cat((x_ll, x_hl, x_lh, x_hh), dim=1)


class HaarIWT(nn.Module):
    """2D Inverse Discrete Haar Wavelet Transform: [B, 4C, H, W] -> [B, C, 2H, 2W]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c_all, h, w = x.shape
        c = c_all // 4
        x_ll = x[:, 0:c, :, :]
        x_hl = x[:, c : 2 * c, :, :]
        x_lh = x[:, 2 * c : 3 * c, :, :]
        x_hh = x[:, 3 * c : 4 * c, :, :]

        x1 = (x_ll - x_hl - x_lh + x_hh) / 2.0
        x2 = (x_ll - x_hl + x_lh - x_hh) / 2.0
        x3 = (x_ll + x_hl - x_lh - x_hh) / 2.0
        x4 = (x_ll + x_hl + x_lh + x_hh) / 2.0

        out = torch.zeros((b, c, h * 2, w * 2), dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = x1
        out[:, :, 1::2, 0::2] = x2
        out[:, :, 0::2, 1::2] = x3
        out[:, :, 1::2, 1::2] = x4
        return out


# =============================================================================
# 2. Lightweight Convolutional Encoder & Decoder (Phi_E, Phi_D)
# =============================================================================


class ConvResBlock(nn.Module):
    """Two-layer 3x3 residual block preserving spatial resolution and channel width."""

    def __init__(self, dim: int, bias: bool = True):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class LatentEncoder(nn.Module):
    """Weight-shared latent encoder Phi_E: [B, 3, H, W] -> [B, C, H, W]."""

    def __init__(self, in_channels: int = 3, dim: int = 32, num_blocks: int = 2, bias: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.Sequential(*[ConvResBlock(dim, bias=bias) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x))


class LatentDecoder(nn.Module):
    """Latent decoder Phi_D: [B, C, H, W] -> [B, 3, H, W] in [0, 1]."""

    def __init__(self, out_channels: int = 3, dim: int = 32, num_blocks: int = 2, bias: bool = True):
        super().__init__()
        self.blocks = nn.Sequential(*[ConvResBlock(dim, bias=bias) for _ in range(num_blocks)])
        mid_dim = max(dim // 2, out_channels)
        self.output = nn.Sequential(
            nn.Conv2d(dim, mid_dim, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid_dim, out_channels, kernel_size=3, stride=1, padding=1, bias=bias),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.output(self.blocks(feat)))


# =============================================================================
# 3. Dual-Stream Invertible Coupling Blocks with ResNet-Bottleneck Subnets
# =============================================================================


class ResBottleneckSubnet(nn.Module):
    """ResNet-Bottleneck subnetwork (f, r, g) inside each affine coupling block.

    Structure:
        head 3x3 (in_c -> nf) -> LeakyReLU
        -> residual: conv1 1x1 (nf -> mid_c) -> LeakyReLU
                     -> conv2 3x3 (mid_c -> mid_c) -> LeakyReLU
                     -> conv3 1x1 (mid_c -> nf)
        -> skip add -> LeakyReLU -> tail 3x3 (nf -> out_c) [zero-initialized]
    """

    def __init__(
        self,
        in_c: int,
        out_c: int,
        nf: int = 64,
        mid_c: int = 16,
        bias: bool = True,
    ):
        super().__init__()
        self.head = nn.Conv2d(in_c, nf, kernel_size=3, stride=1, padding=1, bias=bias)
        self.conv1 = nn.Conv2d(nf, mid_c, kernel_size=1, stride=1, padding=0, bias=bias)
        self.conv2 = nn.Conv2d(mid_c, mid_c, kernel_size=3, stride=1, padding=1, bias=bias)
        self.conv3 = nn.Conv2d(mid_c, nf, kernel_size=1, stride=1, padding=0, bias=bias)
        self.tail = nn.Conv2d(nf, out_c, kernel_size=3, stride=1, padding=1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Zero-init exit layer so each coupling block starts as an identity mapping
        init.zeros_(self.tail.weight)
        if self.tail.bias is not None:
            init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lrelu(self.head(x))
        res = self.lrelu(self.conv1(h))
        res = self.lrelu(self.conv2(res))
        res = self.conv3(res)
        return self.tail(self.lrelu(h + res))


class AffineCouplingBlock(nn.Module):
    """Invertible affine coupling block operating across two modalities.

    Forward:
        y1 = x1 + f(x2)
        y2 = x2 * exp(clamp * (2 * sigmoid(r(y1)) - 1)) + g(y1)
    Inverse (rev=True):
        x2 = (y2 - g(y1)) / exp(clamp * (2 * sigmoid(r(y1)) - 1))
        x1 = y1 - f(x2)
    """

    def __init__(
        self,
        in_1: int,
        in_2: int,
        nf: int,
        mid_c: int = 16,
        clamp: float = 2.0,
    ):
        super().__init__()
        self.split_len1 = in_1
        self.split_len2 = in_2
        self.clamp = clamp

        self.r = ResBottleneckSubnet(in_1, in_2, nf=nf, mid_c=mid_c)
        self.g = ResBottleneckSubnet(in_1, in_2, nf=nf, mid_c=mid_c)
        self.f = ResBottleneckSubnet(in_2, in_1, nf=nf, mid_c=mid_c)

    def _scale(self, s: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.clamp * 2.0 * (torch.sigmoid(s) - 0.5))

    def forward(self, x: torch.Tensor, rev: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        x1 = x.narrow(1, 0, self.split_len1)
        x2 = x.narrow(1, self.split_len1, self.split_len2)

        if not rev:
            y1 = x1 + self.f(x2)
            y2 = self._scale(self.r(y1)) * x2 + self.g(y1)
        else:
            y2 = (x2 - self.g(x1)) / self._scale(self.r(x1))
            y1 = x1 - self.f(y2)

        return y1, y2


class HFDEMResBlock(nn.Module):
    """Residual block for non-invertible High-Frequency Detail Enhancement Module (no ECA)."""

    def __init__(self, channels: int = 96):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.lrelu(self.conv1(x)))


class HFDEMBlock(nn.Module):
    """High-Frequency Detail Enhancement Module (HFDEM) with zero-initialized tail."""

    def __init__(self, in_channels: int = 192, mid_channels: int = 96, num_res_blocks: int = 2):
        super().__init__()
        self.head = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.blocks = nn.ModuleList([HFDEMResBlock(channels=mid_channels) for _ in range(num_res_blocks)])
        self.tail = nn.Conv2d(mid_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=True)
        init.zeros_(self.tail.weight)
        if self.tail.bias is not None:
            init.zeros_(self.tail.bias)

    def forward(self, x_hf: torch.Tensor) -> torch.Tensor:
        h = self.lrelu(self.head(x_hf))
        for blk in self.blocks:
            h = blk(h)
        return x_hf + self.tail(h)


# =============================================================================
# 4. Component Fusion Module (CFM) & 3-Stage Latent Core (Psi)
# =============================================================================


class ComponentFusionModule(nn.Module):
    """Subband-isolated 1x1 sigmoid convex gating for LL and HF streams."""

    def __init__(self, c: int = 32):
        super().__init__()
        self.gate_lf = nn.Conv2d(2 * c, c, kernel_size=1, stride=1, padding=0)
        self.gate_hf = nn.Conv2d(6 * c, 3 * c, kernel_size=1, stride=1, padding=0)

    def forward(
        self,
        lf1: torch.Tensor,
        lf2: torch.Tensor,
        hf1: torch.Tensor,
        hf2: torch.Tensor,
    ) -> torch.Tensor:
        w_lf = torch.sigmoid(self.gate_lf(torch.cat((lf1, lf2), dim=1)))
        fused_lf = w_lf * lf1 + (1.0 - w_lf) * lf2

        w_hf = torch.sigmoid(self.gate_hf(torch.cat((hf1, hf2), dim=1)))
        fused_hf = w_hf * hf1 + (1.0 - w_hf) * hf2

        return torch.cat((fused_lf, fused_hf), dim=1)


class LatentDualStreamCore(nn.Module):
    """3-stage Haar wavelet dual-stream invertible core Psi."""

    def __init__(
        self,
        c: int = 32,
        block_num: Tuple[int, int, int] = (2, 1, 1),
        ll_nf: int = 64,
        hf_nf: int = 96,
        mid_c: int = 16,
        clamp: float = 2.0,
    ):
        super().__init__()
        self.c = c
        self.dwt = HaarDWT()
        self.iwt = HaarIWT()

        def _make_stage(n_blocks: int) -> nn.Module:
            stage = nn.Module()
            stage.ll_blocks = nn.ModuleList(
                [
                    AffineCouplingBlock(in_1=c, in_2=c, nf=ll_nf, mid_c=mid_c, clamp=clamp)
                    for _ in range(n_blocks)
                ]
            )
            stage.hf_dem = HFDEMBlock(in_channels=6 * c, mid_channels=hf_nf, num_res_blocks=2)
            return stage

        self.stage1_blocks = _make_stage(block_num[0])
        self.stage2_blocks = _make_stage(block_num[1])
        self.stage3_blocks = _make_stage(block_num[2])

        self.cfm1 = ComponentFusionModule(c=c)
        self.cfm2 = ComponentFusionModule(c=c)
        self.cfm3 = ComponentFusionModule(c=c)

        self.up_conv1 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1)
        self.up_conv2 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1)

    def _run_stage(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        stage: nn.Module,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.c
        d1 = self.dwt(x1)
        d2 = self.dwt(x2)
        lf1, hf1 = d1[:, 0:c, :, :], d1[:, c : 4 * c, :, :]
        lf2, hf2 = d2[:, 0:c, :, :], d2[:, c : 4 * c, :, :]

        cur_lf = torch.cat((lf1, lf2), dim=1)
        for blk in stage.ll_blocks:
            lf1, lf2 = blk(cur_lf)
            cur_lf = torch.cat((lf1, lf2), dim=1)

        hf_enh = stage.hf_dem(torch.cat((hf1, hf2), dim=1))
        hf1, hf2 = hf_enh[:, 0 : 3 * c, :, :], hf_enh[:, 3 * c : 6 * c, :, :]

        return lf1, lf2, hf1, hf2

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        return_bands: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        c = self.c

        # 3-stage dual-stream wavelet coupling
        lf1_s1, lf2_s1, hf1_s1, hf2_s1 = self._run_stage(f1, f2, self.stage1_blocks)
        lf1_s2, lf2_s2, hf1_s2, hf2_s2 = self._run_stage(lf1_s1, lf2_s1, self.stage2_blocks)
        lf1_s3, lf2_s3, hf1_s3, hf2_s3 = self._run_stage(lf1_s2, lf2_s2, self.stage3_blocks)

        # Top-down isolated subband fusion and Haar IWT synthesis
        fused_s3 = self.cfm3(lf1_s3, lf2_s3, hf1_s3, hf2_s3)
        iwt_s3 = self.iwt(fused_s3)

        fused_s2 = self.cfm2(lf1_s2, lf2_s2, hf1_s2, hf2_s2)
        fused_s2 = torch.cat(
            (fused_s2[:, 0:c, :, :] + self.up_conv2(iwt_s3), fused_s2[:, c:, :, :]), dim=1
        )
        iwt_s2 = self.iwt(fused_s2)

        fused_s1 = self.cfm1(lf1_s1, lf2_s1, hf1_s1, hf2_s1)
        fused_s1 = torch.cat(
            (fused_s1[:, 0:c, :, :] + self.up_conv1(iwt_s2), fused_s1[:, c:, :, :]), dim=1
        )
        out = self.iwt(fused_s1)

        if return_bands:
            bands = {"lf1": lf1_s1, "lf2": lf2_s1, "hf1": hf1_s1, "hf2": hf2_s1}
            return out, bands
        return out


# =============================================================================
# 5. Full HF-LINet Model
# =============================================================================


class HFLINet(nn.Module):
    """HF-LINet: High-Frequency Enhanced Latent Invertible Network."""

    def __init__(
        self,
        img_channels: int = 3,
        latent_dim: int = 32,
        enc_blocks: int = 2,
        dec_blocks: int = 2,
        block_num: Tuple[int, int, int] = (2, 1, 1),
        ll_nf: int = 64,
        hf_nf: int = 96,
        mid_c: int = 16,
        clamp: float = 2.0,
    ):
        super().__init__()
        self.img_channels = img_channels
        self.latent_dim = latent_dim

        self.encoder = LatentEncoder(in_channels=img_channels, dim=latent_dim, num_blocks=enc_blocks)
        self.core = LatentDualStreamCore(
            c=latent_dim,
            block_num=block_num,
            ll_nf=ll_nf,
            hf_nf=hf_nf,
            mid_c=mid_c,
            clamp=clamp,
        )
        self.decoder = LatentDecoder(out_channels=img_channels, dim=latent_dim, num_blocks=dec_blocks)

    @staticmethod
    def _pad_to_8(x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, h, w

    def init_weights(self, init_scale: float = 0.02) -> None:
        """Initialize layers and zero-initialize coupling and HFDEM exit layers."""
        std = init_scale if init_scale > 0 else 0.02
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    init.zeros_(m.bias)

        for m in self.core.modules():
            if isinstance(m, (ResBottleneckSubnet, HFDEMBlock)):
                init.zeros_(m.tail.weight)
                if m.tail.bias is not None:
                    init.zeros_(m.tail.bias)

    def enc_dec_parameters(self):
        yield from self.encoder.parameters()
        yield from self.decoder.parameters()

    def core_parameters(self):
        yield from self.core.parameters()

    def reconstruct(self, img: torch.Tensor) -> torch.Tensor:
        """Phase-I autoencoder reconstruction: Phi_D(Phi_E(img))."""
        return self.decoder(self.encoder(img))

    def fuse(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        return_bands: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Fuse a pair of registered RGB images in [0, 1]."""
        a_pad, orig_h, orig_w = self._pad_to_8(img_a)
        b_pad, _, _ = self._pad_to_8(img_b)

        fa = self.encoder(a_pad)
        fb = self.encoder(b_pad)

        if return_bands:
            f_fused, bands = self.core(fa, fb, return_bands=True)
        else:
            f_fused = self.core(fa, fb, return_bands=False)
            bands = None

        fused = self.decoder(f_fused)[:, :, :orig_h, :orig_w]
        if return_bands:
            return fused, bands
        return fused

    def forward(
        self,
        x: torch.Tensor,
        return_bands: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Standard forward interface: x = cat([img_a, img_b], dim=1) -> fused [B, 3, H, W]."""
        c = self.img_channels
        return self.fuse(x[:, :c, :, :], x[:, c : 2 * c, :, :], return_bands=return_bands)


def build_hflinet(cfg=None) -> HFLINet:
    """Build HF-LINet from an HFLINetConfig (or default thesis hyperparameters)."""
    if cfg is None:
        return HFLINet()
    return HFLINet(
        img_channels=cfg.img_channels,
        latent_dim=cfg.latent_dim,
        enc_blocks=cfg.enc_blocks,
        dec_blocks=cfg.dec_blocks,
        block_num=cfg.block_num,
        ll_nf=cfg.ll_nf,
        hf_nf=cfg.hf_nf,
        mid_c=cfg.mid_c,
        clamp=cfg.clamp,
    )
