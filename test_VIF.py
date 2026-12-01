"""
Inference Script for HF-LINet (Visible-Infrared Image Fusion: MSRS)
===================================================================
Fuses registered Infrared (ir/) + Visible (vi/) image pairs and saves RGB PNGs.

Usage:
    python test_VIF.py
    python test_VIF.py --ckpt models/HF-LINet_VIF.pth --test_dir ../dataset/MSRS/test --out_dir results/msrs
"""

import argparse
import os
import time
from typing import Tuple

import torch

from dataset import IMAGE_EXTS
from net import build_hflinet
from test_MIF import load_weights
from utils.img_utils import load_rgb_tensor, save_rgb_tensor


def resolve_vif_dirs(test_dir: str, split: str) -> Tuple[str, str]:
    """Return (ir_dir, vi_dir) supporting <test_dir>/<split>/ir|vi or flat <test_dir>/ir|vi."""
    candidates = []
    if split:
        candidates.append((os.path.join(test_dir, split, "ir"), os.path.join(test_dir, split, "vi")))
    candidates.append((os.path.join(test_dir, "ir"), os.path.join(test_dir, "vi")))
    for ir_dir, vi_dir in candidates:
        if os.path.isdir(ir_dir) and os.path.isdir(vi_dir):
            return ir_dir, vi_dir
    raise FileNotFoundError(f"VIF ir/vi folders not found under '{test_dir}' (split='{split}').")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="HF-LINet Visible-Infrared Image Fusion Inference")
    parser.add_argument("--ckpt", type=str, default="models/HF-LINet_VIF.pth", help="Path to HF-LINet VIF checkpoint")
    parser.add_argument("--test_dir", type=str, default="test_img/MSRS", help="Directory containing ir/ and vi/")
    parser.add_argument("--split", type=str, default="", help="Optional split subfolder (e.g. 'test')")
    parser.add_argument("--out_dir", type=str, default="output/MSRS", help="Output directory for fused PNGs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_hflinet().to(device)
    load_weights(model, args.ckpt, device)
    model.eval()
    print(f"Loaded HF-LINet ({sum(p.numel() for p in model.parameters()):,} params) from {args.ckpt} on {device}")

    ir_dir, vi_dir = resolve_vif_dirs(args.test_dir, args.split)
    ir_files = {f for f in os.listdir(ir_dir) if f.lower().endswith(IMAGE_EXTS)}
    vi_files = {f for f in os.listdir(vi_dir) if f.lower().endswith(IMAGE_EXTS)}
    common = sorted(ir_files & vi_files)
    if not common:
        raise FileNotFoundError(f"No matching ir/vi filenames in '{ir_dir}' / '{vi_dir}'.")

    os.makedirs(args.out_dir, exist_ok=True)
    total = 0
    t_start = time.time()
    for fname in common:
        t_ir = load_rgb_tensor(os.path.join(ir_dir, fname), device=device)
        t_vi = load_rgb_tensor(os.path.join(vi_dir, fname), device=device)
        fused = model.fuse(t_ir, t_vi)
        stem = os.path.splitext(fname)[0]
        save_rgb_tensor(fused, os.path.join(args.out_dir, f"{stem}.png"))
        total += 1

    elapsed = time.time() - t_start
    print(f"  [MSRS] Fused {total} pairs -> {args.out_dir}")
    print(f"Done: {total} images in {elapsed:.2f}s ({(elapsed / max(total, 1)) * 1000:.1f} ms/img incl. I/O)")


if __name__ == "__main__":
    main()
