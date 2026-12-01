"""
Inference Script for HF-LINet (Multimodal Medical Image Fusion)
===============================================================
Fuses registered MRI + CT / PET / SPECT image pairs and saves RGB PNGs.

Usage:
    # Run on bundled sample pairs in test_img/
    python test_MIF.py

    # Run on full Harvard-AANLIB test set
    python test_MIF.py --test_dir ../dataset/Harvard-AANLIB/MyDatasets --split test --out_dir results/harvard
"""

import argparse
import os
import time
from typing import List, Tuple

import torch

from dataset import IMAGE_EXTS, TASK_MODALITY_MAP
from net import build_hflinet
from utils.img_utils import load_rgb_tensor, save_rgb_tensor


def find_task_dirs(test_dir: str, tasks: Tuple[str, ...], split: str) -> List[Tuple[str, str, str]]:
    """Return list of (task, mri_dir, other_dir) supporting both `test_img/<TASK>` and `<root>/<TASK>/<split>`."""
    found = []
    for task in tasks:
        other = TASK_MODALITY_MAP.get(task, task.split("-")[0])
        candidates = []
        if split:
            candidates.append((os.path.join(test_dir, task, split, "MRI"), os.path.join(test_dir, task, split, other)))
        candidates.append((os.path.join(test_dir, task, "MRI"), os.path.join(test_dir, task, other)))
        for mri_dir, other_dir in candidates:
            if os.path.isdir(mri_dir) and os.path.isdir(other_dir):
                found.append((task, mri_dir, other_dir))
                break
    return found


def load_weights(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=True)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="HF-LINet Multimodal Medical Image Fusion Inference")
    parser.add_argument("--ckpt", type=str, default="models/HF-LINet_MIF.pth", help="Path to HF-LINet MIF checkpoint")
    parser.add_argument("--test_dir", type=str, default="test_img/Harvard", help="Directory containing CT-MRI / PET-MRI / SPECT-MRI")
    parser.add_argument("--split", type=str, default="", help="Optional split subfolder (e.g. 'test' for Harvard-AANLIB)")
    parser.add_argument("--tasks", nargs="+", default=["CT-MRI", "PET-MRI", "SPECT-MRI"])
    parser.add_argument("--out_dir", type=str, default="output/Harvard", help="Output directory for fused PNGs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_hflinet().to(device)
    load_weights(model, args.ckpt, device)
    model.eval()
    print(f"Loaded HF-LINet ({sum(p.numel() for p in model.parameters()):,} params) from {args.ckpt} on {device}")

    task_dirs = find_task_dirs(args.test_dir, tuple(args.tasks), args.split)
    if not task_dirs:
        raise FileNotFoundError(f"No modality folders found under '{args.test_dir}' (tasks={args.tasks}, split='{args.split}').")

    total_imgs = 0
    t_start = time.time()
    for task, mri_dir, other_dir in task_dirs:
        out_task_dir = os.path.join(args.out_dir, task)
        os.makedirs(out_task_dir, exist_ok=True)

        mri_files = {f for f in os.listdir(mri_dir) if f.lower().endswith(IMAGE_EXTS)}
        other_files = {f for f in os.listdir(other_dir) if f.lower().endswith(IMAGE_EXTS)}
        common = sorted(mri_files & other_files)

        for fname in common:
            t_mri = load_rgb_tensor(os.path.join(mri_dir, fname), device=device)
            t_other = load_rgb_tensor(os.path.join(other_dir, fname), device=device)
            fused = model.fuse(t_mri, t_other)
            stem = os.path.splitext(fname)[0]
            save_rgb_tensor(fused, os.path.join(out_task_dir, f"{stem}.png"))
            total_imgs += 1

        print(f"  [{task}] Fused {len(common)} pairs -> {out_task_dir}")

    elapsed = time.time() - t_start
    print(f"Done: {total_imgs} images in {elapsed:.2f}s ({(elapsed / max(total_imgs, 1)) * 1000:.1f} ms/img incl. I/O)")


if __name__ == "__main__":
    main()
