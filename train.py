"""
Two-Phase Training Script for HF-LINet
======================================
Phase I  (Epochs 1..40):   Freeze invertible core Psi; train shared Encoder Phi_E
                           and Decoder Phi_D with autoencoder reconstruction loss.
Phase II (Epochs 41..120): Unfreeze Psi; train end-to-end with Unified Fusion Loss
                           (U2) + Latent Decomposition Loss using differential LR
                           (lr for Psi, 0.1 * lr for Phi_E / Phi_D), flat for 20
                           epochs then cosine decay to min_lr = 1e-6.

Example:
    python train.py --data_root ../dataset/Harvard-AANLIB --save_dir runs/hf_linet
    python train.py --init_phase1_ckpt runs/hf_linet/checkpoints/phase1_end.pth --phase1_epochs 0 --epochs 80
"""

import argparse
from dataclasses import asdict
import json
import math
import os
import random
import time
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass
        def add_scalars(self, *args, **kwargs):
            pass
        def add_scalar(self, *args, **kwargs):
            pass
        def close(self):
            pass

from config import HFLINetConfig
from dataset import create_dataloader
from losses import ReconLoss, UnifiedFusionLoss, latent_decomp_loss
from net import HFLINet, build_hflinet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cosine_scheduler(
    optimizer: optim.Optimizer,
    total_epochs: int,
    decay_start: int,
    min_lr_ratio: float,
) -> optim.lr_scheduler.LambdaLR:
    decay_epochs = max(1, total_epochs - decay_start)

    def lr_lambda(ep: int) -> float:
        if ep < decay_start:
            return 1.0
        progress = min(1.0, (ep - decay_start) / float(decay_epochs))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def load_phase1_weights(model: HFLINet, ckpt_path: str, device: torch.device) -> int:
    """Load encoder & decoder tensors from a Phase-I checkpoint."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = raw.get("model_state_dict", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
    ed_sd = {k: v for k, v in sd.items() if k.startswith(("encoder.", "decoder."))}
    missing, unexpected = model.load_state_dict(ed_sd, strict=False)
    non_core_missing = [k for k in missing if not k.startswith("core.")]
    if non_core_missing or unexpected:
        print(f"[Warn] Phase-I load: missing={non_core_missing}, unexpected={unexpected}")
    return len(ed_sd)


def train_phase1(
    model: HFLINet,
    loader,
    cfg: HFLINetConfig,
    device: torch.device,
    writer: SummaryWriter,
    ckpt_dir: str,
    history: Dict[str, list],
) -> None:
    for p in model.enc_dec_parameters():
        p.requires_grad = True
    for p in model.core_parameters():
        p.requires_grad = False

    criterion = ReconLoss(
        coeff_mse_a=cfg.coeff_mse_a,
        coeff_mse_b=cfg.coeff_mse_b,
        coeff_ssim=cfg.coeff_ssim_recon,
        coeff_grad=cfg.coeff_grad_recon,
    ).to(device)

    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        betas=cfg.betas,
        eps=1e-6,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        total_epochs=max(1, cfg.phase1_epochs),
        decay_start=max(1, cfg.phase1_epochs // 2),
        min_lr_ratio=cfg.min_lr / max(cfg.lr, 1e-12),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    print(f"\n=== Phase I: Autoencoder Warmup (Epochs 1..{cfg.phase1_epochs}, lr={cfg.lr:.2e}) ===")
    for epoch in range(1, cfg.phase1_epochs + 1):
        t0 = time.time()
        model.train()
        totals, mses, ssims, grads = [], [], [], []

        for img_a, img_b, _, _ in loader:
            img_a = img_a.to(device, non_blocking=True)
            img_b = img_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and device.type == "cuda")):
                rec_a = model.reconstruct(img_a)
                rec_b = model.reconstruct(img_b)
                loss, stats = criterion(rec_a, img_a, rec_b, img_b)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=cfg.grad_clip
            )
            scaler.step(optimizer)
            scaler.update()

            totals.append(stats["loss_total"])
            mses.append(stats["loss_mse"])
            ssims.append(stats["loss_ssim"])
            grads.append(stats["loss_grad"])

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        m_tot, m_mse, m_ssim, m_grad = map(float, (np.mean(totals), np.mean(mses), np.mean(ssims), np.mean(grads)))
        writer.add_scalars("Phase1/Recon", {"Total": m_tot, "MSE": m_mse, "SSIM": m_ssim, "Grad": m_grad}, epoch)
        writer.add_scalar("Train/LR", lr_now, epoch)
        history["phase1"].append(
            {"epoch": epoch, "loss": m_tot, "mse": m_mse, "ssim": m_ssim, "grad": m_grad, "lr": lr_now}
        )
        print(
            f"[P1 {epoch:3d}/{cfg.phase1_epochs} | {time.time() - t0:.1f}s] "
            f"Loss: {m_tot:.4f} (MSE: {m_mse:.5f}, SSIM: {m_ssim:.4f}, Grad: {m_grad:.4f}) | LR: {lr_now:.2e}"
        )

    p1_path = os.path.join(ckpt_dir, "phase1_end.pth")
    torch.save({"epoch": cfg.phase1_epochs, "phase": 1, "model_state_dict": model.state_dict()}, p1_path)
    print(f"Saved Phase-I checkpoint: {p1_path}")


def train_phase2(
    model: HFLINet,
    loader,
    cfg: HFLINetConfig,
    device: torch.device,
    writer: SummaryWriter,
    ckpt_dir: str,
    history: Dict[str, list],
) -> None:
    for p in model.parameters():
        p.requires_grad = True

    p2_epochs = max(1, cfg.epochs - cfg.phase1_epochs)
    criterion = UnifiedFusionLoss(
        w_int=cfg.w_int,
        w_grad=cfg.w_grad,
        lambda_over=cfg.lambda_over,
        w_ssim=cfg.w_ssim,
        w_color=cfg.w_color,
    ).to(device)

    optimizer = optim.Adam(
        [
            {"params": list(model.core_parameters()), "lr": cfg.lr},
            {"params": list(model.enc_dec_parameters()), "lr": cfg.lr * cfg.enc_dec_lr_mult},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
        eps=1e-6,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        total_epochs=p2_epochs,
        decay_start=cfg.decay_start_p2,
        min_lr_ratio=cfg.min_lr / max(cfg.lr, 1e-12),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    print(
        f"\n=== Phase II: Latent Fusion (Epochs 1..{p2_epochs}, "
        f"core_lr={cfg.lr:.2e}, enc_dec_lr={cfg.lr * cfg.enc_dec_lr_mult:.2e}) ==="
    )
    best_loss = float("inf")
    for p2_ep in range(1, p2_epochs + 1):
        global_ep = cfg.phase1_epochs + p2_ep
        t0 = time.time()
        model.train()
        totals, ints, grads, ssims, colors, decomps = [], [], [], [], [], []

        for img_a, img_b, _, _ in loader:
            img_a = img_a.to(device, non_blocking=True)
            img_b = img_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and device.type == "cuda")):
                fused, bands = model.fuse(img_a, img_b, return_bands=True)
                loss_u2, stats = criterion(fused, img_a, img_b)
                loss_dec = latent_decomp_loss(bands)
                loss = loss_u2 + cfg.w_decomp * loss_dec

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            totals.append(float(loss.item()))
            ints.append(stats["loss_int"])
            grads.append(stats["loss_grad"])
            ssims.append(stats["loss_ssim"])
            colors.append(stats["loss_color"])
            decomps.append(float(loss_dec.item()))

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        m_tot = float(np.mean(totals))
        m_int, m_grad, m_ssim, m_col, m_dec = map(
            float, (np.mean(ints), np.mean(grads), np.mean(ssims), np.mean(colors), np.mean(decomps))
        )
        writer.add_scalars(
            "Phase2/Fusion",
            {"Total": m_tot, "Int": m_int, "Grad": m_grad, "SSIM": m_ssim, "Color": m_col, "Decomp": m_dec},
            global_ep,
        )
        writer.add_scalar("Train/LR", lr_now, global_ep)
        history["phase2"].append(
            {
                "epoch": global_ep,
                "loss": m_tot,
                "int": m_int,
                "grad": m_grad,
                "ssim": m_ssim,
                "color": m_col,
                "decomp": m_dec,
                "lr": lr_now,
            }
        )
        print(
            f"[P2 {p2_ep:3d}/{p2_epochs} | {time.time() - t0:.1f}s] "
            f"Loss: {m_tot:.4f} (Int: {m_int:.4f}, Grad: {m_grad:.4f}, SSIM: {m_ssim:.4f}, "
            f"Col: {m_col:.4f}, Dec: {m_dec:.4f}) | LR: {lr_now:.2e}"
        )

        if m_tot < best_loss:
            best_loss = m_tot
            torch.save(
                {"epoch": global_ep, "loss": m_tot, "model_state_dict": model.state_dict()},
                os.path.join(ckpt_dir, "best.pth"),
            )
        if p2_ep % cfg.save_freq == 0 or p2_ep == p2_epochs:
            torch.save(
                {"epoch": global_ep, "loss": m_tot, "model_state_dict": model.state_dict()},
                os.path.join(ckpt_dir, f"epoch_{global_ep:03d}.pth"),
            )

    torch.save(
        {"epoch": cfg.epochs, "model_state_dict": model.state_dict()},
        os.path.join(ckpt_dir, "last.pth"),
    )


def build_train_arg_parser(
    default_dataset: str = "harvard",
    default_data_root: str = "../dataset/Harvard-AANLIB",
    description: str = "Train HF-LINet (two-phase FP32 training)",
    include_dataset_flag: bool = True,
) -> argparse.ArgumentParser:
    cfg = HFLINetConfig()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_root", type=str, default=default_data_root)
    if include_dataset_flag:
        parser.add_argument("--dataset", type=str, default=default_dataset, choices=["harvard", "msrs"])
    parser.add_argument("--save_dir", type=str, default=cfg.save_dir)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--phase1_epochs", type=int, default=cfg.phase1_epochs)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--crop_size", type=int, default=cfg.crop_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--enc_dec_lr_mult", type=float, default=cfg.enc_dec_lr_mult)
    parser.add_argument("--init_phase1_ckpt", type=str, default=cfg.init_phase1_ckpt)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    parser.add_argument("--no_preload", action="store_true")
    parser.add_argument("--filter_low_contrast", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    return parser


def args_to_config(args: argparse.Namespace, fixed_dataset: str | None = None) -> HFLINetConfig:
    cfg = HFLINetConfig()
    cfg.dataset = fixed_dataset or getattr(args, "dataset", cfg.dataset)
    cfg.data_root = args.data_root
    if cfg.dataset == "msrs" and args.data_root == "../dataset/Harvard-AANLIB":
        cfg.data_root = "../dataset/MSRS"
    cfg.save_dir = args.save_dir
    cfg.epochs = args.epochs
    cfg.phase1_epochs = args.phase1_epochs
    cfg.batch_size = args.batch_size
    cfg.crop_size = args.crop_size
    cfg.lr = args.lr
    cfg.enc_dec_lr_mult = args.enc_dec_lr_mult
    cfg.init_phase1_ckpt = args.init_phase1_ckpt
    cfg.num_workers = args.num_workers
    cfg.preload_ram = not args.no_preload
    if cfg.dataset == "msrs":
        cfg.preload_ram = False
    cfg.use_amp = args.use_amp
    cfg.filter_low_contrast = args.filter_low_contrast
    cfg.seed = args.seed
    return cfg


def parse_args() -> HFLINetConfig:
    cfg = HFLINetConfig()
    parser = build_train_arg_parser(default_dataset=cfg.dataset, default_data_root=cfg.data_root)
    return args_to_config(parser.parse_args())


def run_training(cfg: HFLINetConfig) -> None:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg.save_dir, exist_ok=True)
    ckpt_dir = os.path.join(cfg.save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    model = build_hflinet(cfg).to(device)
    model.init_weights(init_scale=cfg.init_scale)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"HF-LINet initialized on {device} | Parameters: {n_params:,}")

    if cfg.init_phase1_ckpt:
        n_loaded = load_phase1_weights(model, cfg.init_phase1_ckpt, device)
        print(f"Warm-started Encoder/Decoder from {cfg.init_phase1_ckpt} ({n_loaded} tensors)")

    loader = create_dataloader(
        data_root=cfg.data_root,
        tasks=cfg.tasks,
        split="train",
        batch_size=cfg.batch_size,
        crop_size=cfg.crop_size,
        num_workers=cfg.num_workers,
        preload_ram=cfg.preload_ram,
        dataset_type=cfg.dataset,
        filter_low_contrast=cfg.filter_low_contrast,
    )
    print(f"Loaded {len(loader.dataset)} training pairs (dataset={cfg.dataset})")

    writer = SummaryWriter(log_dir=os.path.join(cfg.save_dir, "tb"))
    history: Dict[str, list] = {"phase1": [], "phase2": []}

    if cfg.phase1_epochs > 0:
        train_phase1(model, loader, cfg, device, writer, ckpt_dir, history)
    if cfg.epochs > cfg.phase1_epochs:
        train_phase2(model, loader, cfg, device, writer, ckpt_dir, history)

    with open(os.path.join(cfg.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    writer.close()
    print(f"\nTraining complete. Checkpoints saved to: {ckpt_dir}")


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
