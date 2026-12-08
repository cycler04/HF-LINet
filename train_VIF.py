"""
MSRS infrared-visible training entry point for HF-LINet.
"""

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict

import torch

from config import HFLINetConfig
from dataset import create_vif_dataloader
from net import build_hflinet
from train_MIF import (
    SummaryWriter,
    seed_everything,
    train_phase1,
    train_phase2,
)


def parse_args() -> HFLINetConfig:
    cfg = HFLINetConfig()
    parser = argparse.ArgumentParser(description="Train HF-LINet for MSRS IR-visible fusion")
    parser.add_argument("--data_root", type=str, default="../dataset/MSRS")
    parser.add_argument("--save_dir", type=str, default="runs/hf_linet_vif")
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--phase1_epochs", type=int, default=cfg.phase1_epochs)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--crop_size", type=int, default=cfg.crop_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--enc_dec_lr_mult", type=float, default=cfg.enc_dec_lr_mult)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    parser.add_argument("--no_preload", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    args = parser.parse_args()

    cfg.data_root = args.data_root
    cfg.save_dir = args.save_dir
    cfg.epochs = args.epochs
    cfg.phase1_epochs = args.phase1_epochs
    cfg.batch_size = args.batch_size
    cfg.crop_size = args.crop_size
    cfg.lr = args.lr
    cfg.enc_dec_lr_mult = args.enc_dec_lr_mult
    cfg.num_workers = args.num_workers
    cfg.preload_ram = not args.no_preload
    cfg.use_amp = args.use_amp
    cfg.seed = args.seed
    return cfg


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg.save_dir, exist_ok=True)
    ckpt_dir = os.path.join(cfg.save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    model = build_hflinet(cfg).to(device)
    model.init_weights(init_scale=cfg.init_scale)
    print(
        f"HF-LINet VIF initialized on {device} | "
        f"Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    loader = create_vif_dataloader(
        data_root=cfg.data_root,
        split="train",
        batch_size=cfg.batch_size,
        crop_size=cfg.crop_size,
        num_workers=cfg.num_workers,
        preload_ram=cfg.preload_ram,
    )
    print(f"Loaded {len(loader.dataset)} IR-VI training pairs")

    writer = SummaryWriter(log_dir=os.path.join(cfg.save_dir, "tb"))
    history: Dict[str, list] = {"phase1": [], "phase2": []}
    if cfg.phase1_epochs > 0:
        train_phase1(model, loader, cfg, device, writer, ckpt_dir, history)
    if cfg.epochs > cfg.phase1_epochs:
        train_phase2(model, loader, cfg, device, writer, ckpt_dir, history)

    with open(os.path.join(cfg.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    writer.close()
    print(f"\nVIF training complete. Checkpoints saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
