"""
Resource Profiler for HF-LINet
==============================
Measures parameters (by component), MACs/GFLOPs (via `thop`), FP32 latency,
FPS, and peak GPU VRAM for a `1 x 6 x 256 x 256` input using the project
hardware protocol: 30 warmup iterations and 100 CUDA-event timed iterations.

Usage:
    python utils/profile.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from net import build_hflinet


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_hflinet().to(device).eval()

    p_enc = sum(p.numel() for p in model.encoder.parameters())
    p_core = sum(p.numel() for p in model.core.parameters())
    p_dec = sum(p.numel() for p in model.decoder.parameters())
    p_tot = p_enc + p_core + p_dec

    print("=== HF-LINet Parameter Breakdown ===")
    print(f"  Encoder (Phi_E): {p_enc:>10,} ({100.0 * p_enc / p_tot:5.1f}%)")
    print(f"  Core    (Psi)  : {p_core:>10,} ({100.0 * p_core / p_tot:5.1f}%)")
    print(f"  Decoder (Phi_D): {p_dec:>10,} ({100.0 * p_dec / p_tot:5.1f}%)")
    print(f"  Total          : {p_tot:>10,} ({p_tot / 1e6:.3f}M)")

    x = torch.randn(1, 6, 256, 256, device=device)

    try:
        from thop import profile

        macs, _ = profile(model, inputs=(x,), verbose=False)
        print(f"\nGFLOPs (MACs @ 256x256): {macs / 1e9:.2f}")
    except ImportError:
        print("\n[Info] Install `thop` to measure MACs/GFLOPs.")

    warmup_runs = 30
    timed_runs = 100
    latencies = []
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            for _ in range(timed_runs):
                starter.record()
                _ = model(x)
                ender.record()
                torch.cuda.synchronize()
                latencies.append(starter.elapsed_time(ender))
            dt_ms = sum(latencies) / len(latencies)
            fps = 1000.0 / dt_ms
            std_ms = torch.tensor(latencies).std(unbiased=True).item()
        else:
            for _ in range(timed_runs):
                t0 = time.perf_counter()
                _ = model(x)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            dt_ms = sum(latencies) / len(latencies)
            fps = 1000.0 / dt_ms
            std_ms = torch.tensor(latencies).std(unbiased=True).item()

        print(
            f"Latency ({device}, FP32, 256x256, 30 warmup + 100 timed): "
            f"{dt_ms:.2f} +/- {std_ms:.2f} ms  ({fps:.1f} FPS)"
        )
        if device.type == "cuda":
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
            print(f"Peak VRAM: {vram_mb:.1f} MB")


if __name__ == "__main__":
    main()
