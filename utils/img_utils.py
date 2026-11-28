"""Image I/O utilities for HF-LINet."""

import os
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF


def load_rgb_tensor(path: str, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Load an image file as a [1, 3, H, W] float32 tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    return TF.to_tensor(img).unsqueeze(0).to(device)


def save_rgb_tensor(tensor: torch.Tensor, path: str) -> None:
    """Save a [1, 3, H, W] or [3, H, W] tensor in [0, 1] as an 8-bit RGB PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    arr = (arr * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)
