"""
Dataset Loader for Multimodal Medical Image Fusion (Harvard-AANLIB)
===================================================================
Supports paired CT-MRI, PET-MRI, and SPECT-MRI folders organized as:
    <data_root>/MyDatasets/<TASK>/<split>/MRI/*.png
    <data_root>/MyDatasets/<TASK>/<split>/<OTHER>/*.png
or directly under `<data_root>/<TASK>/<split>/...`.
"""

import os
import random
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

TASK_MODALITY_MAP = {
    "PET-MRI": "PET",
    "SPECT-MRI": "SPECT",
    "CT-MRI": "CT",
}

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def random_dihedral(img1: Image.Image, img2: Image.Image) -> Tuple[Image.Image, Image.Image]:
    """Synchronized random dihedral augmentation (8 symmetries)."""
    mode = random.randrange(8)
    if mode >= 4:
        img1 = TF.hflip(img1)
        img2 = TF.hflip(img2)
        mode -= 4
    angle = mode * 90
    if angle:
        img1 = TF.rotate(img1, angle)
        img2 = TF.rotate(img2, angle)
    return img1, img2


class PairedTransform:
    """Synchronized spatial crop + dihedral augmentation for registered image pairs."""

    def __init__(self, crop_size: Optional[int] = 128, is_train: bool = True):
        self.crop_size = crop_size
        self.is_train = is_train

    def __call__(self, img1: Image.Image, img2: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_train and self.crop_size is not None:
            w, h = img1.size
            if w > self.crop_size and h > self.crop_size:
                top = random.randint(0, h - self.crop_size)
                left = random.randint(0, w - self.crop_size)
                img1 = TF.crop(img1, top, left, self.crop_size, self.crop_size)
                img2 = TF.crop(img2, top, left, self.crop_size, self.crop_size)
            img1, img2 = random_dihedral(img1, img2)
        elif self.crop_size is not None:
            img1 = TF.center_crop(img1, (self.crop_size, self.crop_size))
            img2 = TF.center_crop(img2, (self.crop_size, self.crop_size))
        return TF.to_tensor(img1), TF.to_tensor(img2)


def resolve_dataset_root(data_root: str) -> str:
    """Resolve either `<root>/MyDatasets` or `<root>` directly."""
    candidate = os.path.join(data_root, "MyDatasets")
    return candidate if os.path.isdir(candidate) else data_root


class MedicalFusionDataset(Dataset):
    """Paired multimodal medical image dataset."""

    def __init__(
        self,
        data_root: str,
        tasks: Tuple[str, ...] = ("PET-MRI", "SPECT-MRI", "CT-MRI"),
        split: str = "train",
        crop_size: Optional[int] = 128,
        preload_ram: bool = False,
    ):
        self.pairs: List[dict] = []
        self.preload_ram = preload_ram
        self.transform = PairedTransform(crop_size=crop_size, is_train=(split == "train"))

        root = resolve_dataset_root(data_root)
        for task in tasks:
            other_mod = TASK_MODALITY_MAP.get(task, task.split("-")[0])
            mri_dir = os.path.join(root, task, split, "MRI")
            other_dir = os.path.join(root, task, split, other_mod)
            if not (os.path.isdir(mri_dir) and os.path.isdir(other_dir)):
                continue

            mri_files = {f for f in os.listdir(mri_dir) if f.lower().endswith(IMAGE_EXTS)}
            other_files = {f for f in os.listdir(other_dir) if f.lower().endswith(IMAGE_EXTS)}
            for fname in sorted(mri_files & other_files):
                p_mri = os.path.join(mri_dir, fname)
                p_other = os.path.join(other_dir, fname)
                if preload_ram:
                    self.pairs.append(
                        {
                            "mri": Image.open(p_mri).convert("RGB"),
                            "other": Image.open(p_other).convert("RGB"),
                            "task": task,
                            "name": fname,
                        }
                    )
                else:
                    self.pairs.append(
                        {
                            "p_mri": p_mri,
                            "p_other": p_other,
                            "task": task,
                            "name": fname,
                        }
                    )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        item = self.pairs[idx]
        if self.preload_ram:
            im_mri = item["mri"].copy()
            im_other = item["other"].copy()
        else:
            im_mri = Image.open(item["p_mri"]).convert("RGB")
            im_other = Image.open(item["p_other"]).convert("RGB")
        t_mri, t_other = self.transform(im_mri, im_other)
        return t_mri, t_other, item["task"], item["name"]


def create_dataloader(
    data_root: str,
    tasks: Tuple[str, ...] = ("PET-MRI", "SPECT-MRI", "CT-MRI"),
    split: str = "train",
    batch_size: int = 4,
    crop_size: Optional[int] = 128,
    num_workers: int = 4,
    preload_ram: bool = True,
) -> DataLoader:
    ds = MedicalFusionDataset(
        data_root=data_root,
        tasks=tasks,
        split=split,
        crop_size=crop_size,
        preload_ram=preload_ram,
    )
    if len(ds) == 0:
        raise FileNotFoundError(
            f"No paired images found under '{data_root}' for tasks={tasks}, split='{split}'."
        )
    is_train = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(is_train and len(ds) > batch_size),
    )
