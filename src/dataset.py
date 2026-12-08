"""PyTorch Dataset using OpenCV preprocessing and prepared trimap masks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing import (
    augment_train_pair,
    normalize_image_to_tensor,
    read_image_rgb,
    read_trimap_raw,
    resize_and_pad_pair,
)


class PetTrimapDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cfg: dict[str, Any],
        is_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.is_train = is_train
        self.seed = seed
        pp = cfg["preprocessing"]
        self.input_size = int(pp["input_size"])
        self.img_pad_val = tuple(int(x) for x in pp["image_pad_value"])
        self.mask_pad_val = int(pp["mask_pad_value"])
        self.mean = tuple(float(x) for x in pp["imagenet_mean"])
        self.std = tuple(float(x) for x in pp["imagenet_std"])
        self.aug_cfg = pp.get("train_augmentation", {})

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img = read_image_rgb(row["image_path"])
        if img is None:
            raise RuntimeError(f"Failed to read image: {row['image_path']}")
        mask = read_trimap_raw(row["prepared_mask_path"])
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {row['prepared_mask_path']}")

        if self.is_train:
            rng = np.random.default_rng(self.seed + idx + int(torch.randint(0, 1_000_000, (1,)).item()))
            img, mask = augment_train_pair(img, mask, self.aug_cfg, rng)

        padded_img, padded_mask, meta = resize_and_pad_pair(
            img,
            mask,
            target_size=self.input_size,
            image_pad_value=self.img_pad_val,
            mask_pad_value=self.mask_pad_val,
        )
        img_tensor = normalize_image_to_tensor(padded_img, mean=self.mean, std=self.std)
        mask_tensor = torch.from_numpy(padded_mask.astype(np.int64))

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "image_id": str(row["image_id"]),
            "image_path": str(row["image_path"]),
            "prepared_mask_path": str(row["prepared_mask_path"]),
            "species": str(row["species"]),
            "breed": str(row["breed"]),
            "meta": meta.to_dict(),
        }
