"""OpenCV-based preprocessing, trimap remapping, augmentation, and postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch


@dataclass
class ResizePadMeta:
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    target_size: int

    def to_dict(self) -> dict[str, int]:
        return {
            "orig_h": int(self.orig_h),
            "orig_w": int(self.orig_w),
            "resized_h": int(self.resized_h),
            "resized_w": int(self.resized_w),
            "pad_top": int(self.pad_top),
            "pad_bottom": int(self.pad_bottom),
            "pad_left": int(self.pad_left),
            "pad_right": int(self.pad_right),
            "target_size": int(self.target_size),
        }


def read_image_rgb(path: str) -> np.ndarray | None:
    """Read image via OpenCV and normalize to 3-channel RGB uint8."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def read_trimap_raw(path: str) -> np.ndarray | None:
    """Read raw trimap mask via OpenCV preserving exact integer label values."""
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask


def remap_trimap(raw_mask: np.ndarray) -> np.ndarray:
    """Map raw trimap (1=fg, 2=bg, 3=ignore) to training IDs (1=fg, 0=bg, 255=ignore)."""
    mapped = np.full(raw_mask.shape, 255, dtype=np.uint8)
    mapped[raw_mask == 1] = 1
    mapped[raw_mask == 2] = 0
    mapped[raw_mask == 3] = 255
    return mapped


def compute_resize_pad_meta(orig_h: int, orig_w: int, target_size: int) -> ResizePadMeta:
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    resized_w = max(1, int(round(orig_w * scale)))
    resized_h = max(1, int(round(orig_h * scale)))
    pad_w = target_size - resized_w
    pad_h = target_size - resized_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    return ResizePadMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        resized_h=resized_h,
        resized_w=resized_w,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
        target_size=target_size,
    )


def resize_and_pad_image(
    image_rgb: np.ndarray,
    target_size: int = 384,
    pad_value: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, ResizePadMeta]:
    orig_h, orig_w = image_rgb.shape[:2]
    meta = compute_resize_pad_meta(orig_h, orig_w, target_size)
    interp = cv2.INTER_AREA if (meta.resized_w < orig_w or meta.resized_h < orig_h) else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (meta.resized_w, meta.resized_h), interpolation=interp)
    padded = cv2.copyMakeBorder(
        resized,
        meta.pad_top,
        meta.pad_bottom,
        meta.pad_left,
        meta.pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=list(pad_value),
    )
    return padded, meta


def resize_and_pad_pair(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    target_size: int = 384,
    image_pad_value: tuple[int, int, int] = (0, 0, 0),
    mask_pad_value: int = 255,
) -> tuple[np.ndarray, np.ndarray, ResizePadMeta]:
    padded_img, meta = resize_and_pad_image(
        image_rgb, target_size=target_size, pad_value=image_pad_value
    )
    resized_mask = cv2.resize(
        mask, (meta.resized_w, meta.resized_h), interpolation=cv2.INTER_NEAREST
    )
    padded_mask = cv2.copyMakeBorder(
        resized_mask,
        meta.pad_top,
        meta.pad_bottom,
        meta.pad_left,
        meta.pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=int(mask_pad_value),
    )
    return padded_img, padded_mask, meta


def augment_train_pair(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply geometric and photometric OpenCV augmentations on training pairs only."""
    img = image_rgb.copy()
    msk = mask.copy()

    if rng.random() < float(aug_cfg.get("horizontal_flip_prob", 0.5)):
        img = cv2.flip(img, 1)
        msk = cv2.flip(msk, 1)

    if rng.random() < float(aug_cfg.get("scale_shift_prob", 0.3)):
        h, w = img.shape[:2]
        s_min, s_max = aug_cfg.get("scale_range", [0.9, 1.1])
        scale = float(rng.uniform(s_min, s_max))
        tx = float(rng.uniform(-0.05 * w, 0.05 * w))
        ty = float(rng.uniform(-0.05 * h, 0.05 * h))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        img = cv2.warpAffine(
            img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        msk = cv2.warpAffine(
            msk, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255
        )

    if rng.random() < float(aug_cfg.get("brightness_contrast_prob", 0.35)):
        b_lim = float(aug_cfg.get("brightness_limit", 0.12))
        c_lim = float(aug_cfg.get("contrast_limit", 0.12))
        alpha = float(1.0 + rng.uniform(-c_lim, c_lim))
        beta = float(rng.uniform(-b_lim, b_lim) * 255.0)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return img, msk


def normalize_image_to_tensor(
    image_rgb: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    img_f = image_rgb.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (img_f - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1)).copy()
    return torch.from_numpy(chw)


def unpad_and_resize_prob(prob_map: np.ndarray, meta: ResizePadMeta) -> np.ndarray:
    """Remove padding from model probability map and resize back to original (H, W)."""
    cropped = prob_map[
        meta.pad_top : meta.pad_top + meta.resized_h,
        meta.pad_left : meta.pad_left + meta.resized_w,
    ]
    if cropped.shape[0] == meta.orig_h and cropped.shape[1] == meta.orig_w:
        return cropped.astype(np.float32)
    return cv2.resize(
        cropped.astype(np.float32),
        (meta.orig_w, meta.orig_h),
        interpolation=cv2.INTER_LINEAR,
    )


def prob_to_binary_mask(
    prob_orig: np.ndarray,
    threshold: float = 0.50,
    morph_close_kernel: int = 0,
    morph_open_kernel: int = 0,
) -> np.ndarray:
    """Threshold original-resolution foreground probabilities to 0/255 uint8 mask."""
    mask = ((prob_orig >= threshold).astype(np.uint8)) * 255
    if morph_close_kernel and morph_close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_kernel, morph_close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    if morph_open_kernel and morph_open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_kernel, morph_open_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def create_overlay_rgb(
    image_rgb: np.ndarray,
    binary_mask_255: np.ndarray,
    color_rgb: tuple[int, int, int] = (16, 210, 120),
    alpha: float = 0.42,
    draw_contour: bool = True,
) -> np.ndarray:
    """Render foreground overlay and optional contour on original RGB image using OpenCV."""
    overlay = image_rgb.copy()
    fg = binary_mask_255 > 0
    if np.any(fg):
        tint = np.zeros_like(image_rgb, dtype=np.uint8)
        tint[:, :] = color_rgb
        blended = cv2.addWeighted(image_rgb, 1.0 - alpha, tint, alpha, 0.0)
        overlay[fg] = blended[fg]
        if draw_contour:
            contours, _ = cv2.findContours(
                binary_mask_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, (255, 255, 255), thickness=2)
    return overlay
