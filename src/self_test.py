"""Project-specific verification tests required before full training (Section 4)."""

from __future__ import annotations

import numpy as np
import torch

from src.model import ResNet34UNet, SegmentationLoss
from src.preprocessing import remap_trimap, resize_and_pad_pair, unpad_and_resize_prob
from src.utils import save_json


def run_self_tests(out_json: str = "outputs/artifacts/data/self_test.json") -> dict:
    results = {}

    # 1. Trimap remap check across all 3 source values (1->1, 2->0, 3->255)
    raw = np.array([[1, 2, 3], [3, 1, 2]], dtype=np.uint8)
    mapped = remap_trimap(raw)
    expected = np.array([[1, 0, 255], [255, 1, 0]], dtype=np.uint8)
    assert np.array_equal(mapped, expected), f"Remap mismatch: {mapped}"
    results["trimap_remap_3_values"] = "passed"

    # 2. Portrait & Landscape resize + cv2.copyMakeBorder + unpad alignment
    for label, (h, w) in [("portrait", (320, 180)), ("landscape", (180, 320))]:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        msk = np.full((h, w), 2, dtype=np.uint8)
        msk[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 1
        msk[:10, :] = 3
        remapped = remap_trimap(msk)
        p_img, p_msk, meta = resize_and_pad_pair(img, remapped, target_size=384)
        assert p_img.shape == (384, 384, 3)
        assert p_msk.shape == (384, 384)
        # Verify padding regions strictly hold ignore=255
        if meta.pad_top > 0:
            assert np.all(p_msk[: meta.pad_top, :] == 255)
        if meta.pad_bottom > 0:
            assert np.all(p_msk[384 - meta.pad_bottom :, :] == 255)
        if meta.pad_left > 0:
            assert np.all(p_msk[:, : meta.pad_left] == 255)
        if meta.pad_right > 0:
            assert np.all(p_msk[:, 384 - meta.pad_right :] == 255)

        prob_back = unpad_and_resize_prob((p_msk == 1).astype(np.float32), meta)
        assert prob_back.shape == (h, w)
        # Center should remain foreground > 0.9, outer corner background < 0.1
        assert prob_back[h // 2, w // 2] > 0.9
        assert prob_back[h - 1, w - 1] < 0.1
        results[f"resize_pad_roundtrip_{label}"] = "passed"

    # 3. All-ignore sample / batch finite loss and gradient check
    model = ResNet34UNet(num_classes=2, pretrained=False)
    for loss_name, crit in [
        ("ce", SegmentationLoss(ce_weight=1.0, dice_weight=0.0, ignore_index=255)),
        ("ce_dice", SegmentationLoss(ce_weight=1.0, dice_weight=1.0, ignore_index=255)),
    ]:
        x = torch.randn(2, 3, 64, 64)
        # Sample 0: all-ignore (255); Sample 1: all-ignore (255)
        y_all_ignore = torch.full((2, 64, 64), 255, dtype=torch.long)
        model.zero_grad()
        logits = model(x)
        loss_ign, _ = crit(logits, y_all_ignore)
        assert torch.isfinite(loss_ign), f"All-ignore loss not finite for {loss_name}"
        loss_ign.backward()

        # Mixed batch: sample 0 all-ignore, sample 1 valid fg+bg
        y_mixed = torch.full((2, 64, 64), 255, dtype=torch.long)
        y_mixed[1, :32, :] = 1
        y_mixed[1, 32:, :] = 0
        model.zero_grad()
        logits2 = model(x)
        loss_mix, _ = crit(logits2, y_mixed)
        assert torch.isfinite(loss_mix), f"Mixed batch loss not finite for {loss_name}"
        loss_mix.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {loss_name}"
        results[f"all_ignore_and_mixed_finite_{loss_name}"] = "passed"

    save_json(results, out_json)
    return results
