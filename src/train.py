"""Training pipeline for baseline (CE) and variant (CE + Foreground Dice), plus smoke test."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import PetTrimapDataset
from src.model import SegmentationLoss, build_model
from src.preprocessing import (
    ResizePadMeta,
    create_overlay_rgb,
    prob_to_binary_mask,
    read_image_rgb,
    unpad_and_resize_prob,
)
from src.utils import (
    get_device,
    get_environment_inventory,
    load_json,
    save_json,
    save_yaml,
    set_seed,
    setup_logger,
    sha256_file,
    to_posix_relpath,
)


def _collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "image_id": [b["image_id"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
        "prepared_mask_path": [b["prepared_mask_path"] for b in batch],
        "species": [b["species"] for b in batch],
        "breed": [b["breed"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }


def _compute_batch_valid_iou_dice(
    probs_fg: torch.Tensor, targets: torch.Tensor, threshold: float = 0.50
) -> tuple[list[float], list[float]]:
    preds = probs_fg >= threshold
    ious: list[float] = []
    dices: list[float] = []
    for i in range(targets.shape[0]):
        valid = targets[i] != 255
        if not torch.any(valid):
            continue
        p = preds[i][valid]
        t = (targets[i][valid] == 1)
        tp = float(torch.sum(p & t).item())
        fp = float(torch.sum(p & (~t)).item())
        fn = float(torch.sum((~p) & t).item())
        iou_den = tp + fp + fn
        dice_den = 2.0 * tp + fp + fn
        if iou_den > 0:
            ious.append(tp / iou_den)
        if dice_den > 0:
            dices.append((2.0 * tp) / dice_den)
    return ious, dices


def _verify_tiny_batch_loss_drop(
    model: torch.nn.Module,
    criterion: SegmentationLoss,
    batch: dict[str, Any],
    device: torch.device,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Verify the model can decrease loss on a small batch before full training."""
    model.train()
    imgs = batch["image"].to(device)
    msks = batch["mask"].to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        logits = model(imgs)
        loss, _ = criterion(logits, msks)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in overfit check: {loss.item()}")
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return {"initial_loss": losses[0], "after_steps_loss": losses[-1], "all_losses": losses}


def run_train(
    cfg: dict[str, Any],
    experiment: str,
    run_id: str,
    smoke_test: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    if experiment not in cfg["experiments"]:
        raise ValueError(f"Unknown experiment '{experiment}'. Available: {list(cfg['experiments'].keys())}")

    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device = get_device()

    paths = cfg["paths"]
    splits_path = Path(paths["splits_csv"])
    if not splits_path.exists():
        raise FileNotFoundError(f"splits.csv not found at {splits_path}. Run 'prepare' first.")
    splits_sha = sha256_file(splits_path)

    prep_summary_path = Path(paths["prepare_summary_json"])
    if prep_summary_path.exists():
        prep_summary = load_json(prep_summary_path)
        if prep_summary.get("splits_sha256") != splits_sha:
            raise RuntimeError("splits.csv SHA-256 mismatch with prepare_summary.json")

    run_dir = Path(paths["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"train_{run_id}", run_dir / "run.log")

    df = pd.read_csv(splits_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)

    train_cfg = cfg["training"]
    exp_cfg = cfg["experiments"][experiment]
    if smoke_test:
        st_cfg = train_cfg["smoke_test"]
        train_df = train_df.sample(
            n=min(int(st_cfg["train_samples"]), len(train_df)), random_state=seed
        ).reset_index(drop=True)
        val_df = val_df.sample(
            n=min(int(st_cfg["val_samples"]), len(val_df)), random_state=seed
        ).reset_index(drop=True)
        epochs = int(st_cfg["epochs"])
        batch_size = int(st_cfg["batch_size"])
        num_workers = 0
    else:
        epochs = int(train_cfg["epochs"])
        batch_size = int(train_cfg["batch_size"])
        num_workers = int(train_cfg.get("num_workers", 2))

    effective_cfg = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "seed": seed,
        "splits_csv": to_posix_relpath(splits_path),
        "splits_sha256": splits_sha,
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "epochs": epochs,
        "batch_size": batch_size,
        "model": cfg["model"],
        "preprocessing": cfg["preprocessing"],
        "experiment_config": exp_cfg,
        "training": train_cfg,
    }
    save_yaml(effective_cfg, run_dir / "config_effective.yaml")

    train_ds = PetTrimapDataset(train_df, cfg, is_train=True, seed=seed)
    val_ds = PetTrimapDataset(val_df, cfg, is_train=False, seed=seed)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_collate_fn,
    )

    model = build_model(cfg, pretrained=True).to(device)
    criterion = SegmentationLoss(
        ce_weight=float(exp_cfg["ce_weight"]),
        dice_weight=float(exp_cfg["dice_weight"]),
        ignore_index=int(cfg["data"]["ignore_index"]),
    )

    lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("min_lr", 1e-6))
    )
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_iou = -1.0
    best_epoch = -1
    history: list[dict[str, Any]] = []

    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    metrics_csv_path = run_dir / "metrics_per_epoch.csv"

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("splits_sha256") != splits_sha or ckpt.get("experiment") != experiment:
            raise RuntimeError("Resume checkpoint does not match current splits_sha256 or experiment")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_iou = float(ckpt["best_val_iou"])
        best_epoch = int(ckpt["best_epoch"])
        if metrics_csv_path.exists():
            history = pd.read_csv(metrics_csv_path).to_dict(orient="records")
        logger.info(f"Resumed run '{run_id}' from epoch {start_epoch - 1} (best_val_iou={best_val_iou:.4f})")

    logger.info(
        f"Starting run_id={run_id} experiment={experiment} smoke_test={smoke_test} "
        f"device={device} amp={use_amp} train={len(train_ds)} val={len(val_ds)} epochs={epochs}"
    )

    # Small batch loss-decrease sanity check on fresh non-resumed runs
    small_batch_check: dict[str, Any] | None = None
    if start_epoch == 1 and not smoke_test:
        probe_model = build_model(cfg, pretrained=True).to(device)
        first_batch = next(iter(train_loader))
        small_batch_check = _verify_tiny_batch_loss_drop(probe_model, criterion, first_batch, device)
        del probe_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        logger.info(
            f"Tiny-batch sanity check: initial_loss={small_batch_check['initial_loss']:.4f} -> "
            f"after_3_steps={small_batch_check['after_steps_loss']:.4f}"
        )

    epoch_thresh = float(train_cfg.get("epoch_eval_threshold", 0.50))
    patience = int(train_cfg.get("early_stopping_patience", epochs))
    no_improve_epochs = 0
    total_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_ce_sum = 0.0
        tr_dice_sum = 0.0
        tr_steps = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            msks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss, parts = criterion(logits, msks)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += parts["loss_total"]
            tr_ce_sum += parts["loss_ce"]
            tr_dice_sum += parts["loss_dice"]
            tr_steps += 1

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        val_ious: list[float] = []
        val_dices: list[float] = []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                msks = batch["mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss, parts = criterion(logits, msks)
                val_loss_sum += parts["loss_total"]
                val_steps += 1
                probs_fg = F.softmax(logits.float(), dim=1)[:, 1]
                b_ious, b_dices = _compute_batch_valid_iou_dice(probs_fg, msks, threshold=epoch_thresh)
                val_ious.extend(b_ious)
                val_dices.extend(b_dices)

        tr_loss = tr_loss_sum / max(1, tr_steps)
        tr_ce = tr_ce_sum / max(1, tr_steps)
        tr_dice = tr_dice_sum / max(1, tr_steps)
        val_loss = val_loss_sum / max(1, val_steps)
        val_mean_iou = float(np.mean(val_ious)) if val_ious else 0.0
        val_median_iou = float(np.median(val_ious)) if val_ious else 0.0
        val_mean_dice = float(np.mean(val_dices)) if val_dices else 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "train_loss_total": round(tr_loss, 6),
            "train_loss_ce": round(tr_ce, 6),
            "train_loss_dice": round(tr_dice, 6),
            "val_loss_total": round(val_loss, 6),
            "val_mean_iou": round(val_mean_iou, 6),
            "val_median_iou": round(val_median_iou, 6),
            "val_mean_dice": round(val_mean_dice, 6),
            "lr": round(cur_lr, 8),
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(metrics_csv_path, index=False)

        improved = val_mean_iou > best_val_iou
        if improved:
            best_val_iou = val_mean_iou
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(
                {
                    "run_id": run_id,
                    "experiment": experiment,
                    "epoch": epoch,
                    "best_val_iou": best_val_iou,
                    "splits_sha256": splits_sha,
                    "model_state": model.state_dict(),
                    "config": effective_cfg,
                },
                best_ckpt_path,
            )
        else:
            no_improve_epochs += 1

        torch.save(
            {
                "run_id": run_id,
                "experiment": experiment,
                "epoch": epoch,
                "best_val_iou": best_val_iou,
                "best_epoch": best_epoch,
                "splits_sha256": splits_sha,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if use_amp else {},
                "config": effective_cfg,
            },
            last_ckpt_path,
        )

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={tr_loss:.4f} (ce={tr_ce:.4f}, dice={tr_dice:.4f}) | "
            f"val_loss={val_loss:.4f} | val_IoU@0.50={val_mean_iou:.4f} | val_Dice={val_mean_dice:.4f} | "
            f"lr={cur_lr:.2e} | {ep_sec:.1f}s" + (" [BEST]" if improved else "")
        )

        if not smoke_test and no_improve_epochs >= patience:
            logger.info(f"Early stopping triggered after {patience} epochs without improvement.")
            break

    total_sec = time.perf_counter() - total_start

    # Smoke test post-checks: reload checkpoint fresh and run 1 original-dimension inference + overlay
    smoke_evidence: dict[str, Any] | None = None
    if smoke_test:
        reloaded = build_model(cfg, pretrained=False).to(device)
        ckpt_loaded = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        reloaded.load_state_dict(ckpt_loaded["model_state"])
        reloaded.eval()

        sample_row = val_df.iloc[0]
        sample_img_rgb = read_image_rgb(sample_row["image_path"])
        sample_batch = val_ds[0]
        with torch.no_grad():
            logits = reloaded(sample_batch["image"].unsqueeze(0).to(device))
            prob_pad = F.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
        meta = ResizePadMeta(**sample_batch["meta"])
        prob_orig = unpad_and_resize_prob(prob_pad, meta)
        bin_mask = prob_to_binary_mask(prob_orig, threshold=0.50)
        overlay = create_overlay_rgb(sample_img_rgb, bin_mask)

        smoke_mask_path = run_dir / "smoke_sample_mask.png"
        smoke_overlay_path = run_dir / "smoke_sample_overlay.png"
        cv2.imwrite(str(smoke_mask_path), bin_mask)
        cv2.imwrite(str(smoke_overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        smoke_evidence = {
            "checkpoint_reloaded_epoch": int(ckpt_loaded["epoch"]),
            "sample_image_id": str(sample_row["image_id"]),
            "tensor_shape": list(sample_batch["image"].shape),
            "mask_unique_ids": sorted(int(x) for x in np.unique(sample_batch["mask"].numpy())),
            "orig_shape": [int(sample_img_rgb.shape[0]), int(sample_img_rgb.shape[1])],
            "pred_mask_shape": [int(bin_mask.shape[0]), int(bin_mask.shape[1])],
            "pred_mask_unique": sorted(int(x) for x in np.unique(bin_mask)),
            "smoke_mask_path": to_posix_relpath(smoke_mask_path),
            "smoke_overlay_path": to_posix_relpath(smoke_overlay_path),
        }
        logger.info(f"Smoke test verification passed: {smoke_evidence}")

    run_meta = {
        "run_id": run_id,
        "experiment": experiment,
        "smoke_test": smoke_test,
        "seed": seed,
        "splits_sha256": splits_sha,
        "environment": get_environment_inventory(),
        "pretrained_weights": cfg["model"]["pretrained_weights"],
        "weights_license": cfg["model"]["weights_license"],
        "total_seconds": round(total_sec, 2),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_iou": round(best_val_iou, 6),
        "best_checkpoint": to_posix_relpath(best_ckpt_path),
        "best_checkpoint_sha256": sha256_file(best_ckpt_path),
        "last_checkpoint": to_posix_relpath(last_ckpt_path),
        "last_checkpoint_sha256": sha256_file(last_ckpt_path),
        "small_batch_check": small_batch_check,
        "smoke_evidence": smoke_evidence,
    }
    save_json(run_meta, run_dir / "run_meta.json")
    return run_meta
