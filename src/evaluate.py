"""Validation threshold selection, protocol freezing, and holdout evaluation in original resolution."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.model import build_model
from src.preprocessing import (
    normalize_image_to_tensor,
    prob_to_binary_mask,
    read_image_rgb,
    read_trimap_raw,
    resize_and_pad_image,
    unpad_and_resize_prob,
)
from src.utils import (
    get_device,
    load_json,
    save_json,
    set_seed,
    sha256_file,
    to_posix_relpath,
)


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return float(num / den)


def _compute_binary_metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    iou = _safe_div(tp, tp + fp + fn)
    dice = _safe_div(2 * tp, 2 * tp + fp + fn)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    return {
        "iou": iou,
        "dice": dice,
        "precision": prec,
        "recall": rec,
    }


def _aggregate_records(df: pd.DataFrame) -> dict[str, Any]:
    valid_iou = df["iou"].dropna()
    valid_dice = df["dice"].dropna()
    tot_tp = int(df["tp"].sum())
    tot_fp = int(df["fp"].sum())
    tot_fn = int(df["fn"].sum())
    tot_valid_px = int(df["valid_pixels"].sum())
    tot_ignore_px = int(df["ignore_pixels"].sum())

    prec = _safe_div(tot_tp, tot_tp + tot_fp)
    rec = _safe_div(tot_tp, tot_tp + tot_fn)
    global_iou = _safe_div(tot_tp, tot_tp + tot_fp + tot_fn)
    global_dice = _safe_div(2 * tot_tp, 2 * tot_tp + tot_fp + tot_fn)

    return {
        "n_images": int(len(df)),
        "valid_iou_count": int(len(valid_iou)),
        "zero_iou_denom_count": int(df["iou"].isna().sum()),
        "valid_dice_count": int(len(valid_dice)),
        "zero_dice_denom_count": int(df["dice"].isna().sum()),
        "mean_iou": float(valid_iou.mean()) if len(valid_iou) > 0 else None,
        "median_iou": float(valid_iou.median()) if len(valid_iou) > 0 else None,
        "mean_dice": float(valid_dice.mean()) if len(valid_dice) > 0 else None,
        "median_dice": float(valid_dice.median()) if len(valid_dice) > 0 else None,
        "micro_precision": prec,
        "micro_recall": rec,
        "micro_iou": global_iou,
        "micro_dice": global_dice,
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "total_valid_pixels": tot_valid_px,
        "total_ignore_pixels": tot_ignore_px,
        "mean_latency_ms": float(df["latency_ms"].mean()) if "latency_ms" in df and len(df) > 0 else None,
    }


def _build_slice_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    species_rows = []
    for sp, sub in df.groupby("species"):
        agg = _aggregate_records(sub)
        species_rows.append(
            {
                "species": sp,
                "n_images": agg["n_images"],
                "zero_iou_denom_count": agg["zero_iou_denom_count"],
                "mean_iou": agg["mean_iou"],
                "median_iou": agg["median_iou"],
                "mean_dice": agg["mean_dice"],
                "median_dice": agg["median_dice"],
                "micro_precision": agg["micro_precision"] if agg["micro_precision"] is not None else "N/A",
                "micro_recall": agg["micro_recall"] if agg["micro_recall"] is not None else "N/A",
                "total_tp": agg["total_tp"],
                "total_fp": agg["total_fp"],
                "total_fn": agg["total_fn"],
            }
        )
    breed_rows = []
    for (sp, br), sub in df.groupby(["species", "breed"]):
        agg = _aggregate_records(sub)
        breed_rows.append(
            {
                "species": sp,
                "breed": br,
                "n_images": agg["n_images"],
                "zero_iou_denom_count": agg["zero_iou_denom_count"],
                "mean_iou": agg["mean_iou"],
                "median_iou": agg["median_iou"],
                "mean_dice": agg["mean_dice"],
                "median_dice": agg["median_dice"],
                "micro_precision": agg["micro_precision"] if agg["micro_precision"] is not None else "N/A",
                "micro_recall": agg["micro_recall"] if agg["micro_recall"] is not None else "N/A",
            }
        )
    return pd.DataFrame(species_rows), pd.DataFrame(breed_rows)


def _evaluate_run_on_split(
    cfg: dict[str, Any],
    ckpt_path: Path,
    split_df: pd.DataFrame,
    thresholds: list[float],
    device: torch.device,
    save_pred_dir: Path | None = None,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    pp = cfg["preprocessing"]
    post = cfg["evaluation"]["postprocess"]
    input_size = int(pp["input_size"])
    img_pad_val = tuple(int(x) for x in pp["image_pad_value"])
    mean = tuple(float(x) for x in pp["imagenet_mean"])
    std = tuple(float(x) for x in pp["imagenet_std"])
    close_k = int(post.get("morph_close_kernel", 0))
    open_k = int(post.get("morph_open_kernel", 0))

    if save_pred_dir is not None:
        save_pred_dir.mkdir(parents=True, exist_ok=True)

    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"

    # Per-threshold accumulators
    per_thresh_rows: dict[float, list[dict[str, Any]]] = {t: [] for t in thresholds}

    for _, row in split_df.iterrows():
        img_rgb = read_image_rgb(row["image_path"])
        gt_mask = read_trimap_raw(row["prepared_mask_path"])
        if img_rgb is None or gt_mask is None:
            raise RuntimeError(f"Missing image or prepared mask for {row['image_id']}")

        t0 = time.perf_counter()
        padded_img, meta = resize_and_pad_image(img_rgb, target_size=input_size, pad_value=img_pad_val)
        tensor = normalize_image_to_tensor(padded_img, mean=mean, std=std).unsqueeze(0).to(device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(tensor)
            prob_pad = F.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
        prob_orig = unpad_and_resize_prob(prob_pad, meta)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        valid = gt_mask != 255
        gt_fg = (gt_mask == 1) & valid
        valid_px = int(np.sum(valid))
        ignore_px = int(np.sum(~valid))

        for t in thresholds:
            bin_mask = prob_to_binary_mask(
                prob_orig,
                threshold=t,
                morph_close_kernel=close_k,
                morph_open_kernel=open_k,
            )
            pred_fg = (bin_mask > 0) & valid
            tp = int(np.sum(pred_fg & gt_fg))
            fp = int(np.sum(pred_fg & (~gt_fg) & valid))
            fn = int(np.sum((~pred_fg) & gt_fg))
            m = _compute_binary_metrics_from_counts(tp, fp, fn)

            pred_path_str = ""
            if save_pred_dir is not None and fixed_threshold is not None and abs(t - fixed_threshold) < 1e-6:
                out_p = save_pred_dir / f"{row['image_id']}.png"
                cv2.imwrite(str(out_p), bin_mask)
                pred_path_str = to_posix_relpath(out_p)

            per_thresh_rows[t].append(
                {
                    "image_id": row["image_id"],
                    "species": row["species"],
                    "breed": row["breed"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "valid_pixels": valid_px,
                    "ignore_pixels": ignore_px,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "iou": m["iou"],
                    "dice": m["dice"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "latency_ms": round(latency_ms, 3),
                    "pred_mask_path": pred_path_str,
                }
            )

    sweep_results = []
    dfs_by_thresh: dict[float, pd.DataFrame] = {}
    for t in thresholds:
        t_df = pd.DataFrame(per_thresh_rows[t])
        dfs_by_thresh[t] = t_df
        agg = _aggregate_records(t_df)
        sweep_results.append({"threshold": round(t, 2), **agg})

    # Choose best threshold: highest mean_iou, tie-break closest to 0.50
    best_sweep = max(
        sweep_results,
        key=lambda r: (
            r["mean_iou"] if r["mean_iou"] is not None else -1.0,
            -abs(r["threshold"] - 0.50),
        ),
    )
    best_t = float(best_sweep["threshold"])
    best_df = dfs_by_thresh[best_t]
    species_df, breed_df = _build_slice_tables(best_df)

    return {
        "run_id": ckpt.get("run_id", ckpt_path.parent.name),
        "experiment": ckpt.get("experiment", ""),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_path": to_posix_relpath(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "best_threshold": best_t,
        "summary": best_sweep,
        "sweep_df": pd.DataFrame(sweep_results),
        "per_image_df": best_df,
        "by_species_df": species_df,
        "by_breed_df": breed_df,
    }


def run_evaluate_validation(cfg: dict[str, Any], run_ids: list[str]) -> dict[str, Any]:
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device = get_device()
    paths = cfg["paths"]

    splits_path = Path(paths["splits_csv"])
    splits_sha = sha256_file(splits_path)
    df = pd.read_csv(splits_path)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)

    sw_cfg = cfg["evaluation"]["threshold_sweep"]
    thresholds = [
        round(float(x), 2)
        for x in np.arange(
            float(sw_cfg["start"]),
            float(sw_cfg["end"]) + 1e-6,
            float(sw_cfg["step"]),
        )
    ]

    candidates = []
    comparators: dict[str, Any] = {}

    for run_id in run_ids:
        run_dir = Path(paths["runs_dir"]) / run_id
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")
        run_meta = load_json(run_dir / "run_meta.json")
        if run_meta.get("splits_sha256") != splits_sha:
            raise RuntimeError(f"splits_sha256 mismatch for run {run_id}")

        res = _evaluate_run_on_split(cfg, ckpt_path, val_df, thresholds, device)
        exp_name = res["experiment"]
        out_dir = Path(paths["evaluation_dir"]) / "validation" / "validation" / exp_name
        out_dir.mkdir(parents=True, exist_ok=True)

        res["sweep_df"].to_csv(out_dir / "threshold_sweep.csv", index=False)
        res["per_image_df"].to_csv(out_dir / "per_image.csv", index=False)
        res["by_species_df"].to_csv(out_dir / "by_species.csv", index=False)
        res["by_breed_df"].to_csv(out_dir / "by_breed.csv", index=False)

        metrics_payload = {
            "phase": "validation",
            "split": "validation",
            "run_id": run_id,
            "experiment": exp_name,
            "checkpoint_path": res["checkpoint_path"],
            "checkpoint_sha256": res["checkpoint_sha256"],
            "checkpoint_epoch": res["checkpoint_epoch"],
            "splits_sha256": splits_sha,
            "selected_threshold": res["best_threshold"],
            "metrics": res["summary"],
        }
        save_json(metrics_payload, out_dir / "metrics.json")

        candidates.append(
            {
                "run_id": run_id,
                "experiment": exp_name,
                "checkpoint_path": res["checkpoint_path"],
                "checkpoint_sha256": res["checkpoint_sha256"],
                "selected_threshold": res["best_threshold"],
                "val_mean_iou": res["summary"]["mean_iou"],
                "val_median_iou": res["summary"]["median_iou"],
                "val_mean_dice": res["summary"]["mean_dice"],
                "val_micro_precision": res["summary"]["micro_precision"],
                "val_micro_recall": res["summary"]["micro_recall"],
                "val_mean_latency_ms": res["summary"]["mean_latency_ms"],
            }
        )
        comparators[exp_name] = {
            "run_id": run_id,
            "experiment": exp_name,
            "checkpoint_path": res["checkpoint_path"],
            "checkpoint_sha256": res["checkpoint_sha256"],
            "threshold": res["best_threshold"],
            "val_mean_iou": res["summary"]["mean_iou"],
            "val_mean_dice": res["summary"]["mean_dice"],
            "val_mean_latency_ms": res["summary"]["mean_latency_ms"],
        }

    # Select winner: highest mean_iou -> closest threshold to 0.50 -> lower latency
    winner = max(
        candidates,
        key=lambda c: (
            c["val_mean_iou"] if c["val_mean_iou"] is not None else -1.0,
            -abs(c["selected_threshold"] - 0.50),
            -(c["val_mean_latency_ms"] if c["val_mean_latency_ms"] is not None else 1e9),
        ),
    )

    comp_path = Path(paths["evaluation_dir"]) / "validation" / "comparison.json"
    save_json({"candidates": candidates, "selected": winner}, comp_path)

    protocol = {
        "protocol_version": cfg["evaluation"].get("evaluator_version", "1.0.0"),
        "splits_csv": to_posix_relpath(splits_path),
        "splits_sha256": splits_sha,
        "eval_split": "holdout",
        "selected_run_id": winner["run_id"],
        "selected_experiment": winner["experiment"],
        "checkpoint_path": winner["checkpoint_path"],
        "checkpoint_sha256": winner["checkpoint_sha256"],
        "threshold": winner["selected_threshold"],
        "selection_criteria": {
            "primary_metric": "val_mean_iou",
            "tie_breaker": cfg["evaluation"]["tie_breaker"],
            "threshold_sweep": cfg["evaluation"]["threshold_sweep"],
        },
        "model": cfg["model"],
        "preprocessing": cfg["preprocessing"],
        "postprocessing": cfg["evaluation"]["postprocess"],
        "comparators": comparators,
    }
    protocol_path = Path(paths["protocol_json"])
    save_json(protocol, protocol_path)
    return protocol


def run_evaluate_holdout(cfg: dict[str, Any], protocol_path: str | Path) -> dict[str, Any]:
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device = get_device()
    paths = cfg["paths"]

    protocol = load_json(protocol_path)
    splits_path = Path(protocol["splits_csv"])
    splits_sha = sha256_file(splits_path)
    if splits_sha != protocol["splits_sha256"]:
        raise RuntimeError(f"splits.csv SHA-256 mismatch vs protocol ({splits_sha} != {protocol['splits_sha256']})")

    df = pd.read_csv(splits_path)
    holdout_df = df[df["split"] == protocol["eval_split"]].reset_index(drop=True)

    results_summary: dict[str, Any] = {}
    for exp_name, comp in protocol["comparators"].items():
        ckpt_path = Path(comp["checkpoint_path"])
        ckpt_sha = sha256_file(ckpt_path)
        if ckpt_sha != comp["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch for {exp_name}")

        thresh = float(comp["threshold"])
        out_dir = Path(paths["evaluation_dir"]) / "holdout" / protocol["eval_split"] / exp_name
        pred_dir = out_dir / "predictions"
        res = _evaluate_run_on_split(
            cfg,
            ckpt_path,
            holdout_df,
            thresholds=[thresh],
            device=device,
            save_pred_dir=pred_dir,
            fixed_threshold=thresh,
        )

        res["per_image_df"].to_csv(out_dir / "per_image.csv", index=False)
        res["by_species_df"].to_csv(out_dir / "by_species.csv", index=False)
        res["by_breed_df"].to_csv(out_dir / "by_breed.csv", index=False)

        metrics_payload = {
            "phase": "holdout",
            "split": protocol["eval_split"],
            "run_id": comp["run_id"],
            "experiment": exp_name,
            "checkpoint_path": comp["checkpoint_path"],
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_epoch": res["checkpoint_epoch"],
            "splits_sha256": splits_sha,
            "threshold": thresh,
            "is_selected_model": exp_name == protocol["selected_experiment"],
            "metrics": res["summary"],
        }
        save_json(metrics_payload, out_dir / "metrics.json")
        results_summary[exp_name] = metrics_payload

    holdout_comp_path = Path(paths["evaluation_dir"]) / "holdout" / "comparison.json"
    save_json({"protocol": to_posix_relpath(protocol_path), "results": results_summary}, holdout_comp_path)
    return results_summary
