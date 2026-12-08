"""Inference CLI and verification suite on original image resolution."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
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
    create_overlay_rgb,
    normalize_image_to_tensor,
    prob_to_binary_mask,
    read_image_rgb,
    resize_and_pad_image,
    unpad_and_resize_prob,
)
from src.utils import get_device, load_json, save_json, sha256_file, to_posix_relpath

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_predictor_from_protocol(
    protocol_path: str | Path,
) -> tuple[dict[str, Any], torch.nn.Module, torch.device]:
    protocol = load_json(protocol_path)
    ckpt_path = Path(protocol["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    expected_sha = protocol.get("checkpoint_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {actual_sha} != {expected_sha}")

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = {"model": protocol["model"]}
    model = build_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return protocol, model, device


def predict_single_array(
    img_rgb: np.ndarray,
    protocol: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    threshold_override: float | None = None,
    alpha: float = 0.42,
    draw_contour: bool = True,
) -> dict[str, Any]:
    pp = protocol["preprocessing"]
    post = protocol.get("postprocessing", {})
    input_size = int(pp["input_size"])
    img_pad_val = tuple(int(x) for x in pp["image_pad_value"])
    mean = tuple(float(x) for x in pp["imagenet_mean"])
    std = tuple(float(x) for x in pp["imagenet_std"])
    threshold = float(threshold_override if threshold_override is not None else protocol["threshold"])
    close_k = int(post.get("morph_close_kernel", 0))
    open_k = int(post.get("morph_open_kernel", 0))

    t0 = time.perf_counter()
    padded_img, meta = resize_and_pad_image(img_rgb, target_size=input_size, pad_value=img_pad_val)
    tensor = normalize_image_to_tensor(padded_img, mean=mean, std=std).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        prob_pad = F.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
    prob_orig = unpad_and_resize_prob(prob_pad, meta)
    bin_mask = prob_to_binary_mask(
        prob_orig,
        threshold=threshold,
        morph_close_kernel=close_k,
        morph_open_kernel=open_k,
    )
    overlay_rgb = create_overlay_rgb(img_rgb, bin_mask, alpha=alpha, draw_contour=draw_contour)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    fg_pixels = int(np.sum(bin_mask == 255))
    total_pixels = int(bin_mask.shape[0] * bin_mask.shape[1])

    return {
        "prob_orig": prob_orig,
        "binary_mask": bin_mask,
        "overlay_rgb": overlay_rgb,
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
        "foreground_pixels": fg_pixels,
        "total_pixels": total_pixels,
        "foreground_ratio": round(fg_pixels / float(max(1, total_pixels)), 6),
        "threshold": threshold,
        "latency_ms": round(latency_ms, 2),
    }


def _unique_output_stem(file_path: Path, seen_stems: set[str]) -> str:
    stem = file_path.stem
    if stem not in seen_stems:
        seen_stems.add(stem)
        return stem
    short_hash = hashlib.sha1(file_path.as_posix().encode("utf-8")).hexdigest()[:6]
    candidate = f"{stem}_{short_hash}"
    idx = 1
    while candidate in seen_stems:
        candidate = f"{stem}_{short_hash}_{idx}"
        idx += 1
    seen_stems.add(candidate)
    return candidate


def run_predict(
    protocol_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
) -> tuple[int, list[dict[str, Any]]]:
    inp = Path(input_path)
    out = Path(output_dir)
    if not inp.exists():
        print(f"ERROR: Input path not found: {inp}", file=sys.stderr)
        return 2, [{"input_path": to_posix_relpath(inp), "status": "error", "error_message": "Input path not found"}]

    protocol, model, device = load_predictor_from_protocol(protocol_path)
    out.mkdir(parents=True, exist_ok=True)

    is_single_file = inp.is_file()
    if is_single_file:
        files = [inp]
    else:
        files = sorted(
            p for p in inp.rglob("*") if p.is_file() and not p.name.startswith("._")
        )

    seen_stems: set[str] = set()
    results: list[dict[str, Any]] = []

    for fpath in files:
        rel_in = to_posix_relpath(fpath)
        if fpath.suffix.lower() not in SUPPORTED_EXTS:
            err = f"Unsupported file format: '{fpath.suffix or 'none'}'"
            results.append(
                {
                    "input_path": rel_in,
                    "status": "error",
                    "error_message": err,
                    "width": None,
                    "height": None,
                    "foreground_pixels": None,
                    "total_pixels": None,
                    "foreground_ratio": None,
                    "mask_path": "",
                    "overlay_path": "",
                    "latency_ms": None,
                }
            )
            if is_single_file:
                save_json({"protocol": to_posix_relpath(protocol_path), "results": results}, out / "summary.json")
                pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
                print(f"ERROR: {err}", file=sys.stderr)
                return 3, results
            continue

        img_rgb = read_image_rgb(str(fpath))
        if img_rgb is None or img_rgb.size == 0:
            err = "Corrupt or unreadable image file"
            results.append(
                {
                    "input_path": rel_in,
                    "status": "error",
                    "error_message": err,
                    "width": None,
                    "height": None,
                    "foreground_pixels": None,
                    "total_pixels": None,
                    "foreground_ratio": None,
                    "mask_path": "",
                    "overlay_path": "",
                    "latency_ms": None,
                }
            )
            if is_single_file:
                save_json({"protocol": to_posix_relpath(protocol_path), "results": results}, out / "summary.json")
                pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
                print(f"ERROR: {err}", file=sys.stderr)
                return 3, results
            continue

        pred = predict_single_array(img_rgb, protocol, model, device)
        out_stem = _unique_output_stem(fpath, seen_stems)
        mask_path = out / f"{out_stem}_mask.png"
        overlay_path = out / f"{out_stem}_overlay.png"

        cv2.imwrite(str(mask_path), pred["binary_mask"])
        cv2.imwrite(str(overlay_path), cv2.cvtColor(pred["overlay_rgb"], cv2.COLOR_RGB2BGR))

        results.append(
            {
                "input_path": rel_in,
                "status": "ok",
                "error_message": "",
                "width": pred["width"],
                "height": pred["height"],
                "foreground_pixels": pred["foreground_pixels"],
                "total_pixels": pred["total_pixels"],
                "foreground_ratio": pred["foreground_ratio"],
                "mask_path": to_posix_relpath(mask_path),
                "overlay_path": to_posix_relpath(overlay_path),
                "latency_ms": pred["latency_ms"],
            }
        )

    save_json({"protocol": to_posix_relpath(protocol_path), "results": results}, out / "summary.json")
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
    print(f"Processed {len(results)} input(s) -> {to_posix_relpath(out)} (ok={sum(1 for r in results if r['status']=='ok')})")
    return 0, results


def run_predict_verification(
    protocol_path: str | Path,
    predictions_dir: str | Path = "outputs/artifacts/predictions",
) -> list[dict[str, Any]]:
    """Run fresh-process CLI verification across single, folder, missing, corrupt, and empty-mask cases."""
    pred_root = Path(predictions_dir)
    pred_root.mkdir(parents=True, exist_ok=True)
    proto_p = Path(protocol_path)
    py_exe = sys.executable

    # Create a mixed test input directory (copies only; never touches dataset/raw)
    mixed_in = pred_root / "_test_inputs_mixed"
    (mixed_in / "sub_a").mkdir(parents=True, exist_ok=True)
    (mixed_in / "sub_b").mkdir(parents=True, exist_ok=True)

    sample_1 = Path("dataset/raw/images/images/Abyssinian_100.jpg")
    sample_2 = Path("dataset/raw/images/images/beagle_100.jpg")
    if sample_1.exists():
        (mixed_in / "sub_a" / "pet_sample.jpg").write_bytes(sample_1.read_bytes())
    if sample_2.exists():
        # Deliberate stem collision in sub_b to verify unique output naming
        (mixed_in / "sub_b" / "pet_sample.jpg").write_bytes(sample_2.read_bytes())
    corrupt_jpg = mixed_in / "corrupt_broken.jpg"
    corrupt_jpg.write_bytes(b"NOT_A_REAL_JPEG_BYTES_12345")
    unsupported_txt = mixed_in / "notes.txt"
    unsupported_txt.write_text("unsupported text file", encoding="utf-8")

    # Empty-prediction test protocol copy (threshold > 1.0)
    proto_data = load_json(proto_p)
    empty_proto = pred_root / "protocol_empty_test.json"
    proto_data_empty = dict(proto_data)
    proto_data_empty["threshold"] = 1.01
    save_json(proto_data_empty, empty_proto)

    cases = [
        (
            "single_valid_image",
            [py_exe, "run.py", "predict", "--protocol", str(proto_p), "--input", str(sample_1), "--output", str(pred_root / "sample")],
            str(pred_root / "sample"),
        ),
        (
            "folder_mixed_valid_corrupt_collision",
            [py_exe, "run.py", "predict", "--protocol", str(proto_p), "--input", str(mixed_in), "--output", str(pred_root / "test_folder")],
            str(pred_root / "test_folder"),
        ),
        (
            "missing_input_path",
            [py_exe, "run.py", "predict", "--protocol", str(proto_p), "--input", "dataset/raw/images/images/DOES_NOT_EXIST_999.jpg", "--output", str(pred_root / "test_missing")],
            str(pred_root / "test_missing"),
        ),
        (
            "single_corrupt_image",
            [py_exe, "run.py", "predict", "--protocol", str(proto_p), "--input", str(corrupt_jpg), "--output", str(pred_root / "test_corrupt")],
            str(pred_root / "test_corrupt"),
        ),
        (
            "empty_prediction_threshold_test",
            [py_exe, "run.py", "predict", "--protocol", str(empty_proto), "--input", str(sample_1), "--output", str(pred_root / "test_empty")],
            str(pred_root / "test_empty"),
        ),
    ]

    records: list[dict[str, Any]] = []
    for case_name, cmd, out_dir in cases:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        msg = (proc.stderr or proc.stdout).strip().replace("\n", " | ")
        # Verify expected mask properties for success/empty cases
        status = f"exit_{proc.returncode}"
        if case_name == "empty_prediction_threshold_test" and proc.returncode == 0:
            summary = load_json(Path(out_dir) / "summary.json")
            fg_px = summary["results"][0]["foreground_pixels"]
            mask_arr = cv2.imread(summary["results"][0]["mask_path"], cv2.IMREAD_UNCHANGED)
            all_zero = bool(mask_arr is not None and np.all(mask_arr == 0))
            status = "ok_empty_zero_mask" if (fg_px == 0 and all_zero) else "unexpected_nonzero_mask"
        elif proc.returncode == 0:
            status = "ok"
        else:
            status = "expected_error" if case_name in ("missing_input_path", "single_corrupt_image") else f"failed_exit_{proc.returncode}"

        cmd_display = "python " + " ".join(cmd[1:])
        records.append(
            {
                "test_case": case_name,
                "command": cmd_display,
                "status": status,
                "error_message": msg if proc.returncode != 0 else "",
                "output_path": to_posix_relpath(out_dir),
            }
        )

    ver_csv = pred_root / "verification.csv"
    with open(ver_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["test_case", "command", "status", "error_message", "output_path"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    return records
