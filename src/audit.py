"""Data audit and deterministic dataset preparation (Stages 2, 3, and 4)."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing import (
    read_image_rgb,
    read_trimap_raw,
    remap_trimap,
    resize_and_pad_pair,
    unpad_and_resize_prob,
)
from src.utils import (
    get_environment_inventory,
    save_json,
    sha256_file,
    to_posix_relpath,
)


def _parse_split_txt(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            stem = parts[0]
            class_id = int(parts[1])
            species_id = int(parts[2])
            breed_id = int(parts[3])
            breed_name = stem.rsplit("_", 1)[0]
            species_name = "Cat" if species_id == 1 else "Dog"
            records[stem] = {
                "image_id": stem,
                "class_id": class_id,
                "species_id": species_id,
                "species": species_name,
                "breed_id": breed_id,
                "breed": breed_name,
            }
    return records


def _check_magic_bytes(path: Path, kind: str) -> bool:
    with open(path, "rb") as f:
        header = f.read(16)
    if kind == "jpg":
        return header.startswith(b"\xff\xd8\xff")
    if kind == "png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    return False


def _get_exif_orientation(path: Path) -> int:
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if exif:
                return int(exif.get(274, 1))
    except Exception:
        pass
    return 1


def _compute_dhash_and_thumb(img_rgb: np.ndarray) -> tuple[int, np.ndarray]:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return bits, thumb.flatten()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _inspect_raw_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    ignore_prefix = data_cfg.get("ignore_prefix", "._")
    min_valid = int(data_cfg.get("min_valid_pixels", 100))
    dhash_thresh = int(data_cfg.get("dhash_hamming_threshold", 2))

    raw_images_dir = Path(paths["raw_images_dir"])
    raw_trimaps_dir = Path(paths["raw_trimaps_dir"])

    list_records = _parse_split_txt(Path(paths["list_file"]))
    trainval_records = _parse_split_txt(Path(paths["trainval_file"]))
    test_records = _parse_split_txt(Path(paths["test_file"]))

    issues: list[dict[str, str]] = []
    appledouble_images = 0
    appledouble_trimaps = 0
    non_jpg_images: list[str] = []
    non_png_trimaps: list[str] = []

    image_stems: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(raw_images_dir.iterdir()):
        if p.name.startswith(ignore_prefix):
            appledouble_images += 1
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() != ".jpg":
            non_jpg_images.append(to_posix_relpath(p))
            issues.append(
                {
                    "sample_id": p.stem,
                    "source": to_posix_relpath(p),
                    "issue_type": "non_jpg_in_images_dir",
                    "decision": "excluded_non_image",
                    "reason": f"Non-JPG file ({p.suffix}) found in raw images directory",
                }
            )
            continue
        image_stems[p.stem].append(p)

    trimap_stems: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(raw_trimaps_dir.iterdir()):
        if p.name.startswith(ignore_prefix):
            appledouble_trimaps += 1
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() != ".png":
            non_png_trimaps.append(to_posix_relpath(p))
            issues.append(
                {
                    "sample_id": p.stem,
                    "source": to_posix_relpath(p),
                    "issue_type": "non_png_in_trimaps_dir",
                    "decision": "excluded_non_mask",
                    "reason": f"Non-PNG file ({p.suffix}) found in raw trimaps directory",
                }
            )
            continue
        trimap_stems[p.stem].append(p)

    duplicate_image_stems = {k: len(v) for k, v in image_stems.items() if len(v) > 1}
    duplicate_trimap_stems = {k: len(v) for k, v in trimap_stems.items() if len(v) > 1}

    only_images = sorted(set(image_stems) - set(trimap_stems))
    only_trimaps = sorted(set(trimap_stems) - set(image_stems))
    for stem in only_images:
        issues.append(
            {
                "sample_id": stem,
                "source": to_posix_relpath(image_stems[stem][0]),
                "issue_type": "missing_trimap_pair",
                "decision": "excluded",
                "reason": "JPG image has no matching PNG trimap",
            }
        )
    for stem in only_trimaps:
        issues.append(
            {
                "sample_id": stem,
                "source": to_posix_relpath(trimap_stems[stem][0]),
                "issue_type": "missing_image_pair",
                "decision": "excluded",
                "reason": "PNG trimap has no matching JPG image",
            }
        )

    paired_stems = sorted(set(image_stems) & set(trimap_stems))
    records: list[dict[str, Any]] = []
    exif_non_default: list[dict[str, Any]] = []
    grayscale_images: list[str] = []
    rgba_images: list[str] = []
    dim_mismatches: list[str] = []
    corrupt_files: list[str] = []
    unexpected_mask_values: list[str] = []
    zero_valid_samples: list[str] = []
    single_class_valid_samples: list[str] = []
    mask_value_sets: Counter[str] = Counter()

    dhashes: list[int] = []
    thumbs: list[np.ndarray] = []

    for stem in paired_stems:
        img_path = image_stems[stem][0]
        msk_path = trimap_stems[stem][0]
        img_rel = to_posix_relpath(img_path)
        msk_rel = to_posix_relpath(msk_path)

        jpg_ok = _check_magic_bytes(img_path, "jpg")
        png_ok = _check_magic_bytes(msk_path, "png")
        if not jpg_ok or not png_ok:
            corrupt_files.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel if not jpg_ok else msk_rel,
                    "issue_type": "invalid_file_signature",
                    "decision": "excluded",
                    "reason": f"Signature check failed (jpg_ok={jpg_ok}, png_ok={png_ok})",
                }
            )
            continue

        raw_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        raw_msk = read_trimap_raw(str(msk_path))
        if raw_img is None or raw_msk is None:
            corrupt_files.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel if raw_img is None else msk_rel,
                    "issue_type": "corrupt_decode",
                    "decision": "excluded",
                    "reason": "OpenCV failed to decode image or trimap",
                }
            )
            continue

        if raw_img.ndim == 2:
            grayscale_images.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel,
                    "issue_type": "grayscale_image_converted",
                    "decision": "repaired_to_rgb",
                    "reason": "Single-channel grayscale image converted to 3-channel RGB",
                }
            )
            img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
            channels = 1
        elif raw_img.shape[2] == 4:
            rgba_images.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel,
                    "issue_type": "rgba_image_converted",
                    "decision": "repaired_to_rgb",
                    "reason": "4-channel image converted to 3-channel RGB",
                }
            )
            img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGRA2RGB)
            channels = 4
        else:
            img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            channels = int(raw_img.shape[2])

        exif_ori = _get_exif_orientation(img_path)
        if exif_ori != 1:
            exif_non_default.append({"image_id": stem, "exif_orientation": exif_ori})
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel,
                    "issue_type": "exif_orientation_non_1",
                    "decision": "kept_raw_pixel_order",
                    "reason": f"EXIF orientation={exif_ori}; raw OpenCV pixel layout matches trimap dimensions",
                }
            )

        ih, iw = img_rgb.shape[:2]
        mh, mw = raw_msk.shape[:2]
        if (ih, iw) != (mh, mw):
            dim_mismatches.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": f"{img_rel} | {msk_rel}",
                    "issue_type": "dimension_mismatch",
                    "decision": "excluded",
                    "reason": f"Image ({iw}x{ih}) != Trimap ({mw}x{mh})",
                }
            )
            continue

        uniq = sorted(int(x) for x in np.unique(raw_msk))
        mask_value_sets[str(uniq)] += 1
        if not set(uniq).issubset({1, 2, 3}):
            unexpected_mask_values.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": msk_rel,
                    "issue_type": "unexpected_mask_values",
                    "decision": "excluded",
                    "reason": f"Trimap contains values outside {{1,2,3}}: {uniq}",
                }
            )
            continue

        fg_pixels = int(np.sum(raw_msk == 1))
        bg_pixels = int(np.sum(raw_msk == 2))
        ignore_pixels = int(np.sum(raw_msk == 3))
        valid_pixels = fg_pixels + bg_pixels

        if valid_pixels < min_valid:
            zero_valid_samples.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": msk_rel,
                    "issue_type": "insufficient_valid_pixels",
                    "decision": "excluded",
                    "reason": f"valid_pixels={valid_pixels} < min_valid_pixels={min_valid}",
                }
            )
            continue

        if fg_pixels == 0 or bg_pixels == 0:
            single_class_valid_samples.append(stem)
            issues.append(
                {
                    "sample_id": stem,
                    "source": msk_rel,
                    "issue_type": "zero_fg_or_bg_pixels",
                    "decision": "kept_with_zero_denom_guard",
                    "reason": f"fg_pixels={fg_pixels}, bg_pixels={bg_pixels}, valid_pixels={valid_pixels}",
                }
            )

        in_trainval = stem in trainval_records
        in_test = stem in test_records
        official_split = "trainval" if in_trainval else ("holdout" if in_test else "outside_official_split")
        if official_split == "outside_official_split":
            issues.append(
                {
                    "sample_id": stem,
                    "source": img_rel,
                    "issue_type": "outside_official_split",
                    "decision": "excluded_from_benchmark",
                    "reason": "Paired sample is not listed in trainval.txt or test.txt",
                }
            )

        meta = trainval_records.get(stem) or test_records.get(stem) or list_records.get(stem)
        if meta is None:
            breed_name = stem.rsplit("_", 1)[0]
            species_name = "Cat" if breed_name[0].isupper() else "Dog"
            species_id = 1 if species_name == "Cat" else 2
            class_id = -1
            breed_id = -1
        else:
            breed_name = meta["breed"]
            species_name = meta["species"]
            species_id = meta["species_id"]
            class_id = meta["class_id"]
            breed_id = meta["breed_id"]

        file_sha = sha256_file(img_path)
        dhash_val, thumb = _compute_dhash_and_thumb(img_rgb)
        dhashes.append(dhash_val)
        thumbs.append(thumb)

        records.append(
            {
                "image_id": stem,
                "image_path": img_rel,
                "raw_mask_path": msk_rel,
                "official_split": official_split,
                "species_id": species_id,
                "species": species_name,
                "class_id": class_id,
                "breed_id": breed_id,
                "breed": breed_name,
                "width": int(iw),
                "height": int(ih),
                "channels": channels,
                "exif_orientation": exif_ori,
                "total_pixels": int(iw * ih),
                "fg_pixels": fg_pixels,
                "bg_pixels": bg_pixels,
                "ignore_pixels": ignore_pixels,
                "valid_pixels": valid_pixels,
                "fg_ratio": round(fg_pixels / float(iw * ih), 6),
                "ignore_ratio": round(ignore_pixels / float(iw * ih), 6),
                "unique_raw_values": uniq,
                "image_sha256": file_sha,
                "dhash": f"{dhash_val:016x}",
                "match_status": "matched_official" if official_split != "outside_official_split" else "matched_outside_official",
            }
        )

    # Duplicate and near-duplicate clustering
    n = len(records)
    uf = _UnionFind(n)
    sha_map: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        sha_map[r["image_sha256"]].append(idx)

    exact_dup_pairs: list[dict[str, Any]] = []
    for sha, idxs in sha_map.items():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                uf.union(base, other)
                exact_dup_pairs.append(
                    {
                        "type": "exact_sha256",
                        "id_a": records[base]["image_id"],
                        "split_a": records[base]["official_split"],
                        "id_b": records[other]["image_id"],
                        "split_b": records[other]["official_split"],
                        "sha256": sha,
                    }
                )

    # Fast vectorized dHash hamming check + thumbnail L1 verification
    dhash_arr = np.array(dhashes, dtype=np.uint64)
    thumb_arr = np.stack(thumbs, axis=0) if n > 0 else np.zeros((0, 1024), dtype=np.float32)
    near_dup_candidates: list[dict[str, Any]] = []

    byte_popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    chunk_size = 256
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        xor = np.bitwise_xor(dhash_arr[start:end, None], dhash_arr[None, :])
        xor_bytes = xor.view(np.uint8).reshape(end - start, n, 8)
        dists = byte_popcount[xor_bytes].sum(axis=2)
        rows_idx, cols_idx = np.where(dists <= dhash_thresh)
        for r_off, c in zip(rows_idx.tolist(), cols_idx.tolist()):
            i = start + r_off
            j = c
            if j <= i:
                continue
            if records[i]["image_sha256"] == records[j]["image_sha256"]:
                continue
            ham = int(dists[r_off, j])
            mae = float(np.mean(np.abs(thumb_arr[i] - thumb_arr[j])))
            cand = {
                "type": "near_duplicate_dhash",
                "id_a": records[i]["image_id"],
                "split_a": records[i]["official_split"],
                "id_b": records[j]["image_id"],
                "split_b": records[j]["official_split"],
                "hamming": ham,
                "thumb_mae": round(mae, 5),
                "grouped": bool(mae <= 0.045),
            }
            near_dup_candidates.append(cand)
            if cand["grouped"]:
                uf.union(i, j)

    # Assign stable group IDs
    root_to_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        root_to_members[uf.find(idx)].append(idx)

    leakage_exclusions: list[str] = []
    multi_member_groups: list[dict[str, Any]] = []
    for root, members in sorted(root_to_members.items()):
        member_ids = sorted(records[m]["image_id"] for m in members)
        gid = f"grp_{hashlib.sha1(('|'.join(member_ids)).encode('utf-8')).hexdigest()[:10]}"
        splits_present = {records[m]["official_split"] for m in members}
        has_holdout = "holdout" in splits_present
        for m in members:
            records[m]["group_id"] = gid
            if len(members) > 1 and has_holdout and records[m]["official_split"] == "trainval":
                records[m]["leakage_excluded"] = True
                leakage_exclusions.append(records[m]["image_id"])
                issues.append(
                    {
                        "sample_id": records[m]["image_id"],
                        "source": records[m]["image_path"],
                        "issue_type": "cross_split_duplicate_leakage",
                        "decision": "excluded_from_trainval",
                        "reason": f"Shares duplicate group {gid} with locked holdout sample",
                    }
                )
            else:
                records[m]["leakage_excluded"] = False
        if len(members) > 1:
            multi_member_groups.append(
                {
                    "group_id": gid,
                    "members": [
                        {
                            "image_id": records[m]["image_id"],
                            "official_split": records[m]["official_split"],
                            "leakage_excluded": records[m]["leakage_excluded"],
                        }
                        for m in members
                    ],
                }
            )

    # OpenCV geometric transform check on 1 portrait + 1 landscape pair
    geom_checks: list[dict[str, Any]] = []
    portrait_rec = next((r for r in records if r["height"] > r["width"]), None)
    landscape_rec = next((r for r in records if r["width"] > r["height"]), None)
    target_size = int(cfg["preprocessing"]["input_size"])
    for label, rec in [("portrait", portrait_rec), ("landscape", landscape_rec)]:
        if rec is None:
            continue
        img = read_image_rgb(rec["image_path"])
        raw_m = read_trimap_raw(rec["raw_mask_path"])
        remapped = remap_trimap(raw_m)
        p_img, p_msk, meta = resize_and_pad_pair(img, remapped, target_size=target_size)
        pad_has_ignore = bool(
            (meta.pad_top == 0 or np.all(p_msk[: meta.pad_top, :] == 255))
            and (meta.pad_bottom == 0 or np.all(p_msk[target_size - meta.pad_bottom :, :] == 255))
            and (meta.pad_left == 0 or np.all(p_msk[:, : meta.pad_left] == 255))
            and (meta.pad_right == 0 or np.all(p_msk[:, target_size - meta.pad_right :] == 255))
        )
        fg_prob = (p_msk == 1).astype(np.float32)
        unpadded_prob = unpad_and_resize_prob(fg_prob, meta)
        geom_checks.append(
            {
                "orientation": label,
                "image_id": rec["image_id"],
                "orig_shape": [rec["height"], rec["width"]],
                "padded_shape": list(p_img.shape[:2]),
                "unpadded_shape": list(unpadded_prob.shape[:2]),
                "padding_filled_with_255": pad_has_ignore,
                "shape_roundtrip_ok": list(unpadded_prob.shape[:2]) == [rec["height"], rec["width"]],
            }
        )

    species_counts = Counter(r["species"] for r in records if r["official_split"] != "outside_official_split")
    breed_counts = Counter(r["breed"] for r in records if r["official_split"] != "outside_official_split")
    split_counts = Counter(r["official_split"] for r in records)

    return {
        "records": records,
        "issues": issues,
        "summary": {
            "environment": get_environment_inventory(),
            "raw_inventory": {
                "appledouble_ignored_images": appledouble_images,
                "appledouble_ignored_trimaps": appledouble_trimaps,
                "non_jpg_files_in_images_dir": non_jpg_images,
                "non_png_files_in_trimaps_dir": non_png_trimaps,
                "valid_jpg_stems": len(image_stems),
                "valid_png_stems": len(trimap_stems),
                "paired_stems": len(paired_stems),
                "duplicate_image_stems": duplicate_image_stems,
                "duplicate_trimap_stems": duplicate_trimap_stems,
                "only_images": only_images,
                "only_trimaps": only_trimaps,
            },
            "official_lists": {
                "list_txt_count": len(list_records),
                "trainval_txt_count": len(trainval_records),
                "test_txt_count": len(test_records),
                "outside_official_split_count": split_counts.get("outside_official_split", 0),
            },
            "validation_checks": {
                "corrupt_or_bad_signature": corrupt_files,
                "dimension_mismatches": dim_mismatches,
                "unexpected_mask_values": unexpected_mask_values,
                "insufficient_valid_pixels": zero_valid_samples,
                "zero_fg_or_bg_samples": single_class_valid_samples,
                "grayscale_converted_count": len(grayscale_images),
                "rgba_converted_count": len(rgba_images),
                "exif_non_default_count": len(exif_non_default),
                "exif_non_default_samples": exif_non_default[:20],
                "mask_value_sets": dict(mask_value_sets),
            },
            "duplicate_and_leakage_review": {
                "exact_sha256_pairs_count": len(exact_dup_pairs),
                "exact_sha256_pairs": exact_dup_pairs,
                "near_duplicate_candidates_count": len(near_dup_candidates),
                "near_duplicate_candidates": near_dup_candidates[:50],
                "multi_member_groups_count": len(multi_member_groups),
                "multi_member_groups": multi_member_groups,
                "leakage_exclusions_from_trainval": leakage_exclusions,
            },
            "official_distribution": {
                "split_counts": dict(split_counts),
                "species_counts": dict(species_counts),
                "breed_count": len(breed_counts),
                "breed_counts": dict(sorted(breed_counts.items())),
            },
            "geometric_transform_check": geom_checks,
        },
    }


def _write_issues_csv(issues: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_id", "source", "issue_type", "decision", "reason"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in issues:
            writer.writerow(row)


def run_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    result = _inspect_raw_dataset(cfg)
    paths = cfg["paths"]
    audit_path = Path(paths["audit_json"])
    issues_path = Path(paths["issues_csv"])
    save_json(result["summary"], audit_path)
    _write_issues_csv(result["issues"], issues_path)
    return result["summary"]


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    result = _inspect_raw_dataset(cfg)
    paths = cfg["paths"]
    seed = int(cfg["project"]["seed"])
    val_ratio = float(cfg["data"]["val_ratio"])

    prepared_masks_dir = Path(paths["prepared_masks_dir"])
    prepared_masks_dir.mkdir(parents=True, exist_ok=True)

    # Filter to benchmark-eligible records (official split and not leakage-excluded)
    eligible = [
        r
        for r in result["records"]
        if r["official_split"] in ("trainval", "holdout") and not r["leakage_excluded"]
    ]

    # Materialize remapped masks (1->1, 2->0, 3->255)
    for rec in eligible:
        out_mask_path = prepared_masks_dir / f"{rec['image_id']}.png"
        raw_mask = read_trimap_raw(rec["raw_mask_path"])
        if raw_mask is None:
            raise RuntimeError(f"Failed to read raw mask during prepare: {rec['raw_mask_path']}")
        remapped = remap_trimap(raw_mask)
        cv2.imwrite(str(out_mask_path), remapped)
        rec["prepared_mask_path"] = to_posix_relpath(out_mask_path)

    trainval_recs = [r for r in eligible if r["official_split"] == "trainval"]
    holdout_recs = [r for r in eligible if r["official_split"] == "holdout"]

    # Deterministic group-aware stratified 80/20 split on trainval
    n_splits = max(2, int(round(1.0 / val_ratio)))
    y_breed = np.array([r["breed"] for r in trainval_recs])
    groups = np.array([r["group_id"] for r in trainval_recs])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(trainval_recs)), y_breed, groups))

    train_set = set(train_idx.tolist())
    for i, rec in enumerate(trainval_recs):
        rec["split"] = "train" if i in train_set else "validation"
    for rec in holdout_recs:
        rec["split"] = "holdout"

    all_rows = sorted(eligible, key=lambda r: (r["split"], r["image_id"]))
    columns = [
        "image_id",
        "image_path",
        "raw_mask_path",
        "prepared_mask_path",
        "split",
        "group_id",
        "species_id",
        "species",
        "class_id",
        "breed_id",
        "breed",
        "width",
        "height",
        "valid_pixels",
        "fg_pixels",
        "bg_pixels",
        "ignore_pixels",
        "fg_ratio",
        "ignore_ratio",
        "match_status",
    ]
    splits_csv_path = Path(paths["splits_csv"])
    splits_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)[columns]
    df.to_csv(splits_csv_path, index=False)

    splits_sha = sha256_file(splits_csv_path)
    save_json(result["summary"], Path(paths["audit_json"]))
    _write_issues_csv(result["issues"], Path(paths["issues_csv"]))

    # Save prepared index
    index_payload = {
        "splits_sha256": splits_sha,
        "count": len(df),
        "split_counts": df["split"].value_counts().to_dict(),
        "species_by_split": df.groupby(["split", "species"]).size().unstack(fill_value=0).to_dict(),
    }
    save_json(index_payload, Path(paths["prepared_dir"]) / "index.json")

    summary = {
        "seed": seed,
        "val_ratio": val_ratio,
        "splits_csv": to_posix_relpath(splits_csv_path),
        "splits_sha256": splits_sha,
        "total_benchmark_samples": int(len(df)),
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "species_by_split": {
            s: {sp: int(c) for sp, c in sub.items()}
            for s, sub in df.groupby("split")["species"].value_counts().unstack(fill_value=0).to_dict(orient="index").items()
        },
        "unique_groups_per_split": {
            s: int(g) for s, g in df.groupby("split")["group_id"].nunique().to_dict().items()
        },
        "group_overlap_across_splits": int(
            len(set(df[df["split"] == "train"]["group_id"]) & set(df[df["split"] == "validation"]["group_id"]))
            + len(set(df[df["split"] == "train"]["group_id"]) & set(df[df["split"] == "holdout"]["group_id"]))
            + len(set(df[df["split"] == "validation"]["group_id"]) & set(df[df["split"] == "holdout"]["group_id"]))
        ),
        "excluded_outside_official_split": int(result["summary"]["official_lists"]["outside_official_split_count"]),
        "excluded_leakage_from_trainval": result["summary"]["duplicate_and_leakage_review"]["leakage_exclusions_from_trainval"],
    }
    save_json(summary, Path(paths["prepare_summary_json"]))
    return summary
