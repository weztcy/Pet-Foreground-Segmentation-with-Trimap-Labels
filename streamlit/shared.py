"""Shared paths, theme CSS, data loaders, and cached model loading for the Streamlit app."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import build_model
from src.utils import load_json, sha256_file


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT, stripping legacy 'outputs/' prefixes if needed."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p

    # Try direct relative path
    direct = PROJECT_ROOT / p
    if direct.exists():
        return direct

    parts = p.parts
    if parts and parts[0] == "outputs":
        stripped = Path(*parts[1:])
        if parts[1:2] == ("visualizations",):
            fig_candidate = PROJECT_ROOT / "figures" / Path(*parts[2:])
            if fig_candidate.exists():
                return fig_candidate
        candidate = PROJECT_ROOT / stripped
        if candidate.exists():
            return candidate
        return candidate

    return direct


def inject_custom_css() -> None:
    """Apply dark-theme styling matching the reference UI."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(16, 210, 120, 0.10) 0%, rgba(28, 52, 92, 0.28) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.35rem 1.75rem;
            margin-bottom: 1.35rem;
        }
        .hero-title {
            font-size: 2.05rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.45;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.95rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(icon: str, title: str, subtitle: str) -> None:
    """Render a rounded dark gradient hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{icon} {title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_protocol_data() -> dict[str, Any]:
    proto_path = PROJECT_ROOT / "artifacts" / "evaluation" / "protocol.json"
    return load_json(proto_path)


@st.cache_resource(show_spinner="Memuat model ResNet-34 U-Net...")
def load_cached_predictor() -> tuple[dict[str, Any], torch.nn.Module, torch.device]:
    proto_path = PROJECT_ROOT / "artifacts" / "evaluation" / "protocol.json"
    protocol = load_json(proto_path)

    ckpt_path = resolve_project_path(protocol["checkpoint_path"])
    if not ckpt_path.exists():
        # Graceful fallback to selected run checkpoint
        run_id = protocol.get("selected_run_id", "variant-01")
        ckpt_path = PROJECT_ROOT / "artifacts" / "runs" / run_id / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = {"model": protocol["model"]}
    model = build_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return protocol, model, device


@st.cache_data(show_spinner=False)
def load_sample_catalog() -> list[dict[str, str]]:
    """Return local sample image options with Abyssinian_100 first, then curated and holdout samples."""
    raw_dir = PROJECT_ROOT / "dataset" / "raw" / "images" / "images"
    splits_path = PROJECT_ROOT / "artifacts" / "data" / "splits.csv"
    catalog: list[dict[str, str]] = []
    seen: set[str] = set()

    preferred = [
        ("Abyssinian_100", "Cat"),
        ("Abyssinian_210", "Cat"),
        ("american_bulldog_35", "Dog"),
        ("yorkshire_terrier_45", "Dog"),
        ("Sphynx_94", "Cat"),
        ("german_shorthaired_58", "Dog"),
        ("Persian_273", "Cat"),
        ("beagle_100", "Dog"),
        ("samoyed_100", "Dog"),
    ]
    for img_id, species in preferred:
        p = raw_dir / f"{img_id}.jpg"
        if p.exists() and img_id not in seen:
            seen.add(img_id)
            catalog.append(
                {
                    "label": f"{img_id} ({species})",
                    "image_id": img_id,
                    "species": species,
                    "path": str(p),
                }
            )

    if splits_path.exists():
        df = pd.read_csv(splits_path)
        holdout_df = df[df["split"] == "holdout"].head(40)
        for _, row in holdout_df.iterrows():
            img_id = str(row["image_id"])
            if img_id in seen:
                continue
            p = resolve_project_path(str(row["image_path"]))
            if not p.exists():
                p = raw_dir / f"{img_id}.jpg"
            if p.exists():
                seen.add(img_id)
                catalog.append(
                    {
                        "label": f"{img_id} ({row['species']})",
                        "image_id": img_id,
                        "species": str(row["species"]),
                        "path": str(p),
                    }
                )
    return catalog


def encode_png_bytes(arr_rgb_or_gray: np.ndarray, is_rgb: bool = True) -> bytes:
    """Encode an RGB or grayscale uint8 image to PNG bytes."""
    img_to_write = cv2.cvtColor(arr_rgb_or_gray, cv2.COLOR_RGB2BGR) if is_rgb else arr_rgb_or_gray
    ok, buf = cv2.imencode(".png", img_to_write)
    if not ok:
        return b""
    return buf.tobytes()


@st.cache_data(show_spinner=False)
def load_json_safe(rel_path: str) -> dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return {}
    return load_json(p)


@st.cache_data(show_spinner=False)
def load_csv_safe(rel_path: str) -> pd.DataFrame:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def get_splits_sha256(protocol: dict[str, Any]) -> str:
    splits_path = PROJECT_ROOT / "artifacts" / "data" / "splits.csv"
    if splits_path.exists():
        return sha256_file(splits_path)
    return str(protocol.get("splits_sha256", "-"))
