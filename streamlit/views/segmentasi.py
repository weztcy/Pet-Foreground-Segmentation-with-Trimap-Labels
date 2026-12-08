"""Page 1: Segmentasi & Unggah Foto (Live Inference)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.predict import predict_single_array
from src.preprocessing import read_image_rgb
from shared import (
    encode_png_bytes,
    load_cached_predictor,
    load_sample_catalog,
    render_hero,
)


def _decode_uploaded_rgb(uploaded_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(uploaded_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        return None
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    if bgr.shape[2] == 4:
        return cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_page() -> None:
    protocol, model, device = load_cached_predictor()
    default_thr = float(protocol.get("threshold", 0.60))
    run_id = str(protocol.get("selected_run_id", "variant-01"))
    exp_name = str(protocol.get("selected_experiment", "variant"))

    with st.sidebar:
        st.subheader("Pengaturan Inferensi")
        st.markdown(f"Model aktif: `{run_id}` ({exp_name})")
        threshold = st.slider(
            "Threshold Probabilitas Foreground",
            min_value=0.05,
            max_value=0.95,
            value=default_thr,
            step=0.05,
            help="Ambang probabilitas untuk mengklasifikasikan piksel sebagai foreground (255).",
        )
        alpha = st.slider(
            "Opasitas Overlay",
            min_value=0.0,
            max_value=1.0,
            value=0.42,
            step=0.02,
        )
        draw_contour = st.checkbox("Tampilkan Kontur Foreground", value=True)
        show_prob_map = st.checkbox("Tampilkan Peta Probabilitas", value=False)

    render_hero(
        "🐾",
        "Pet Foreground Segmentation with Trimap Labels",
        "Segmentasi foreground kucing dan anjing menggunakan pipeline OpenCV + ResNet-34 U-Net (resolusi asli).",
    )

    catalog = load_sample_catalog()
    labels = [item["label"] for item in catalog]

    col_upload, col_select = st.columns(2)
    with col_upload:
        uploaded = st.file_uploader(
            "Unggah Foto Kucing atau Anjing (JPG, PNG, BMP, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Gambar diproses pada resolusi dan rasio aspek asli tanpa memotong objek.",
        )
    with col_select:
        selected_label = st.selectbox(
            "Atau Pilih Gambar Contoh Lokal",
            options=labels if labels else ["Tidak ada contoh lokal"],
            index=0,
        )

    img_rgb: np.ndarray | None = None
    filename = "sample.jpg"

    if uploaded is not None:
        img_rgb = _decode_uploaded_rgb(uploaded.getvalue())
        filename = uploaded.name
        if img_rgb is None:
            st.error("File gambar yang diunggah tidak dapat dibaca atau rusak.")
            return
    elif catalog:
        chosen = next((item for item in catalog if item["label"] == selected_label), catalog[0])
        img_path = Path(chosen["path"])
        img_rgb = read_image_rgb(str(img_path))
        filename = img_path.name

    if img_rgb is None or img_rgb.size == 0:
        st.warning("Silakan unggah gambar atau pastikan dataset contoh lokal tersedia.")
        return

    pred = predict_single_array(
        img_rgb,
        protocol=protocol,
        model=model,
        device=device,
        threshold_override=threshold,
        alpha=alpha,
        draw_contour=draw_contour,
    )

    w = pred["width"]
    h = pred["height"]
    fg_px = pred["foreground_pixels"]
    fg_pct = pred["foreground_ratio"] * 100.0
    lat_ms = pred["latency_ms"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dimensi Asli", f"{w} × {h} px")
    m2.metric("Piksel Foreground (255)", f"{fg_px:,}")
    m3.metric("Proporsi Foreground", f"{fg_pct:.2f}%")
    m4.metric("Latensi Inferensi", f"{lat_ms:.1f} ms")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### Gambar Asli")
        st.image(img_rgb, caption=f"{filename} ({w}×{h})", width="stretch")
    with c2:
        st.markdown("### Overlay Segmentasi")
        st.image(
            pred["overlay_rgb"],
            caption=f"Overlay (alpha={alpha:.2f}, thr={threshold:.2f})",
            width="stretch",
        )
    with c3:
        st.markdown("### Mask Foreground (0/255)")
        st.image(
            pred["binary_mask"],
            caption="Mask PNG biner (0=background, 255=foreground)",
            width="stretch",
        )

    if show_prob_map:
        prob_u8 = np.clip(pred["prob_orig"] * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_VIRIDIS)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        st.markdown("### Peta Probabilitas Foreground")
        st.image(
            heat_rgb,
            caption=f"Probabilitas kelas foreground (min={pred['prob_orig'].min():.3f}, max={pred['prob_orig'].max():.3f})",
            width="stretch",
        )

    st.divider()

    stem = Path(filename).stem
    mask_bytes = encode_png_bytes(pred["binary_mask"], is_rgb=False)
    overlay_bytes = encode_png_bytes(pred["overlay_rgb"], is_rgb=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Unduh Mask PNG (0/255)",
            data=mask_bytes,
            file_name=f"{stem}_mask.png",
            mime="image/png",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="⬇️ Unduh Overlay PNG",
            data=overlay_bytes,
            file_name=f"{stem}_overlay.png",
            mime="image/png",
            width="stretch",
        )
