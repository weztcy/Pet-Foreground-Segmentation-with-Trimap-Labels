"""Page 3: Audit Dataset & Contoh Kasus."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from shared import (
    PROJECT_ROOT,
    load_csv_safe,
    load_json_safe,
    render_hero,
)


def render_page() -> None:
    render_hero(
        "🔍",
        "Audit Dataset & Contoh Kasus",
        "Rekonsiliasi inventaris sumber, kebijakan eksklusi/kebocoran, distribusi area trimap, serta contoh berhasil dan gagal.",
    )

    audit = load_json_safe("artifacts/data/audit.json")
    prep = load_json_safe("artifacts/data/prepare_summary.json")
    examples_meta = load_json_safe("figures/examples_metadata.json")
    issues_df = load_csv_safe("artifacts/data/issues.csv")

    raw_inv = audit.get("raw_inventory", {})
    official = audit.get("official_lists", {})
    splits = prep.get("split_counts", {})

    paired = int(raw_inv.get("paired_stems", 0))
    train_n = int(splits.get("train", 0))
    val_n = int(splits.get("validation", 0))
    holdout_n = int(splits.get("holdout", 0))
    outside_n = int(official.get("outside_official_split_count", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pasangan Mentah (JPG+PNG)", f"{paired:,}")
    c2.metric("Train / Validation", f"{train_n:,} / {val_n:,}")
    c3.metric("Holdout Akhir", f"{holdout_n:,}")
    c4.metric("Luar Split Resmi", f"{outside_n:,}")

    ad_img = int(raw_inv.get("appledouble_ignored_images", 0))
    ad_tri = int(raw_inv.get("appledouble_ignored_trimaps", 0))
    overlap = int(prep.get("group_overlap_across_splits", 0))
    leak_n = len(prep.get("excluded_leakage_from_trainval", []))
    st.caption(
        f"File AppleDouble `._*` diabaikan: {ad_img} gambar, {ad_tri} trimap | "
        f"Overlap grup lintas split: {overlap} | Eksklusi kebocoran dari trainval: {leak_n}"
    )

    col_left, col_right = st.columns(2)
    cov_path = PROJECT_ROOT / "figures" / "01_species_and_split_coverage.png"
    dist_path = PROJECT_ROOT / "figures" / "02_mask_area_distribution.png"

    with col_left:
        st.markdown("### Cakupan Spesies, Ras, dan Split")
        if cov_path.exists():
            st.image(str(cov_path), width="stretch")
    with col_right:
        st.markdown("### Distribusi Proporsi Foreground & Ignore")
        if dist_path.exists():
            st.image(str(dist_path), width="stretch")

    st.markdown("### Contoh Segmentasi Berhasil & Gagal (Holdout)")
    examples_fig = PROJECT_ROOT / "figures" / "05_segmentation_examples.png"
    if examples_fig.exists():
        st.image(str(examples_fig), width="stretch")

    st.markdown("### Metadata Contoh Kasus Pilihan")
    examples_list = examples_meta.get("examples", [])
    if examples_list:
        ex_df = pd.DataFrame(examples_list)
        st.dataframe(ex_df, width="stretch", hide_index=True)

    st.markdown("### Ringkasan Catatan Audit (`issues.csv`)")
    if not issues_df.empty:
        summary_df = (
            issues_df.groupby(["issue_type", "decision"], as_index=False)
            .size()
            .rename(columns={"size": "jumlah"})
            .sort_values("jumlah", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)
