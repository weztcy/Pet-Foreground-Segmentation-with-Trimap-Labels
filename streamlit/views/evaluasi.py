"""Page 2: Evaluasi & Perbandingan Model."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from shared import (
    PROJECT_ROOT,
    get_splits_sha256,
    load_csv_safe,
    load_json_safe,
    load_protocol_data,
    render_hero,
)


def render_page() -> None:
    render_hero(
        "📊",
        "Evaluasi & Perbandingan Model",
        "Perbandingan Baseline (Cross-Entropy) vs Variant (Cross-Entropy + Foreground Dice) pada validation dan holdout.",
    )

    protocol = load_protocol_data()
    val_comp = load_json_safe("artifacts/evaluation/validation/comparison.json")
    hold_comp = load_json_safe("artifacts/evaluation/holdout/comparison.json")
    species_df = load_csv_safe("artifacts/evaluation/holdout/holdout/variant/by_species.csv")
    breed_df = load_csv_safe("artifacts/evaluation/holdout/holdout/variant/by_breed.csv")

    st.markdown("### Protokol Evaluasi Terpilih")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Run Terpilih", str(protocol.get("selected_run_id", "variant-01")))
    c2.metric("Eksperimen", str(protocol.get("selected_experiment", "variant")))
    c3.metric("Threshold Terpilih", f"{float(protocol.get('threshold', 0.6)):.2f}")
    c4.metric("Split Evaluasi Akhir", str(protocol.get("eval_split", "holdout")))

    splits_sha = get_splits_sha256(protocol)
    ckpt_sha = str(protocol.get("checkpoint_sha256", "-"))
    st.caption(f"SHA-256 `splits.csv` : `{splits_sha}` | SHA-256 Checkpoint: `{ckpt_sha}`")

    st.markdown("### Ringkasan Validation & Pemilihan Threshold")
    candidates = val_comp.get("candidates", [])
    if candidates:
        val_rows = []
        for item in candidates:
            sha = str(item.get("checkpoint_sha256", ""))
            val_rows.append(
                {
                    "Run ID": item.get("run_id", ""),
                    "Eksperimen": item.get("experiment", ""),
                    "Threshold": f"{float(item.get('selected_threshold', 0.0)):.2f}",
                    "Mean IoU": f"{float(item.get('val_mean_iou', 0.0)):.4f}",
                    "Median IoU": f"{float(item.get('val_median_iou', 0.0)):.4f}",
                    "Mean Dice": f"{float(item.get('val_mean_dice', 0.0)):.4f}",
                    "Micro Prec": f"{float(item.get('val_micro_precision', 0.0)):.4f}",
                    "Micro Rec": f"{float(item.get('val_micro_recall', 0.0)):.4f}",
                    "Latensi (ms)": f"{float(item.get('val_mean_latency_ms', 0.0)):.2f}",
                    "Ckpt SHA-256": f"{sha[:12]}..." if sha else "-",
                }
            )
        st.dataframe(pd.DataFrame(val_rows), width="stretch", hide_index=True)

    st.markdown("### Ringkasan Evaluasi Holdout (Resolusi Asli, Piksel Valid)")
    results = hold_comp.get("results", {})
    if results:
        hold_rows = []
        for exp_key in ["baseline", "variant"]:
            if exp_key not in results:
                continue
            entry = results[exp_key]
            m = entry.get("metrics", {})
            hold_rows.append(
                {
                    "Eksperimen": entry.get("experiment", exp_key),
                    "Run ID": entry.get("run_id", ""),
                    "Threshold": f"{float(entry.get('threshold', 0.0)):.2f}",
                    "Terpilih": "Ya" if entry.get("is_selected_model") else "Tidak",
                    "Gambar": int(m.get("n_images", 0)),
                    "Zero-Denom": int(m.get("zero_iou_denom_count", 0)),
                    "Mean IoU": f"{float(m.get('mean_iou', 0.0)):.4f}",
                    "Median IoU": f"{float(m.get('median_iou', 0.0)):.4f}",
                    "Mean Dice": f"{float(m.get('mean_dice', 0.0)):.4f}",
                    "Median Dice": f"{float(m.get('median_dice', 0.0)):.4f}",
                    "Precision": f"{float(m.get('micro_precision', 0.0)):.4f}",
                    "Recall": f"{float(m.get('micro_recall', 0.0)):.4f}",
                    "Latensi (ms)": f"{float(m.get('mean_latency_ms', 0.0)):.2f}",
                }
            )
        st.dataframe(pd.DataFrame(hold_rows), width="stretch", hide_index=True)

    st.markdown("### Metrik Holdout per Spesies (variant)")
    if not species_df.empty:
        sp_view = pd.DataFrame(
            {
                "Spesies": species_df["species"],
                "Jumlah Gambar": species_df["n_images"].astype(int),
                "Zero-Denom": species_df["zero_iou_denom_count"].astype(int),
                "Mean IoU": species_df["mean_iou"].round(4),
                "Median IoU": species_df["median_iou"].round(4),
                "Mean Dice": species_df["mean_dice"].round(4),
                "Median Dice": species_df["median_dice"].round(4),
                "Micro Precision": species_df["micro_precision"].round(4),
                "Micro Recall": species_df["micro_recall"].round(4),
            }
        )
        st.dataframe(sp_view, width="stretch", hide_index=True)

    fig_left, fig_right = st.columns(2)
    curves_path = PROJECT_ROOT / "figures" / "03_training_curves.png"
    species_fig_path = PROJECT_ROOT / "figures" / "04_test_metrics_by_species.png"
    with fig_left:
        st.markdown("### Kurva Training & Validation")
        if curves_path.exists():
            st.image(str(curves_path), width="stretch")
    with fig_right:
        st.markdown("### Holdout IoU & Dice per Spesies")
        if species_fig_path.exists():
            st.image(str(species_fig_path), width="stretch")

    st.markdown("### Metrik Holdout per Ras (37 Ras, variant)")
    if not breed_df.empty:
        sorted_breed = breed_df.sort_values("mean_iou", ascending=False).reset_index(drop=True)
        metric_cols = [
            "mean_iou",
            "median_iou",
            "mean_dice",
            "median_dice",
            "micro_precision",
            "micro_recall",
        ]
        for col in metric_cols:
            if col in sorted_breed.columns:
                sorted_breed[col] = sorted_breed[col].round(4)
        st.dataframe(
            sorted_breed,
            width="stretch",
            hide_index=True,
            height=min(1380, 35 * (len(sorted_breed) + 1) + 10),
        )
