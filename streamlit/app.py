"""Streamlit entrypoint for Pet Foreground Segmentation with Trimap Labels."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STREAMLIT_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(STREAMLIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

st.set_page_config(
    page_title="Pet Foreground Segmentation with Trimap Labels",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

from shared import inject_custom_css
from views.audit_dan_contoh import render_page as render_audit
from views.evaluasi import render_page as render_evaluasi
from views.segmentasi import render_page as render_segmentasi

inject_custom_css()

pages = [
    st.Page(render_segmentasi, title="Segmentasi & Unggah Foto", icon="✂️", url_path="segmentasi", default=True),
    st.Page(render_evaluasi, title="Evaluasi & Perbandingan Model", icon="📊", url_path="evaluasi"),
    st.Page(render_audit, title="Audit Dataset & Contoh Kasus", icon="🔍", url_path="audit"),
]

nav = st.navigation(pages)
nav.run()
