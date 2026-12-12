"""Página interactiva del Oráculo AI para la MLB en Streamlit con diseño simétrico a NFL y paleta Diamond Cyan."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MLB · OVERDOG AI",
    page_icon="⚾",
    layout="wide",
)

from core.ui_diseno import apply_design, render_page_header
apply_design()

from core.ui_navegacion_movil import install_navigation
install_navigation()

from core.ui_historial_publicado import render_history
from core.ui_picks_guardados import render_mlb_today

render_page_header(
    sport_key="mlb",
    title="OVERDOG",
    accent_label="MLB AI V5",
    subtitle="Modo Offseason · Ensamble V5 (LightGBM + DNN) · Regreso en Spring Training 2027",
)

# Selector de sección MLB: Resumen Ejecutivo Offseason 2026 vs Rendimiento Histórico
seccion_guardada = st.session_state.get("mlb_section", "Picks de hoy")
idx_defecto = 1 if seccion_guardada == "Rendimiento" else 0

view = st.radio(
    "Sección MLB",
    ["Picks de hoy", "Rendimiento"],
    format_func=lambda x: "❄️ Resumen Ejecutivo Offseason 2026" if x == "Picks de hoy" else "📈 Auditoría y Rendimiento",
    index=idx_defecto,
    horizontal=True,
    label_visibility="collapsed",
    key="mlb_section",
)

if view == "Rendimiento":
    mercado = st.radio(
        "Mercado MLB",
        ["Moneyline (Ganador Directo)", "Totales de Carreras"],
        horizontal=True,
        label_visibility="collapsed",
        key="mlb_mercado_principal",
    )
    mercado_tipo = "Totales" if "Totales" in mercado else "Moneyline"
    render_history("MLB", mercado_tipo, key=f"mlb_{mercado_tipo.lower()}_perf")
else:
    render_mlb_today("Moneyline")
