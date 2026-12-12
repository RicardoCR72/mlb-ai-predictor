"""Página interactiva del Oráculo AI para la NFL en Streamlit con interfaz distintiva Gridiron Turf Neon."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="NFL · OVERDOG AI",
    page_icon="🏈",
    layout="wide",
)

from core.ui_diseno import apply_design, render_page_header
apply_design()

from core.ui_navegacion_movil import install_navigation
install_navigation()

render_page_header(
    sport_key="nfl",
    title="OVERDOG",
    accent_label="NFL AI V2",
    subtitle="Ensamble EPA + LightGBM + LR Calibrado · Filtro de Zona Muerta · nflverse Pipeline",
)

# Selector de navegación interna: Spread y Moneyline como mercados estrella
vista = st.radio(
    "Sección NFL",
    ["Spread (ATS)", "Moneyline", "Totales de Partido", "📊 Props de jugadores", "🏆 Rendimiento Total NFL"],
    horizontal=True,
    format_func=lambda x: x.lstrip("📊🏆 "),
    label_visibility="collapsed",
    key="nfl_vista_principal",
)

if "Spread" in vista:
    from nfl.ui_spread import render
    render()
elif "Moneyline" in vista:
    from nfl.ui_moneyline import render
    render()
elif "Totales" in vista:
    from nfl.ui_totales import render
    render()
elif "Props" in vista:
    from nfl.ui_props import render
    render()
else:
    from nfl.ui_rendimiento_total import render
    render()
