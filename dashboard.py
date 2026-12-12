"""Inicio operativo de OVERDOG Sports AI (Obsidian Quant Terminal)."""
import streamlit as st
from core.ui_diseno import apply_design
from core.ui_navegacion_movil import install_navigation

st.set_page_config(page_title="OVERDOG Sports AI", page_icon="🎯", layout="wide")
apply_design()
install_navigation()

st.markdown(
    """<div class="home-hero-card">
      <div class="home-hero-header">
        <div>
          <span class="home-live-badge"><span class="home-pulse-dot"></span> QUANT ENGINE · LIVE</span>
          <div class="home-hero-title">OVERDOG Sports AI</div>
          <p class="home-hero-sub">Modelos probabilísticos calibrados, detección de valor (+EV) y auditoría en tiempo real.</p>
        </div>
        <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
          <span class="home-sport-pill" style="color:#F97316; border-color:rgba(249,115,22,0.32);">🏀 NBA</span>
          <span class="home-sport-pill" style="color:#84CC16; border-color:rgba(132,204,22,0.32);">🏈 NFL</span>
          <span class="home-sport-pill" style="color:#10B981; border-color:rgba(16,185,129,0.32);">⚽ Fútbol (8 Ligas)</span>
          <span class="home-sport-pill" style="color:#687385; border-color:rgba(104,115,133,0.28);">⚾ MLB · Offseason</span>
        </div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

from core.ui_inicio import render_home
render_home()

with st.sidebar:
    from core.ui_sidebar_panel import render_sidebar_panel
    render_sidebar_panel()
