"""Componente unificado de la barra lateral (Sidebar — Obsidian Quant Terminal)."""
from __future__ import annotations

import streamlit as st
from core.alerts import get_telegram_config, get_discord_config
from core.ui_boleta import render_widget_boleta


def render_sidebar_panel():
    """Renderiza el centro de operaciones, boleta y alertas en el sidebar."""
    st.markdown(
        """<div class="sidebar-header-box">
          <div class="sidebar-live-dot"></div>
          <div class="sidebar-header-title">OVERDOG TERMINAL</div>
        </div>""",
        unsafe_allow_html=True,
    )

    # 1. Boleta del Día
    render_widget_boleta(sidebar=True)

    # 2. Centro de Alertas (+EV)
    t_tok, _t_chat = get_telegram_config()
    d_url = get_discord_config()
    conectado = bool(t_tok or d_url)
    titulo_alertas = "📡 Alertas +EV · Activo" if conectado else "📡 Alertas +EV"

    with st.expander(titulo_alertas, expanded=False):
        if t_tok:
            st.markdown(
                """<div class="sidebar-alert-card">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.2rem;">
                    <span style="font-size:0.7rem; font-weight:800; color:#F3F5F9; letter-spacing:0.05em;">TELEGRAM BOT</span>
                    <span class="sidebar-status-pill">● EN VIVO</span>
                  </div>
                  <div style="font-size:0.74rem; color:#9AA4B2;">Canal: <b style="color:#34D399; font-family:var(--font-mono);">@DeportesAIbot</b></div>
                </div>""",
                unsafe_allow_html=True,
            )
        elif d_url:
            st.markdown(
                """<div class="sidebar-alert-card">
                  <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.7rem; font-weight:800; color:#F3F5F9; letter-spacing:0.05em;">DISCORD WEBHOOK</span>
                    <span class="sidebar-status-pill">● ACTIVO</span>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.caption("Despacha picks con ventaja estadística (+4.5% Edge) de la jornada.")

        if st.button("🚀 Despachar Alerta (+EV)", key="btn_alerta_sidebar", use_container_width=True, type="primary"):
            from scripts.notificar_picks_alto_ev import ejecutar_notificador
            with st.spinner("Escaneando cuotas y enviando..."):
                res = ejecutar_notificador()
            if res.get("ok"):
                st.success(f"Alerta enviada ({res.get('total_picks')} picks).")
            else:
                st.warning(f"No se pudo enviar: {res.get('error', 'Revisa conexión')}")

    # 3. Footer limpio
    st.markdown(
        """<div class="sidebar-footer-card">
          <div class="sidebar-sports-pills">
            <span class="sidebar-sport-tag">🏀 NBA</span>
            <span class="sidebar-sport-tag">🏈 NFL</span>
            <span class="sidebar-sport-tag">⚽ Fútbol</span>
            <span class="sidebar-sport-tag">⚾ MLB</span>
          </div>
          <div class="sidebar-footer-caption">OVERDOG AI · v3.0 OBSIDIAN</div>
        </div>""",
        unsafe_allow_html=True,
    )
