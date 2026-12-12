"""Página interactiva del Asesor Inteligente Overdog AI en Streamlit.
Doble Filtro Cuantitativo, Asesor de Varianza y Chat Analítico en Tiempo Real.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Asesor AI · OVERDOG",
    page_icon="🤖",
    layout="wide",
)

from core.ui_diseno import apply_design, render_page_header
apply_design()

from core.ui_navegacion_movil import install_navigation
install_navigation()

from core.constants import ZONA_CDMX
from core.asesor_ia import (
    cargar_candidatos_hoy,
    seleccionar_candado_oficial,
    construir_parlay_seguro,
    responder_consulta_asesor,
    obtener_gemini_api_key,
)

hora_actual_cdmx = datetime.now(ZONA_CDMX).strftime("%H:%M")
fecha_hoy_cdmx = datetime.now(ZONA_CDMX).strftime("%d/%m/%Y")

render_page_header(
    sport_key="ai",
    title="OVERDOG",
    accent_label="ASESOR AI",
    subtitle="Supervisor de Varianza · Doble Filtro Cuantitativo (Shrinkage + Veto de Blowout) · Ensamble Estadístico",
    status_badge=f"🕒 {hora_actual_cdmx} CDMX · {fecha_hoy_cdmx}",
)

# ==============================================================================
# CARGAR POOL DE DATOS EN CACHE DE SESIÓN
# ==============================================================================
if "candidatos_hoy" not in st.session_state:
    with st.spinner("Sincronizando modelos matemáticos y cartelera del día..."):
        st.session_state.candidatos_hoy = cargar_candidatos_hoy()

candidatos = st.session_state.candidatos_hoy
total_cand = candidatos.get("total_candidatos", 0)

for adv in candidatos.get("advertencias", []):
    st.warning(adv, icon="⚠️")

# ==============================================================================
# SIDEBAR / CONFIGURACIÓN DE IA Y ESTADO DEL DOBLE FILTRO
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛡️ Supervisor Cuantitativo")
    st.caption("Arquitectura de doble validación activa:")
    
    st.markdown(
        """
        - **1. Shrinkage Bayesiano:** Ponderación 60/40 (NBA) y 65/35 (NFL) hacia el mercado para eliminar falsos edges.
        - **2. Veto de Divergencia:** Bloqueo automático ante desviaciones irreales (>35% NBA, >40% NFL).
        - **3. Filtro de Blowout:** Penalización en partidos con spread mayor a 8.5 pts.
        - **4. Descuento de Atrición:** Ajuste conservador de -3.5% en Overs por riesgo de minutos.
        """
    )
    st.divider()

    st.markdown("### 📊 Pool Calificado de Hoy")
    col_sb1, col_sb2 = st.columns(2)
    col_sb1.metric("NBA Props", len(candidatos.get("nba_props", [])))
    col_sb2.metric("NFL Props", len(candidatos.get("nfl_props", [])))
    col_sb1.metric("NBA Partidos", len(candidatos.get("nba_partidos", [])))
    col_sb2.metric("NFL Partidos", len(candidatos.get("nfl_partidos", [])))
    
    if st.button("🔄 Refrescar Oportunidades", use_container_width=True):
        st.session_state.candidatos_hoy = cargar_candidatos_hoy()
        st.rerun()

    st.divider()
    st.markdown("### 🔑 Motor de Razonamiento")
    api_key_default = obtener_gemini_api_key() or ""
    api_key_input = st.text_input(
        "Gemini API Key:",
        value=api_key_default,
        type="password",
        help="Clave para activar el razonamiento profundo de Gemini. Si se deja vacía, opera el motor cuantitativo autónomo."
    )
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input.strip().rstrip(".")
        st.success("🟢 Gemini AI Activo (Flash)", icon="⚡")
    else:
        st.info("🟡 Motor Heurístico Cuantitativo", icon="🛡️")

# ==============================================================================
# ACCIONES RÁPIDAS (BOTONES DE UN SOLO CLIC)
# ==============================================================================
st.markdown("##### ⚡ Consultas Rápidas al Supervisor")

col1, col2, col3, col4 = st.columns(4)

pregunta_accion = None

if col1.button("🔒 El Candado del Día", use_container_width=True, help="Selección de menor varianza y mayor solidez estadística"):
    pregunta_accion = "¿Cuál es el partido o pick más seguro del día según el doble filtro?"

if col2.button("🎯 Combinada Segura (2 Patas)", use_container_width=True, help="2 selecciones independientes sin correlación cruzada"):
    pregunta_accion = "Arma la combinada o parlay más seguro del día de 2 selecciones de baja varianza."

if col3.button("🏀 Top Oportunidades NBA", use_container_width=True, help="Mejores opciones cuantitativas NBA de hoy"):
    pregunta_accion = "¿Cuáles son las mejores selecciones y tendencias para la NBA hoy?"

if col4.button("🏈 Top Oportunidades NFL", use_container_width=True, help="Mejores opciones cuantitativas NFL de hoy"):
    pregunta_accion = "¿Cuáles son las mejores selecciones y tendencias para la NFL hoy?"

# ==============================================================================
# HISTORIAL DE CHAT
# ==============================================================================
if "asesor_chat_history" not in st.session_state:
    st.session_state.asesor_chat_history = [
        {
            "role": "assistant",
            "content": (
                "👋 **Hola, soy el Asesor Inteligente de Overdog Sports AI.**\n\n"
                "Actúo como un supervisor independiente sobre las predicciones de los modelos de la plataforma. "
                "Mi función es someter cada proyección a un **doble filtro**: descartar trampas de varianza, "
                "evaluar riesgo de paliza (blowout) y validar la solidez del mercado.\n\n"
                "Puedes presionar los botones superiores o preguntarme directamente: *'¿Cuál es la selección más segura?'*, "
                "*'¿Qué combinada de 2 patas recomiendas hoy?'* o consultar por un jugador o equipo específico."
            )
        }
    ]

# Renderizar mensajes anteriores
for msg in st.session_state.asesor_chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==============================================================================
# PROCESAMIENTO DE PREGUNTAS (BOTONES O TEXTO)
# ==============================================================================
prompt = st.chat_input("Escribe tu consulta al Asesor AI (ej. '¿Cuál es el juego más seguro de hoy?')...")

# Si se presionó un botón de acción rápida, toma precedencia
if pregunta_accion:
    prompt = pregunta_accion

if prompt:
    # 1. Mostrar mensaje del usuario
    st.session_state.asesor_chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generar respuesta con Asesor AI
    with st.chat_message("assistant"):
        with st.spinner("Consultando modelos cuantitativos y aplicando doble filtro de varianza..."):
            key_a_usar = api_key_input or os.getenv("GEMINI_API_KEY")
            respuesta = responder_consulta_asesor(
                pregunta=prompt,
                candidatos=candidatos,
                historial=st.session_state.asesor_chat_history,
                gemini_api_key=key_a_usar
            )
            st.markdown(respuesta)
            st.session_state.asesor_chat_history.append({"role": "assistant", "content": respuesta})

# ==============================================================================
# TABLA RESUMEN EXPANDIBLE DEL POOL DE HOY
# ==============================================================================
st.write("")
with st.expander("🔍 Ver desglose de candidatos calificados del día (Auditoría del Modelo)", expanded=False):
    if total_cand == 0:
        st.info("No hay proyecciones activas registradas en los archivos locales de hoy. El Asesor utilizará análisis contextual y heurístico.")
    else:
        tab_nba, tab_nfl = st.tabs(["🏀 NBA Calificados", "🏈 NFL Calificados"])
        
        cols_req = ["jugador", "mercado", "seleccion", "linea", "proyeccion", "probabilidad", "cuota", "estrellas"]

        with tab_nba:
            nba_p = candidatos.get("nba_props", [])
            if nba_p:
                import pandas as pd
                df_raw_nba = pd.DataFrame(nba_p)
                df_view_nba = df_raw_nba[[c for c in cols_req if c in df_raw_nba.columns]].copy()
                if "probabilidad" in df_view_nba.columns:
                    df_view_nba["probabilidad"] = df_view_nba["probabilidad"].apply(lambda x: f"{float(x)*100:.1f}%")
                st.dataframe(df_view_nba, use_container_width=True)
            else:
                st.caption("No hay props de NBA en el pool calificado.")

        with tab_nfl:
            nfl_p = candidatos.get("nfl_props", [])
            if nfl_p:
                import pandas as pd
                df_raw_nfl = pd.DataFrame(nfl_p)
                df_view_nfl = df_raw_nfl[[c for c in cols_req if c in df_raw_nfl.columns]].copy()
                if "probabilidad" in df_view_nfl.columns:
                    df_view_nfl["probabilidad"] = df_view_nfl["probabilidad"].apply(lambda x: f"{float(x)*100:.1f}%")
                st.dataframe(df_view_nfl, use_container_width=True)
            else:
                st.caption("No hay props de NFL en el pool calificado.")
