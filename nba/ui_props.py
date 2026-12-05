"""Módulo de interfaz visual para Player Props de la NBA en Streamlit.

Permite explorar los props de jugadores del día con:
* Líneas y momios en tiempo real desde Bovada (0 créditos).
* Filtros por partido, mercado (Puntos, Rebotes, Asistencias, Triples, PRA), estrellas y EV%.
* Tarjetas de alta fidelidad con proyección vs línea, hit rate y alerta de lesiones.
* Tabla completa de auditoría cuantitativa.
"""

from __future__ import annotations
import logging

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
RUTA_PRED_PARQUET = RAIZ / "data" / "nba" / "predictions" / "predicciones_props_nba_hoy.parquet"
RUTA_PRED_JSON = RAIZ / "data" / "nba" / "predictions" / "predicciones_props_nba_hoy.json"
RUTA_HISTORIAL_PROPS = RAIZ / "data" / "nba" / "processed" / "historial_props_nba.parquet"

from core.constants import ZONA_CDMX
from core.filtro_top5 import (
    TOP_N_PICKS,
    etiqueta_top,
)
from nba.predecir_props import generar_predicciones_props_hoy, seleccionar_top_props_diarios
from nba.servicio_bovada_props import (
    extraer_props_nba,
    consultar_saldo_odds_api,
    ESTADO_EXTRACCION,
)
from core.ui_tarjeta_universal import render_tarjeta_universal

NOMBRES_MERCADOS_ES = {
    "Total Points": "🏀 Puntos",
    "Total Rebounds": "🛡️ Rebotes",
    "Total Assists": "🎯 Asistencias",
    "Total Triples": "🏹 Triples",
    "Total PRA": "⚡ Puntos + Rebotes + Asistencias (PRA)",
    "Total PR": "📊 Puntos + Rebotes (PR)",
    "Total PA": "🎨 Puntos + Asistencias (PA)",
}


@st.cache_data(ttl=60, show_spinner=False)
def cargar_predicciones_props() -> pd.DataFrame:
    """Carga las predicciones guardadas en disco asegurando que pertenezcan a la jornada activa de hoy."""
    hoy_cdmx = datetime.now(ZONA_CDMX).strftime("%Y-%m-%d")
    df = pd.DataFrame()
    if RUTA_PRED_PARQUET.exists():
        try:
            df = pd.read_parquet(RUTA_PRED_PARQUET)
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)
    elif RUTA_PRED_JSON.exists():
        try:
            with open(RUTA_PRED_JSON, "r", encoding="utf-8") as f:
                df = pd.DataFrame(json.load(f))
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # Si hay archivo pero pertenece a una jornada anterior, intentar refrescar para hoy (0 créditos)
    if not df.empty and "fecha" in df.columns:
        fecha_props = str(df["fecha"].iloc[0])[:10]
        if fecha_props < hoy_cdmx:
            try:
                extraer_props_nba(usar_cache=False, permitir_odds_api=False)
                df_nuevo = generar_predicciones_props_hoy(usar_cache_bovada=False, permitir_odds_api=False)
                if not df_nuevo.empty:
                    df = df_nuevo
                else:
                    df = pd.DataFrame()
            except Exception:
                df = pd.DataFrame()
    elif df.empty:
        try:
            extraer_props_nba(usar_cache=False, permitir_odds_api=False)
            df = generar_predicciones_props_hoy(usar_cache_bovada=False, permitir_odds_api=False)
        except Exception:
            df = pd.DataFrame()

    return df


def _cargar_top5_bloqueado_hoy(df_props: pd.DataFrame) -> pd.DataFrame:
    """Devuelve el Top 5 oficial bloqueado de hoy desde `historial_props_nba.parquet` (misma fuente que Rendimiento).

    Enriquece cada pick bloqueado con métricas visuales de `df_props` cuando exista coincidencia,
    garantizando que los picks no cambien durante el día ni se generen picks nuevos durante los partidos.
    """
    if not RUTA_HISTORIAL_PROPS.exists():
        return pd.DataFrame()
    try:
        df_h = pd.read_parquet(RUTA_HISTORIAL_PROPS)
    except Exception:
        return pd.DataFrame()
    if df_h.empty or "fecha" not in df_h.columns:
        return pd.DataFrame()

    hoy_cdmx = datetime.now(ZONA_CDMX).strftime("%Y-%m-%d")
    df_h = df_h.copy()
    df_h["_f"] = df_h["fecha"].astype(str).str[:10]
    df_hoy = df_h[df_h["_f"] == hoy_cdmx].copy()
    if df_hoy.empty:
        return pd.DataFrame()

    if "ranking_top_oficial" in df_hoy.columns and df_hoy["ranking_top_oficial"].notna().any():
        df_hoy["_rk"] = pd.to_numeric(df_hoy["ranking_top_oficial"], errors="coerce").fillna(999)
        df_hoy = df_hoy.sort_values(by=["_rk", "ev_pct"], ascending=[True, False])
    elif "ev_pct" in df_hoy.columns:
        df_hoy = df_hoy.sort_values(by="ev_pct", ascending=False)
    df_hoy = df_hoy.head(TOP_N_PICKS)

    mapa_props: Dict[tuple, dict] = {}
    if df_props is not None and not df_props.empty:
        for _, rp in df_props.iterrows():
            k = (str(rp.get("player_name") or "").strip().lower(), str(rp.get("market") or "").strip().lower())
            mapa_props[k] = rp.to_dict()

    filas_out: List[dict] = []
    for pos, (_, rh) in enumerate(df_hoy.iterrows(), start=1):
        jug = str(rh.get("jugador") or "").strip()
        mkt = str(rh.get("mercado") or "").strip()
        sel = str(rh.get("seleccion") or "")
        pick_tipo = "UNDER" if "UNDER" in sel.upper() else "OVER"
        cuota_dec = float(rh.get("cuota_apertura") if pd.notna(rh.get("cuota_apertura")) else (rh.get("cuota") or 1.91))
        linea_val = float(rh.get("linea_apertura") if pd.notna(rh.get("linea_apertura")) else (rh.get("linea") or 0.0))
        prob_val = float(rh.get("model_prob") if pd.notna(rh.get("model_prob")) else (rh.get("probabilidad") or 0.54))
        ev_val = float(rh.get("ev_pct") or 0.0)
        proj_val = float(rh.get("projection") if pd.notna(rh.get("projection")) else linea_val)

        base = dict(mapa_props.get((jug.lower(), mkt.lower()), {}))
        base.update({
            "game": base.get("game") or str(rh.get("partido") or f"{rh.get('equipo_visitante', '')} @ {rh.get('equipo_local', '')}"),
            "fecha": hoy_cdmx,
            "hora": base.get("hora") or str(rh.get("hora_cdmx") or "TBD"),
            "away_team": base.get("away_team") or str(rh.get("equipo_visitante") or ""),
            "home_team": base.get("home_team") or str(rh.get("equipo_local") or ""),
            "player_name": jug,
            "player_clean": base.get("player_clean") or jug,
            "team": base.get("team") or str(rh.get("equipo") or ""),
            "market": mkt,
            "line": linea_val,
            "line_modelo": float(rh.get("line_modelo") if pd.notna(rh.get("line_modelo")) else linea_val),
            "projection": proj_val,
            "pick_type": pick_tipo,
            "pick_odds_decimal": cuota_dec,
            "pick_odds_american": base.get("pick_odds_american") or (f"+{int(round((cuota_dec - 1) * 100))}" if cuota_dec >= 2.0 else f"{int(round(-100 / max(cuota_dec - 1, 0.01)))}"),
            "model_prob": prob_val,
            "ev_pct": ev_val,
            "stars": str(rh.get("stars") or base.get("stars") or "⭐⭐⭐"),
            "confidence": str(rh.get("confianza") or base.get("confidence") or "ALTA"),
            "trend": base.get("trend") or f"Pick oficial bloqueado ({pick_tipo} {linea_val:g} · Proy. {proj_val:.1f})",
            "es_top5_oficial": True,
            "ranking_top_oficial": pos,
            "bloqueado_oficial": True,
        })
        filas_out.append(base)

    return pd.DataFrame(filas_out)


def renderizar_ui_props_nba():
    """Renderiza la sección completa de Player Props de la NBA con protección de créditos."""
    st.markdown("### 🎯 Player Props NBA — Inteligencia de Líneas")
    st.caption("Motor de cuotas y líneas en tiempo real provisto por **Bovada (0 Créditos)** con respaldo opcional de **The Odds API**.")

    with st.expander("📐 Métricas de Infraestructura Cuantitativa (CLV, Calibración & Vig)", expanded=False):
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("ECE (Error Calibración)", "0.97%", delta="Alta precisión (<3%)", delta_color="normal")
        mc2.metric("Brier Score", "0.2457", help="Mide la precisión probabilística real auditada en 912 picks")
        mc3.metric("Filtro de Vig (Comisión)", "1.02 - 1.15", delta="Mercados balanceados")
        mc4.metric("Gestión de Riesgo", "Kelly 1/4", delta="Tope 6% por juego")
        st.caption("🔍 **Reglas Cuantitativas:** Descomposición por minuto (Tasa × Minutos), Shrinkage Bayesiano hacia priors de liga por posición (C, F, G), y candado de correlación por partido.")

    saldo_creditos = consultar_saldo_odds_api()

    col_btn, col_chk, col_info = st.columns([1.2, 1.8, 1.3])
    with col_btn:
        btn_actualizar = st.button("🔄 Actualizar Líneas", use_container_width=True, type="primary")

    with col_chk:
        permitir_odds = st.checkbox(
            "Permitir The Odds API si Bovada falla",
            value=False,
            help=(
                "Bovada es 100% gratis a 0 créditos (requiere VPN o red sin bloqueo FortiGuard). "
                "Si marcas esta casilla, se consultará The Odds API si Bovada no responde, consumiendo créditos de tu plan mensual."
            )
        )

    with col_info:
        if saldo_creditos is not None:
            st.metric("Créditos The Odds API", f"{saldo_creditos} disp.", label_visibility="collapsed")
            st.caption(f"🎟️ The Odds API: **{saldo_creditos}** créditos")
        else:
            st.caption("🎟️ The Odds API: *Sin conexión*")

    if btn_actualizar:
        with st.spinner("Descargando líneas frescas y proyectando valor esperado (EV)..."):
            extraer_props_nba(usar_cache=False, permitir_odds_api=permitir_odds)
            df_fresco = generar_predicciones_props_hoy(usar_cache_bovada=True, permitir_odds_api=permitir_odds)
            st.cache_data.clear()

            origen = ESTADO_EXTRACCION.get("origen", "Desconocido")
            if not df_fresco.empty:
                st.success(f"¡Líneas actualizadas con éxito! Origen: **{origen}** ({len(df_fresco)} props analizados).")
                st.rerun()
            else:
                if ESTADO_EXTRACCION.get("bloqueo_firewall") and not permitir_odds:
                    st.warning(
                        "🛡️ **Firewall Detectado en tu Red (FortiGuard):** El firewall de tu red local bloqueó la conexión a Bovada. "
                        "Para actualizar a **0 créditos**, conéctate a una VPN (o tus datos móviles) y pulsa de nuevo. "
                        "O bien, marca la casilla **'Permitir The Odds API si Bovada falla'** si deseas usar créditos de tu cuenta."
                    )
                else:
                    st.info("ℹ️ No se encontraron líneas abiertas para hoy en este momento.")

    df_props = cargar_predicciones_props()
    df_bloqueado_hoy = _cargar_top5_bloqueado_hoy(df_props)

    if df_props.empty and df_bloqueado_hoy.empty:
        hoy_str = datetime.now(ZONA_CDMX).strftime("%d-%b-%Y")
        st.info(f"ℹ️ **Líneas de Props en Espera ({hoy_str})**: Las casas de apuestas aún no abren la totalidad de líneas de props individuales para hoy (suelen abrir entre 10:30 y 11:30 AM). Si estás en una red con bloqueo de firewall, recuerda activar tu VPN para 0 créditos o marcar la casilla de The Odds API.")
        return

    if df_props.empty and not df_bloqueado_hoy.empty:
        df_props = df_bloqueado_hoy.copy()

    # Controles y Filtros de Contexto (el filtro Top 5 de alta confianza es automático)
    st.markdown("---")
    c_partido, c_mercado, c_tipo = st.columns(3)

    # 1. Filtro por Partido
    partidos_unicos = ["Todos los partidos"] + sorted(df_props["game"].dropna().unique().tolist())
    partido_sel = c_partido.selectbox("🏟️ Partido:", partidos_unicos)

    # 2. Filtro por Mercado
    mercados_disp = sorted(df_props["market"].dropna().unique().tolist())
    opciones_mercado = {"Todos los mercados": None}
    for m in mercados_disp:
        etiqueta = NOMBRES_MERCADOS_ES.get(m, m)
        opciones_mercado[etiqueta] = m
    mercado_sel_label = c_mercado.selectbox("📊 Mercado:", list(opciones_mercado.keys()))
    mercado_sel = opciones_mercado[mercado_sel_label]

    # 3. Filtro por Selección
    tipo_sel = c_tipo.selectbox("🎯 Selección:", ["Todos", "Solo OVER", "Solo UNDER"])

    # Buscador de jugador
    busqueda_jugador = st.text_input("🔍 Buscar jugador específico (ej. Jokic, Curry, Edwards, Tatum):", "")

    # Aplicar Filtros de contexto + Selección Oficial Top 5 bloqueada (misma fuente de verdad que Rendimiento)
    sin_filtros_manuales = (
        partido_sel == "Todos los partidos"
        and mercado_sel is None
        and tipo_sel == "Todos"
        and not busqueda_jugador.strip()
    )

    if sin_filtros_manuales and not df_bloqueado_hoy.empty:
        df_filtrado = df_bloqueado_hoy.copy().reset_index(drop=True)
        st.caption(
            f"🔒 **Top {len(df_filtrado)} Oficial Bloqueado para hoy** — estos son exactamente los picks registrados "
            "para Rendimiento (no cambian durante el día ni se agregan props durante los partidos)."
        )
    else:
        df_filtrado = df_props.copy()
        if partido_sel != "Todos los partidos":
            df_filtrado = df_filtrado[df_filtrado["game"] == partido_sel]

        if mercado_sel:
            df_filtrado = df_filtrado[df_filtrado["market"] == mercado_sel]

        if tipo_sel == "Solo OVER":
            df_filtrado = df_filtrado[df_filtrado["pick_type"] == "OVER"]
        elif tipo_sel == "Solo UNDER":
            df_filtrado = df_filtrado[df_filtrado["pick_type"] == "UNDER"]

        if busqueda_jugador.strip():
            q = busqueda_jugador.strip().lower()
            df_filtrado = df_filtrado[df_filtrado["player_name"].str.lower().str.contains(q)]

        if (
            sin_filtros_manuales
            and "es_top5_oficial" in df_filtrado.columns
            and df_filtrado["es_top5_oficial"].fillna(False).astype(bool).any()
        ):
            df_filtrado = df_filtrado[df_filtrado["es_top5_oficial"].fillna(False).astype(bool)].copy()
            if "ranking_top_oficial" in df_filtrado.columns and df_filtrado["ranking_top_oficial"].notna().any():
                df_filtrado["_rank_ord"] = pd.to_numeric(df_filtrado["ranking_top_oficial"], errors="coerce").fillna(999)
                df_filtrado = df_filtrado.sort_values(by="_rank_ord", ascending=True).drop(columns=["_rank_ord"])
                df_filtrado = df_filtrado.head(TOP_N_PICKS).reset_index(drop=True)
            else:
                df_filtrado = seleccionar_top_props_diarios(df_filtrado, limite=TOP_N_PICKS).reset_index(drop=True)
        else:
            df_filtrado = seleccionar_top_props_diarios(
                df_filtrado,
                limite=TOP_N_PICKS,
                excluir_mercados=(mercado_sel is None),
            ).reset_index(drop=True)

    # KPIs de la Selección Top 5
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_filtrado = len(df_filtrado)
    kpi1.metric(f"🏆 Top {TOP_N_PICKS} Más Seguros", f"{total_filtrado} / {TOP_N_PICKS}")

    top_ev = df_filtrado["ev_pct"].max() if not df_filtrado.empty else 0.0
    kpi2.metric("Mejor EV%", f"+{top_ev:.1f}%" if top_ev > 0 else f"{top_ev:.1f}%")

    prob_media = (df_filtrado["model_prob"].mean() * 100.0) if not df_filtrado.empty else 0.0
    kpi3.metric("Prob. Media IA", f"{prob_media:.1f}%")

    cuota_media = df_filtrado["pick_odds_decimal"].median() if not df_filtrado.empty else 1.90
    kpi4.metric("Momio Promedio", f"{cuota_media:.2f} dec")

    st.markdown("---")

    if df_filtrado.empty:
        st.info("🛡️ Hoy no hay props que superen el umbral estricto de seguridad (Prob IA ≥ 54% y +EV). No mostramos picks sin valor.")
        return

    # Pestañas de Vista: Tarjetas vs Tabla
    tab_cards, tab_tabla = st.tabs([f"🏆 Top {TOP_N_PICKS} Oportunidades", "📋 Tabla Cuantitativa Top 5"])

    with tab_cards:
        c_h1, c_h3 = st.columns([3, 1])
        with c_h1:
            st.markdown(f"##### 🏆 Top {total_filtrado} Props Más Confiables del Día (+EV)")
        with c_h3:
            desplegar_todas_graficas = st.toggle("📊 Desplegar gráficas", value=False, key="nba_props_toggle_graficas")

        props_a_mostrar = df_filtrado.to_dict(orient="records")
        cols = st.columns(2)

        for i, p in enumerate(props_a_mostrar):
            with cols[i % 2]:
                _renderizar_tarjeta_prop(p, desplegar_grafica_directa=desplegar_todas_graficas, ranking_pos=i + 1)

    with tab_tabla:
        df_tabla = df_filtrado.copy()
        df_tabla["ranking"] = [etiqueta_top(i + 1) for i in range(len(df_tabla))]
        columnas_tabla = [
            "ranking", "player_name", "team", "market", "line", "projection",
            "pick_type", "pick_odds_american", "pick_odds_decimal",
            "model_prob", "implied_prob", "ev_pct", "hit_rate_season", "hit_rate_l5", "trend"
        ]
        columnas_presentes = [c for c in columnas_tabla if c in df_tabla.columns]
        df_display = df_tabla[columnas_presentes].copy()
        df_display.rename(columns={
            "ranking": "Top",
            "player_name": "Jugador",
            "team": "Equipo",
            "market": "Mercado",
            "line": "Línea",
            "projection": "Proy. Modelo",
            "pick_type": "Pick",
            "pick_odds_american": "Momio",
            "pick_odds_decimal": "Cuota Dec",
            "model_prob": "Prob. Modelo",
            "implied_prob": "Prob. Casa",
            "ev_pct": "EV %",
            "hit_rate_season": "Hit Rate Temp",
            "hit_rate_l5": "Hit Rate L5",
            "trend": "Tendencia",
        }, inplace=True)

        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "EV %": st.column_config.NumberColumn(format="+%.1f%%"),
                "Prob. Modelo": st.column_config.NumberColumn(format="%.1f%%"),
                "Prob. Casa": st.column_config.NumberColumn(format="%.1f%%"),
                "Hit Rate Temp": st.column_config.NumberColumn(format="%.0f%%"),
                "Hit Rate L5": st.column_config.NumberColumn(format="%.0f%%"),
            }
        )


def _renderizar_tarjeta_prop(p: Dict[str, Any], desplegar_grafica_directa: bool = False, ranking_pos: int = 1):
    """Dibuja una tarjeta individual usando el componente universal homologado."""
    nombre = p["player_name"]
    equipo = p["team"]
    mercado = NOMBRES_MERCADOS_ES.get(p["market"], p["market"])
    linea = p["line"]
    proy = p["projection"]
    pick = p["pick_type"]
    momio_am = p.get("pick_odds_american", "-110")
    cuota_dec = p.get("pick_odds_decimal", 1.909)
    ev = p["ev_pct"]
    estrellas = etiqueta_top(ranking_pos)
    tendencia = p.get("trend", "")
    boost_lesion = p.get("boost_lesion_pct", 0.0)
    desc_blowout = p.get("descuento_blowout_pct", 0.0)
    game_spr = float(p.get("game_spread", 0.0) or 0.0)

    alertas_list = []
    if boost_lesion > 0:
        if pick == "UNDER":
            alertas_list.append(f"⚠️ +{boost_lesion:.0f}% Uso por bajas")
        else:
            alertas_list.append(f"🚨 +{boost_lesion:.0f}% Uso por bajas en el equipo")

    if desc_blowout > 0:
        if pick == "OVER":
            alertas_list.append(f"🛡️ -{desc_blowout:.0f}% Minutos (Spread {game_spr:.1f} pts: riesgo de blowout)")
        else:
            alertas_list.append(f"🛡️ Minutos limitados por blowout (Spread {game_spr:.1f} pts)")

    alerta = " · ".join(alertas_list) if alertas_list else None
    rival_calc = p.get("away_team") if p.get("home_team") == equipo else p.get("home_team")

    render_tarjeta_universal(
        deporte="NBA",
        titulo=f"{nombre} ({equipo})",
        subtitulo=f"🏟️ {p.get('game', '')}",
        mercado=mercado,
        linea_casa=linea,
        proyeccion_modelo=proy,
        seleccion=f"{pick} {linea}",
        momio_americano=momio_am,
        cuota_decimal=cuota_dec,
        ev_pct=ev,
        estrellas=estrellas,
        tendencia=tendencia,
        alerta_contexto=alerta,
        jugador=nombre,
        equipo=equipo,
        rival=rival_calc,
        desplegar_grafica_directa=desplegar_grafica_directa,
        key_suffix=f"nba_prop_{p.get('bovada_game_id')}_{p.get('player_clean')}_{linea}",
        etiqueta_linea="Línea Bovada",
        etiqueta_proyeccion="Proyección",
        probabilidad_modelo=p.get("model_prob") or p.get("probabilidad"),
        probabilidad_implicita=p.get("fair_implied_prob") or p.get("implied_prob"),
    )

