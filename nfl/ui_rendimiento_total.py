"""Módulo de Rendimiento Total Consolidado NFL (OVERDOG AI).
Unifica en una sola visión ejecutiva:
1. Moneyline (Ganador Directo)
2. Totales de Partido (Over / Under)
3. Props de Jugadores (Yardas recepción, recepciones, pases, touchdowns, terrestres)

Presenta el mismo desglose visual jornada por jornada agrupado por partido que NBA,
con la identidad visual Gridiron Turf Neon de NFL.
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from core.calibracion_probabilidades import parsear_cuota_decimal
from core.constants import ZONA_CDMX
from core.db import get_db_connection
from core.filtro_top5 import TOP_N_PICKS, etiqueta_top

logger = logging.getLogger(__name__)

NOMBRES_MERCADOS = {
    "Moneyline": "Moneyline",
    "Totales": "Totales",
    "receiving_yards": "Yardas Recepción",
    "receptions": "Recepciones",
    "passing_yards": "Yardas Pase",
    "passing_tds": "TDs Pase",
    "rushing_yards": "Yardas Terrestres",
    "anytime_td": "Anytime TD",
}

NFL_NOMBRE_A_ABBR = {
    "ARIZONA CARDINALS": "ARI", "ATLANTA FALCONS": "ATL", "BALTIMORE RAVENS": "BAL",
    "BUFFALO BILLS": "BUF", "CAROLINA PANTHERS": "CAR", "CHICAGO BEARS": "CHI",
    "CINCINNATI BENGALS": "CIN", "CLEVELAND BROWNS": "CLE", "DALLAS COWBOYS": "DAL",
    "DENVER BRONCOS": "DEN", "DETROIT LIONS": "DET", "GREEN BAY PACKERS": "GB",
    "HOUSTON TEXANS": "HOU", "INDIANAPOLIS COLTS": "IND", "JACKSONVILLE JAGUARS": "JAX",
    "KANSAS CITY CHIEFS": "KC", "LAS VEGAS RAIDERS": "LV", "LOS ANGELES CHARGERS": "LAC",
    "LOS ANGELES RAMS": "LA", "MIAMI DOLPHINS": "MIA", "MINNESOTA VIKINGS": "MIN",
    "NEW ENGLAND PATRIOTS": "NE", "NEW ORLEANS SAINTS": "NO", "NEW YORK GIANTS": "NYG",
    "NEW YORK JETS": "NYJ", "PHILADELPHIA EAGLES": "PHI", "PITTSBURGH STEELERS": "PIT",
    "SAN FRANCISCO 49ERS": "SF", "SEATTLE SEAHAWKS": "SEA", "TAMPA BAY BUCCANEERS": "TB",
    "TENNESSEE TITANS": "TEN", "WASHINGTON COMMANDERS": "WAS",
    "LAR": "LA", "WSH": "WAS", "JAC": "JAX",
}


def _normalizar_equipo_nfl_clave(nombre: Any) -> str:
    s = str(nombre or "").strip().upper()
    return NFL_NOMBRE_A_ABBR.get(s, s)


def fecha_a_semana_nfl(dt: Any) -> Optional[int]:
    """Calcula la semana oficial NFL 2026 a partir de la fecha de juego (Semana 1 = 8 Sep 2026)."""
    if dt is None or pd.isna(dt):
        return None
    if isinstance(dt, datetime):
        dt = dt.date()
    elif isinstance(dt, str):
        try:
            dt = datetime.strptime(str(dt)[:10], "%Y-%m-%d").date()
        except Exception:
            return None
    inicio_temp = date(2026, 9, 8)
    dias = (dt - inicio_temp).days
    return int((dias // 7) + 1) if dias >= 0 else 1


def _enriquecer_metricas_nfl(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza cuotas decimales, probabilidades [0-1], EV%, claves de partido y selección legible."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    work = df.copy()
    work["fecha_str"] = work["fecha_str"].astype(str).str[:10]
    work["fecha"] = pd.to_datetime(work["fecha_str"], errors="coerce").dt.date
    work["mercado"] = work["mercado_raw"].map(lambda m: NOMBRES_MERCADOS.get(m, str(m or "")))
    work["unidades"] = pd.to_numeric(work["unidades"], errors="coerce")

    prob_num = pd.to_numeric(work["probabilidad"], errors="coerce").fillna(0.5)
    work["probabilidad"] = prob_num.where(prob_num <= 1.0, prob_num / 100.0)

    def _resolver_cuota_dec(r: pd.Series) -> float:
        cd = parsear_cuota_decimal(r.get("cuota_dec"))
        if cd is not None and cd > 1.0:
            return round(float(cd), 3)
        c = parsear_cuota_decimal(r.get("cuota"))
        if c is not None and c > 1.0:
            return round(float(c), 3)
        return 1.909

    work["cuota_dec_norm"] = work.apply(_resolver_cuota_dec, axis=1)
    work["ev_pct"] = ((work["probabilidad"] * work["cuota_dec_norm"] - 1.0) * 100.0).round(1)
    work["resultado"] = work["resultado"].fillna("PENDIENTE").astype(str).str.strip().str.upper()

    work["semana"] = pd.to_numeric(work["semana_raw"], errors="coerce")
    work["semana"] = work["semana"].fillna(work["fecha"].apply(fecha_a_semana_nfl)).astype("Int64")

    # Clave canónica de partido para agrupar Moneyline (nombre completo) + Totales/Props (siglas) en una misma tarjeta
    work["_vis_key"] = work["equipo_visitante"].apply(_normalizar_equipo_nfl_clave)
    work["_loc_key"] = work["equipo_local"].apply(_normalizar_equipo_nfl_clave)
    work["_partido_key"] = work["_vis_key"] + " @ " + work["_loc_key"]

    def _formatear_seleccion_fila(r: pd.Series) -> str:
        pilar = str(r.get("pilar") or "")
        sel = str(r.get("seleccion") or "").strip()
        jug = str(r.get("jugador") or "").strip()
        lin = str(r.get("linea") or "").strip()
        if pilar == "Props de Jugadores":
            base = sel
            if lin and lin.upper() not in ("N/D", "NONE", "NAN") and lin not in base:
                base = f"{base} {lin}".strip()
            if jug and jug.lower() not in ("equipo", "partido") and jug.lower() not in base.lower():
                return f"{jug} · {base}".strip(" ·")
            return base
        if pilar == "Totales" and lin and lin.upper() not in ("N/D", "NONE", "NAN") and lin not in sel:
            return f"{sel} {lin}".strip()
        return sel

    work["seleccion_display"] = work.apply(_formatear_seleccion_fila, axis=1)
    return work


def filtrar_y_rankear_nfl(df: pd.DataFrame, modo: str = "top5_mercado", limite: int = TOP_N_PICKS) -> pd.DataFrame:
    """Aplica ranking Top N por fecha/pilar o global en NFL (compatible con Moneyline, Totales y Props)."""
    if df is None or df.empty:
        out = df.iloc[0:0].copy() if df is not None else pd.DataFrame()
        if "ranking_top" not in out.columns:
            out["ranking_top"] = pd.Series(dtype=object)
        return out

    work = df.copy()
    conf_up = work["confianza"].fillna("").astype(str).str.strip().str.upper()
    work["_prio"] = conf_up.isin(("ALTA", "ELITE", "PICK", "CANDIDATO")).astype(int)
    work = work.sort_values(
        by=["fecha_str", "_prio", "probabilidad", "ev_pct"],
        ascending=[False, False, False, False],
        kind="mergesort",
    )

    if modo == "todos":
        work["_rk"] = work.groupby(["fecha_str", "pilar"], sort=False).cumcount() + 1
        work["ranking_top"] = work["_rk"].map(lambda x: etiqueta_top(x) if x <= limite else "")
        return work.drop(columns=["_prio", "_rk"], errors="ignore").reset_index(drop=True)

    if modo == "calificados":
        sub = work[work["ev_pct"] > 0.0].copy()
        sub["_rk"] = sub.groupby(["fecha_str", "pilar"], sort=False).cumcount() + 1
        sub["ranking_top"] = sub["_rk"].map(lambda x: etiqueta_top(x) if x <= limite else "")
        return sub.drop(columns=["_prio", "_rk"], errors="ignore").reset_index(drop=True)

    group_cols = ["fecha_str", "pilar"] if modo == "top5_mercado" else ["fecha_str"]
    work["_rk"] = work.groupby(group_cols, sort=False).cumcount() + 1
    sub = work[work["_rk"] <= int(limite)].copy()
    sub["ranking_top"] = sub["_rk"].apply(etiqueta_top)
    return sub.drop(columns=["_prio", "_rk"], errors="ignore").reset_index(drop=True)


@st.cache_data(ttl=30)
def cargar_rendimiento_consolidado_nfl() -> pd.DataFrame:
    """Extrae y unifica los tres registros oficiales de NFL desde MySQL con su respectiva semana."""
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor(dictionary=True)

        # 1. Moneyline
        c.execute("""
            SELECT id_prediccion, id_juego, fecha_cdmx as fecha_str, hora_cdmx, partido,
                   equipo_local, equipo_visita as equipo_visitante,
                   'Moneyline' as pilar, 'Moneyline' as mercado_raw,
                   'Equipo' as jugador, seleccion, 'N/D' as linea,
                   CONCAT(COALESCE(marcador_visita, 0), ' - ', COALESCE(marcador_local, 0)) as valor_real,
                   cuota_pick as cuota, cuota_dec, probabilidad_pick as probabilidad,
                   confianza, resultado_pick as resultado, beneficio_unidades as unidades,
                   NULL as semana_raw
            FROM nfl_predicciones_moneyline
            WHERE confianza IN ('ALTA', 'MEDIA')
        """)
        filas_ml = c.fetchall()

        # 2. Totales
        c.execute("""
            SELECT p.id_prediccion, p.id_juego, DATE_FORMAT(j.fecha, '%Y-%m-%d') as fecha_str, 'N/D' as hora_cdmx,
                   CONCAT(j.equipo_visitante, ' @ ', j.equipo_local) as partido,
                   j.equipo_local, j.equipo_visitante,
                   'Totales' as pilar, 'Totales' as mercado_raw,
                   'Partido' as jugador, p.seleccion, CAST(p.linea_total AS CHAR) as linea,
                   CAST(COALESCE(p.total_real, 'N/D') AS CHAR) as valor_real,
                   p.cuota_pick as cuota, NULL as cuota_dec,
                   p.probabilidad_pick / 100.0 as probabilidad,
                   p.estado_pick as confianza, p.resultado_pick as resultado,
                   p.beneficio_unidades as unidades,
                   CAST(j.semana AS CHAR) as semana_raw
            FROM nfl_predicciones_totales p
            JOIN nfl_juegos j ON j.id_juego = p.id_juego
            WHERE p.estado_pick = 'PICK'
        """)
        filas_tot = c.fetchall()

        # 3. Props
        c.execute("""
            SELECT p.id_proyeccion as id_prediccion, p.id_juego, DATE_FORMAT(j.fecha, '%Y-%m-%d') as fecha_str, 'N/D' as hora_cdmx,
                   CONCAT(j.equipo_visitante, ' @ ', j.equipo_local) as partido,
                   j.equipo_local, j.equipo_visitante,
                   'Props de Jugadores' as pilar, p.tipo_prop as mercado_raw,
                   ju.nombre as jugador, p.seleccion, CAST(p.linea AS CHAR) as linea,
                   CAST(COALESCE(p.valor_real, 'N/D') AS CHAR) as valor_real,
                   p.cuota_pick as cuota, NULL as cuota_dec,
                   p.probabilidad_pick as probabilidad,
                   p.estado_pick as confianza, p.resultado_pick as resultado,
                   p.beneficio_unidades as unidades,
                   CAST(j.semana AS CHAR) as semana_raw
            FROM nfl_proyecciones_props p
            JOIN nfl_juegos j ON j.id_juego = p.id_juego
            JOIN nfl_jugadores ju ON ju.id_jugador = p.id_jugador
            WHERE p.estado_pick IN ('CANDIDATO', 'REVISAR LESION')
        """)
        filas_props = c.fetchall()

    except Exception as exc:
        st.warning(f"Error conectando a base de datos NFL: {exc}")
        filas_ml, filas_tot, filas_props = [], [], []
    finally:
        if conn and conn.is_connected():
            conn.close()

    registros = filas_ml + filas_tot + filas_props
    if not registros:
        return pd.DataFrame()

    return _enriquecer_metricas_nfl(pd.DataFrame(registros))


def _resolver_titulo_y_marcador_partido(g_partido: pd.DataFrame) -> tuple[str, str, str]:
    """Devuelve (titulo_partido, hora_cdmx, marcador_pill) para una tarjeta de partido NFL."""
    # Preferir el nombre más largo/descriptivo de partido (ej. 'Dallas Cowboys @ Philadelphia Eagles' sobre 'DAL @ PHI')
    partidos_cand = [str(p).strip() for p in g_partido["partido"].dropna().tolist() if str(p).strip()]
    titulo = max(partidos_cand, key=len) if partidos_cand else str(g_partido["_partido_key"].iloc[0])

    horas_validas = [
        str(h).strip()
        for h in g_partido["hora_cdmx"].dropna().tolist()
        if str(h).strip() and str(h).strip().upper() not in ("N/D", "NONE", "NAN", "TBD")
    ]
    hora_str = horas_validas[0] if horas_validas else "Jornada NFL"

    # Buscar primero marcador estilo '24 - 17' (Moneyline)
    marcador = "N/D"
    for _, r in g_partido.iterrows():
        vr = str(r.get("valor_real") or "").strip()
        if "-" in vr and vr not in ("0 - 0", "N/D"):
            marcador = vr
            break

    # Si no hubo Moneyline, mostrar total real o real de prop del primer registro con dato
    if marcador == "N/D":
        for _, r in g_partido.iterrows():
            vr = str(r.get("valor_real") or "").strip()
            lin = str(r.get("linea") or "").strip()
            if vr and vr.upper() not in ("N/D", "NONE", "NAN", "0 - 0"):
                if lin and lin.upper() not in ("N/D", "NONE", "NAN"):
                    marcador = f"Real: {vr} (Línea {lin})"
                else:
                    marcador = f"Real: {vr}"
                break

    return titulo, hora_str, marcador


def render():
    """Renderiza la vista ejecutiva de Rendimiento Total Consolidado NFL."""
    st.markdown(
        """<div style="background: linear-gradient(135deg, #0d1e15 0%, #06110a 100%);
        border: 1px solid #1a422b; border-radius: 12px; padding: 1.1rem; margin-bottom: 1.2rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
        <div>
        <div style="font-size: 1.2rem; font-weight: 900; color: #ffffff;">
        🏆 RENDIMIENTO TOTAL CONSOLIDADO · <span style="color: #00e676;">NFL 360°</span>
        </div>
        <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 0.15rem;">
        Auditoría unificada a 1 unidad plana: <b>Moneyline + Totales de Partido + Props de Jugadores</b>.
        </div>
        </div>
        <div>
        <span style="background: #092416; color: #00e676; padding: 0.3rem 0.75rem; border-radius: 8px; font-size: 0.78rem; font-weight: 800; border: 1px solid #00e676;">
        AUDITORÍA OFICIAL EN VIVO
        </span>
        </div>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # Botón de liquidación en vivo con ESPN
    c_btn1, _ = st.columns([1.5, 2.5])
    with c_btn1:
        if st.button("🏈 Sincronizar y Liquidar con ESPN", type="primary", use_container_width=True):
            with st.spinner("Consultando marcadores y boxscores en ESPN..."):
                from nfl.actualizar_nfl import ejecutar_pipeline_nfl
                res = ejecutar_pipeline_nfl()
                cargar_rendimiento_consolidado_nfl.clear()
                msg = res.get("mensaje", "Liquidación completada.")
                st.toast(msg, icon="✅")
                st.rerun()

    df = cargar_rendimiento_consolidado_nfl()
    if df.empty:
        st.info("No hay registros de NFL disponibles en este momento.")
        return

    # Controles de Filtrado
    hoy_cdmx = datetime.now(ZONA_CDMX).date()
    semana_actual = fecha_a_semana_nfl(hoy_cdmx)
    semanas_disponibles = sorted([int(s) for s in df["semana"].dropna().unique()], reverse=True)

    with st.expander("🔍 Filtros de Auditoría: Semana, Estrategia, Periodo y Mercados", expanded=True):
        col_sem, col_f1, col_f2 = st.columns([1.2, 1.2, 1.6], gap="medium")

        with col_sem:
            opciones_semana = ["Todas las semanas"] + [
                f"Semana {s}" + (" (Actual)" if s == semana_actual else "") for s in semanas_disponibles
            ]
            semana_sel_str = st.selectbox(
                "🏈 Filtrar por Semana NFL:",
                opciones_semana,
                index=0,
                key="nfl_total_semana_sel",
            )

        with col_f1:
            periodo = st.selectbox(
                "Periodo / Fecha:",
                [
                    "Cualquier fecha (Toda la temporada)",
                    "Últimos 7 días",
                    "Últimos 14 días",
                    "Rango personalizado",
                ],
                key="nfl_total_periodo",
            )

        start_date = end_date = None
        if periodo == "Últimos 7 días":
            start_date = hoy_cdmx - timedelta(days=6)
            end_date = hoy_cdmx
        elif periodo == "Últimos 14 días":
            start_date = hoy_cdmx - timedelta(days=13)
            end_date = hoy_cdmx
        elif periodo == "Rango personalizado":
            c_r1, c_r2 = st.columns(2)
            start_date = c_r1.date_input("Desde", hoy_cdmx - timedelta(days=7), key="nfl_tot_start")
            end_date = c_r2.date_input("Hasta", hoy_cdmx, key="nfl_tot_end")

        df_comp = df.copy()
        if start_date and end_date:
            df_comp = df_comp[(df_comp["fecha"] >= start_date) & (df_comp["fecha"] <= end_date)]

        if semana_sel_str != "Todas las semanas":
            num_sem = int(semana_sel_str.replace("Semana ", "").split()[0])
            df_comp = df_comp[df_comp["semana"] == num_sem]

        with col_f2:
            mercados_disponibles = sorted(df_comp["mercado"].unique().tolist())
            mercados_sel = st.multiselect(
                "Mercados incluidos (vacío = todos):",
                options=mercados_disponibles,
                default=[],
                placeholder="Todos los mercados...",
                key="nfl_tot_mercados_sel",
            )

        if mercados_sel:
            df_comp = df_comp[df_comp["mercado"].isin(mercados_sel)]

        col_ex1, col_ex2, col_ex3 = st.columns(3)
        with col_ex1:
            mercados_excluir = st.multiselect(
                "🚫 Excluir mercados:",
                options=sorted(df["mercado"].unique().tolist()),
                default=[],
                placeholder="Ninguno excluido...",
                key="nfl_tot_excluir",
            )
            if mercados_excluir:
                df_comp = df_comp[~df_comp["mercado"].isin(mercados_excluir)]

        with col_ex2:
            modo_top_label = st.selectbox(
                "🏆 Corte de Estrategia:",
                [
                    "🏆 Top 5 por Mercado y Día",
                    "🔒 Top 5 Global del Día",
                    "✅ Todos los Calificados (+EV)",
                    "📋 Historial Completo",
                ],
                index=0,
                key="nfl_tot_modo_top",
            )
            mapa_modos = {
                "🏆 Top 5 por Mercado y Día": "top5_mercado",
                "🔒 Top 5 Global del Día": "top5_global",
                "✅ Todos los Calificados (+EV)": "calificados",
                "📋 Historial Completo": "todos",
            }
            modo_top_sel = mapa_modos[modo_top_label]

        with col_ex3:
            filtro_resultado = st.selectbox(
                "Estado de Resolución:",
                ["Todos los estados", "Solo Ganadas", "Solo Perdidas", "Solo Liquidados (Concluidos)", "Solo Pendientes"],
                key="nfl_tot_resultado_filtro",
            )

    df_f = filtrar_y_rankear_nfl(df_comp, modo=modo_top_sel, limite=TOP_N_PICKS)
    if filtro_resultado == "Solo Ganadas":
        df_f = df_f[df_f["resultado"] == "GANADA"]
    elif filtro_resultado == "Solo Perdidas":
        df_f = df_f[df_f["resultado"] == "PERDIDA"]
    elif filtro_resultado == "Solo Liquidados (Concluidos)":
        df_f = df_f[df_f["resultado"].isin(["GANADA", "PERDIDA", "PUSH"])]
    elif filtro_resultado == "Solo Pendientes":
        df_f = df_f[df_f["resultado"] == "PENDIENTE"]

    if df_f.empty:
        st.warning("No hay registros que coincidan con los filtros seleccionados.")
        return

    # Cálculos globales
    liquidados = df_f[df_f["resultado"].isin(["GANADA", "PERDIDA", "PUSH"])].copy()
    ganadas = int((liquidados["resultado"] == "GANADA").sum())
    perdidas = int((liquidados["resultado"] == "PERDIDA").sum())
    pushes = int((liquidados["resultado"] == "PUSH").sum())
    pendientes = int((df_f["resultado"] == "PENDIENTE").sum())

    total_evaluados = len(liquidados)
    win_rate = (ganadas / (ganadas + perdidas) * 100) if (ganadas + perdidas) > 0 else 0.0
    unidades_netas = float(liquidados["unidades"].sum(skipna=True))
    roi_global = (unidades_netas / total_evaluados * 100) if total_evaluados > 0 else 0.0

    # 4 Tarjetas Métricas Principales
    st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Picks Evaluados", f"{total_evaluados} picks", help=f"Pendientes: {pendientes}")
    with m2:
        st.metric("Acierto (Win Rate)", f"{win_rate:.1f}%", f"{ganadas}G - {perdidas}P" + (f" ({pushes} push)" if pushes > 0 else ""))
    with m3:
        st.metric("Beneficio Neto", f"{unidades_netas:+.2f} u")
    with m4:
        st.metric("ROI Consolidado", f"{roi_global:+.1f}%")

    st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)

    # 3 Pilares en 3 Columnas Destacadas
    st.subheader("📊 Desglose por Pilar de Mercado")
    c_p1, c_p2, c_p3 = st.columns(3)

    for pilar_nom, col_dest in [("Moneyline", c_p1), ("Totales", c_p2), ("Props de Jugadores", c_p3)]:
        sub_df = liquidados[liquidados["pilar"] == pilar_nom]
        sub_tot = len(sub_df)
        sub_g = int((sub_df["resultado"] == "GANADA").sum())
        sub_p = int((sub_df["resultado"] == "PERDIDA").sum())
        sub_u = float(sub_df["unidades"].sum(skipna=True))
        sub_wr = (sub_g / (sub_g + sub_p) * 100) if (sub_g + sub_p) > 0 else 0.0
        sub_roi = (sub_u / sub_tot * 100) if sub_tot > 0 else 0.0

        p_color = "#00e676" if sub_u > 0 else ("#ff5252" if sub_u < 0 else "#94a3b8")
        icono = "👑" if pilar_nom == "Moneyline" else ("🎯" if pilar_nom == "Totales" else "⚡")

        with col_dest:
            with st.container(border=True):
                st.markdown(
                    f"""<div style="font-weight: 800; font-size: 1.05rem; color: #ffffff; margin-bottom: 0.4rem;">
                    {icono} {pilar_nom}
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                    <span style="color: #94a3b8; font-size: 0.85rem;">Picks Evaluados:</span>
                    <span style="font-weight: 800; color: #ffffff;">{sub_tot}</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                    <span style="color: #94a3b8; font-size: 0.85rem;">Récord:</span>
                    <span style="font-weight: 800; color: #ffffff;">{sub_g}G - {sub_p}P ({sub_wr:.1f}%)</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                    <span style="color: #94a3b8; font-size: 0.85rem;">Unidades Netas:</span>
                    <span style="font-weight: 900; color: {p_color};">{sub_u:+.2f} u</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                    <span style="color: #94a3b8; font-size: 0.85rem;">Retorno (ROI):</span>
                    <span style="font-weight: 900; color: {p_color};">{sub_roi:+.1f}%</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # DESGLOSE VISUAL JORNADA POR JORNADA AGRUPADO POR PARTIDO (ESTILO NBA)
    # =========================================================================
    st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)
    st.subheader("📅 Desglose Jornada por Jornada")

    dias_esp = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    meses_esp = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

    fechas_en_vista = sorted(df_f["fecha_str"].dropna().unique().tolist(), reverse=True)
    max_dias_mostrar = 10

    for f_str in fechas_en_vista[:max_dias_mostrar]:
        df_dia_all = df_f[df_f["fecha_str"] == f_str].copy()
        df_dia_liq = df_dia_all[df_dia_all["resultado"].isin(["GANADA", "PERDIDA", "PUSH"])]
        tot_d = len(df_dia_liq)
        g_d = int((df_dia_liq["resultado"] == "GANADA").sum())
        p_d = int((df_dia_liq["resultado"] == "PERDIDA").sum())
        u_d = float(df_dia_liq["unidades"].sum(skipna=True))
        color_u_d = "#4ade80" if u_d > 0 else ("#f87171" if u_d < 0 else "#cbd5e1")

        try:
            f_obj = datetime.strptime(f_str, "%Y-%m-%d").date()
            f_bonita = f"{dias_esp[f_obj.weekday()]} {f_obj.day} de {meses_esp[f_obj.month - 1]}, {f_obj.year}"
        except Exception:
            f_bonita = f_str

        sem_d = df_dia_all["semana"].dropna().iloc[0] if df_dia_all["semana"].notna().any() else None
        etq_sem = f" · Semana {int(sem_d)}" if sem_d is not None else ""

        with st.expander(
            f"📅 {f_bonita}{etq_sem} · {g_d}G - {p_d}P · Balance: {u_d:+.2f} u ({len(df_dia_all)} picks)",
            expanded=(f_str == fechas_en_vista[0]),
        ):
            st.markdown(
                f"""<div style="display: flex; justify-content: space-between; align-items: center; background: #0a1b12;
                border: 1px solid #00e676; border-radius: 8px; padding: 0.65rem 0.9rem; margin-bottom: 0.8rem;">
                <div>
                <span style="font-weight: 800; color: #ffffff; font-size: 0.95rem;">JORNADA {f_str}{etq_sem.upper()}</span>
                <span style="color: #94a3b8; font-size: 0.8rem; margin-left: 0.5rem;">({tot_d} evaluados, {len(df_dia_all) - tot_d} pendientes)</span>
                </div>
                <div>
                <span style="color: #94a3b8; font-size: 0.8rem; font-weight: 700; margin-right: 0.4rem;">BALANCE JORNADA:</span>
                <span style="font-weight: 900; font-size: 1.05rem; color: {color_u_d};">{u_d:+.2f} u</span>
                </div>
                </div>""",
                unsafe_allow_html=True,
            )

            for _, g_partido in df_dia_all.groupby("_partido_key", sort=False):
                titulo_partido, h_cdmx, m_fin = _resolver_titulo_y_marcador_partido(g_partido)
                u_partido = float(g_partido["unidades"].sum(skipna=True))
                color_p = "#4ade80" if u_partido > 0 else ("#f87171" if u_partido < 0 else "#cbd5e1")

                with st.container(border=True):
                    st.markdown(
                        f"""<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
                        <span style="font-size: 0.8rem; color: #94a3b8;">⏰ {h_cdmx}</span>
                        <span style="font-size: 0.82rem; font-weight: 800; color: {color_p};">Balance: {u_partido:+.2f} u</span>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem;">
                        <div style="font-weight: 800; font-size: 1rem; color: #ffffff;">{titulo_partido}</div>
                        <div style="font-weight: 800; font-size: 0.88rem; color: #84CC16; background: rgba(132,204,22,0.12); padding: 0.22rem 0.6rem; border-radius: 6px; border: 1px solid rgba(132,204,22,0.35); font-family: var(--font-mono);">{m_fin}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                    for _, p_row in g_partido.iterrows():
                        res_p = p_row.get("resultado", "PENDIENTE")
                        u_p = p_row.get("unidades")
                        color_res = "#4ade80" if res_p == "GANADA" else ("#f87171" if res_p == "PERDIDA" else "#cbd5e1")
                        str_u = f"+{u_p:.2f} u" if (pd.notna(u_p) and u_p > 0) else (f"{u_p:.2f} u" if pd.notna(u_p) else "0.00 u")

                        pilar_p = str(p_row.get("pilar") or "NFL")
                        color_badge = (
                            "#ffd166" if pilar_p == "Moneyline"
                            else ("#00e676" if pilar_p == "Totales" else ("#06d6a0" if pilar_p == "Spread" else "#a78bfa"))
                        )
                        badge_rank = str(p_row.get("ranking_top") or "").strip() or str(p_row.get("confianza") or "")
                        ev_val = float(p_row.get("ev_pct") or 0.0)
                        cuota_dec_val = float(p_row.get("cuota_dec_norm") or 1.91)
                        prob_val = float(p_row.get("probabilidad") or 0.5) * 100.0
                        sel_txt = str(p_row.get("seleccion_display") or p_row.get("seleccion") or "")
                        mkt_txt = str(p_row.get("mercado") or pilar_p)

                        st.markdown(
                            f"""<div style="background: #09140e; border-radius: 6px; padding: 0.5rem 0.75rem; margin-bottom: 0.35rem; display: flex; justify-content: space-between; align-items: center; gap: 0.6rem; flex-wrap: wrap;">
                            <div>
                            <span style="background: #0f2419; color: {color_badge}; border: 1px solid {color_badge}; font-size: 0.72rem; font-weight: 800; padding: 0.15rem 0.45rem; border-radius: 4px; margin-right: 0.4rem;">{mkt_txt}</span>
                            <span style="font-weight: 700; color: #ffffff; font-size: 0.9rem;">{sel_txt}</span>
                            <span style="color: #84CC16; font-size: 0.78rem; font-weight: 750; margin-left: 0.4rem; font-family: var(--font-mono);">{badge_rank} ({ev_val:+.1f}% EV)</span>
                            <span style="color: #94a3b8; font-size: 0.78rem; margin-left: 0.4rem;">(Cuota: {cuota_dec_val:.2f} · Prob: {prob_val:.1f}%)</span>
                            </div>
                            <div style="font-weight: 900; font-size: 0.92rem; color: {color_res};">
                            {res_p} ({str_u})
                            </div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

    if len(fechas_en_vista) > max_dias_mostrar:
        st.info(f"ℹ️ Mostrando las {max_dias_mostrar} jornadas más recientes de {len(fechas_en_vista)}. Utiliza los filtros superiores para aislar cualquier semana o fecha específica.")

    # Desglose interactivo Semana a Semana (si hay más de 1 semana visible)
    semanas_en_vista = sorted(df_f["semana"].dropna().unique().tolist())
    if len(semanas_en_vista) > 1:
        st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)
        with st.expander("📅 Resumen Comparativo Semana a Semana", expanded=False):
            filas_semanas = []
            for s in sorted(semanas_en_vista, reverse=True):
                sub_sem = liquidados[liquidados["semana"] == s]
                tot_s = len(sub_sem)
                g_s = int((sub_sem["resultado"] == "GANADA").sum())
                p_s = int((sub_sem["resultado"] == "PERDIDA").sum())
                u_s = float(sub_sem["unidades"].sum(skipna=True))
                wr_s = (g_s / (g_s + p_s) * 100) if (g_s + p_s) > 0 else 0.0
                roi_s = (u_s / tot_s * 100) if tot_s > 0 else 0.0
                filas_semanas.append({
                    "Semana": f"Semana {s}" + (" (Actual)" if s == semana_actual else ""),
                    "Picks Evaluados": tot_s,
                    "Récord": f"{g_s}G - {p_s}P",
                    "Acierto (%)": wr_s,
                    "Unidades Netas (u)": u_s,
                    "ROI (%)": roi_s,
                })

            df_semanas_summary = pd.DataFrame(filas_semanas)
            st.dataframe(
                df_semanas_summary,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Semana": st.column_config.TextColumn("Semana NFL", width="medium"),
                    "Picks Evaluados": st.column_config.NumberColumn("Picks", width="small"),
                    "Récord": st.column_config.TextColumn("Récord (G - P)", width="small"),
                    "Acierto (%)": st.column_config.NumberColumn("Win Rate", format="%.1f%%"),
                    "Unidades Netas (u)": st.column_config.NumberColumn("Unidades", format="%+.2f u"),
                    "ROI (%)": st.column_config.NumberColumn("ROI", format="%+.1f%%"),
                },
            )

    st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)

    # Tabla Detallada de Auditoría
    st.subheader(f"📋 Auditoría Completa de Picks NFL ({len(df_f)} registros)")

    display_df = df_f[[
        "semana", "fecha_str", "partido", "jugador", "pilar", "mercado",
        "seleccion_display", "ranking_top", "ev_pct", "linea", "valor_real",
        "cuota_dec_norm", "probabilidad", "resultado", "unidades",
    ]].copy()

    display_df["semana"] = display_df["semana"].map(lambda s: f"Semana {s}" if pd.notna(s) else "N/D")
    display_df["probabilidad"] = display_df["probabilidad"] * 100.0

    display_df = display_df.rename(columns={
        "semana": "Semana",
        "fecha_str": "Fecha",
        "partido": "Partido",
        "jugador": "Jugador / Sujeto",
        "pilar": "Pilar",
        "mercado": "Mercado",
        "seleccion_display": "Selección",
        "ranking_top": "Ranking",
        "ev_pct": "EV %",
        "linea": "Línea",
        "valor_real": "Real (ESPN)",
        "cuota_dec_norm": "Momio",
        "probabilidad": "Prob. Modelo",
        "resultado": "Resultado",
        "unidades": "Unidades (u)",
    })

    table_cfg = {
        "Semana": st.column_config.TextColumn("Semana", width="small"),
        "Fecha": st.column_config.TextColumn("Fecha", width="small"),
        "Partido": st.column_config.TextColumn("Partido", width="medium"),
        "Jugador / Sujeto": st.column_config.TextColumn("Jugador", width="medium"),
        "Pilar": st.column_config.TextColumn("Pilar", width="small"),
        "Mercado": st.column_config.TextColumn("Mercado", width="medium"),
        "Selección": st.column_config.TextColumn("Selección", width="medium"),
        "Ranking": st.column_config.TextColumn("Top", width="small"),
        "EV %": st.column_config.NumberColumn("EV %", format="%+.1f%%", width="small"),
        "Línea": st.column_config.TextColumn("Línea", width="small"),
        "Real (ESPN)": st.column_config.TextColumn("Real (ESPN)", width="small"),
        "Momio": st.column_config.NumberColumn("Momio", format="%.2f", width="small"),
        "Prob. Modelo": st.column_config.NumberColumn("Prob.", format="%.1f%%", width="small"),
        "Resultado": st.column_config.TextColumn("Resultado", width="small"),
        "Unidades (u)": st.column_config.NumberColumn("Unidades", format="%+.2f u"),
    }

    st.dataframe(display_df, hide_index=True, use_container_width=True, column_config=table_cfg)

    tag_sem = semana_sel_str.lower().replace(" ", "_").replace("(", "").replace(")", "")
    csv_data = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Descargar Auditoría NFL Consolidada (CSV)",
        data=csv_data,
        file_name=f"rendimiento_total_nfl_{tag_sem}.csv",
        mime="text/csv",
    )
