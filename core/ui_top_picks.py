"""Módulo para recolectar y renderizar los Picks Candado del Día (+EV) combinando todos los deportes."""
from __future__ import annotations
import logging

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st

from core.constants import ZONA_CDMX
from core.filtro_top5 import (
    CONFIANZAS_EXCLUIDAS,
    MERCADOS_PROPS_NBA_EXCLUIDOS_TOP5,
    TOP_N_PICKS,
    etiqueta_top,
)
from core.ui_boleta import parsear_cuota_decimal, obtener_boleta, alternar_en_boleta, esta_en_boleta

RAIZ = Path(__file__).resolve().parents[1]


@st.cache_data(ttl=60)
def obtener_picks_candado_del_dia(max_picks: int = TOP_N_PICKS, modo: str = "global") -> list[dict]:
    """Recolecta y clasifica las mejores recomendaciones del día de todos los deportes con mayor seguridad y +EV.

    Modos disponibles:
      - 'global': Los Top 5 picks más seguros y con mayor EV% de cualquier deporte (sin duplicar jugador/partido).
      - 'balanceado': Garantiza presencia multi-deporte (1 mejor de NBA, 1 mejor de NFL, 1 mejor de Fútbol + los mejores restantes hasta 5).
      - 'props': Únicamente props individuales de jugadores con alta confianza y valor esperado.
      - 'juegos': Únicamente mercados de juego directo (Moneyline, Totales y Spread).
    """
    hoy_cdmx = datetime.now(ZONA_CDMX).strftime("%Y-%m-%d")
    candidatos = []

    # 1. NBA Props de Jugadores (Alta confianza + EV)
    p_nba_props = RAIZ / "data" / "nba" / "predictions" / "predicciones_props_nba_hoy.json"
    if p_nba_props.exists():
        try:
            with open(p_nba_props, "r", encoding="utf-8") as f:
                data_props = json.load(f)
            # Usar la misma fuente de verdad oficial (es_top5_oficial) que Player Props y Rendimiento
            oficiales_props = [p for p in data_props if bool(p.get("es_top5_oficial"))]
            if oficiales_props:
                oficiales_props.sort(key=lambda p: (p.get("ranking_top_oficial") or 999, -float(p.get("model_prob") or 0.0)))
                fuente_props = oficiales_props
            else:
                fuente_props = data_props
            seen_players = set()
            for p in fuente_props:
                f_j = str(p.get("fecha") or "")[:10]
                if f_j and f_j < hoy_cdmx:
                    continue
                if str(p.get("market") or "").strip() in MERCADOS_PROPS_NBA_EXCLUIDOS_TOP5:
                    continue
                if str(p.get("stars") or "").strip() == "⚪":
                    continue
                player = p.get("player_name") or p.get("player_clean", "")
                if player in seen_players:
                    continue
                prob = float(p.get("model_prob") or 0.5)
                c_am = str(p.get("pick_odds_american") or "-110")
                c_dec = float(p.get("pick_odds_decimal") or parsear_cuota_decimal(c_am))
                ev = float(p.get("ev_pct") or ((prob * c_dec - 1.0) * 100.0))

                if ev >= 2.0 and prob >= 0.54:
                    seen_players.add(player)
                    candidatos.append({
                        "id": f"NBA_PROP_{player}_{p.get('market')}_{p.get('pick_type')}_{p.get('line')}",
                        "deporte": "NBA",
                        "icono": "🏀",
                        "tipo": "Prop",
                        "color": "#F97316",
                        "color_bg": "rgba(249, 115, 22, 0.13)",
                        "color_border": "rgba(249, 115, 22, 0.35)",
                        "liga": "NBA · Props Jugador",
                        "partido": p.get("game") or f"{p.get('away_team', '')} @ {p.get('home_team', '')}",
                        "fecha": p.get("fecha") or hoy_cdmx,
                        "hora": p.get("hora") or "",
                        "mercado": f"Prop · {p.get('market', 'Jugador')}",
                        "seleccion": f"{player} {p.get('pick_type', 'UNDER')} {p.get('line')}",
                        "cuota": c_am,
                        "cuota_dec": c_dec,
                        "probabilidad": prob,
                        "edge": round(prob - (1.0 / c_dec if c_dec > 0 else 0.5238), 4),
                        "ev_pct": round(ev, 1),
                        "confianza": str(p.get("confidence") or "ALTA").upper(),
                        "pagina": "pages/4_🏀_NBA.py",
                        "detalle": p.get("trend") or f"Proyección {p.get('projection')} vs línea {p.get('line')}",
                    })
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 2. NBA Mercados de Juego (Totales, Spread, Moneyline)
    p_nba_games = RAIZ / "data" / "nba" / "predictions" / "predicciones_nba_hoy.json"
    if p_nba_games.exists():
        try:
            with open(p_nba_games, "r", encoding="utf-8") as f:
                data_nba = json.load(f)
            for j in data_nba:
                f_j = str(j.get("fecha_cdmx") or j.get("fecha", ""))[:10]
                if f_j and f_j < hoy_cdmx:
                    continue
                estado = str(j.get("estado", "")).upper()
                res = str(j.get("resultado", "PENDIENTE")).upper()
                if "FINAL" in estado or res in ["GANADA", "PERDIDA", "PUSH"]:
                    continue

                conf = str(j.get("confianza") or "MEDIA").strip().upper()
                if conf in CONFIANZAS_EXCLUIDAS or conf not in ("ALTA", "MEDIA"):
                    continue

                prob = float(j.get("pick_probabilidad") or 0.5)
                c_am = str(j.get("pick_cuota") or "-110")
                c_dec = float(j.get("pick_cuota_dec") or parsear_cuota_decimal(c_am))
                ev = float(j.get("pick_ev") or ((prob * c_dec - 1.0) * 100.0))

                if ev > 0.0 and prob >= 0.53:
                    candidatos.append({
                        "id": f"NBA_GAME_{j.get('id_evento')}_{j.get('pick_mercado')}_{j.get('pick_seleccion')}",
                        "deporte": "NBA",
                        "icono": "🏀",
                        "tipo": "Juego",
                        "color": "#F97316",
                        "color_bg": "rgba(249, 115, 22, 0.13)",
                        "color_border": "rgba(249, 115, 22, 0.35)",
                        "liga": "NBA · Baloncesto",
                        "partido": j.get("partido") or f"{j.get('equipo_visita', '')} @ {j.get('equipo_local', '')}",
                        "fecha": j.get("fecha_cdmx") or hoy_cdmx,
                        "hora": j.get("hora_cdmx") or "",
                        "mercado": j.get("pick_mercado", "Totales"),
                        "seleccion": j.get("pick_seleccion", ""),
                        "cuota": c_am,
                        "cuota_dec": c_dec,
                        "probabilidad": prob,
                        "edge": float(j.get("pick_edge") or 0.0),
                        "ev_pct": round(ev, 1),
                        "confianza": conf,
                        "pagina": "pages/4_🏀_NBA.py",
                        "detalle": j.get("pick_detalle") or f"Línea de casa {j.get('linea_total', '')}",
                    })
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 3. NFL Moneyline
    p_nfl = RAIZ / "data" / "nfl" / "predictions" / "predicciones_nfl_moneyline.json"
    if p_nfl.exists():
        try:
            with open(p_nfl, "r", encoding="utf-8") as f:
                data_nfl = json.load(f)
            for j in data_nfl:
                f_j = str(j.get("fecha_cdmx") or j.get("gameday", ""))[:10]
                if f_j and f_j < hoy_cdmx:
                    continue
                estado = str(j.get("estado", "")).upper()
                res = str(j.get("resultado_pick", "PENDIENTE")).upper()
                if "FINAL" in estado or res in ["GANADA", "PERDIDA", "PUSH"]:
                    continue

                conf = str(j.get("confianza") or "MEDIA").strip().upper()
                if conf in CONFIANZAS_EXCLUIDAS or conf not in ("ALTA", "MEDIA"):
                    continue

                prob = float(j.get("pick_probabilidad") or j.get("prob_pick_ml", 0.5))
                c_am = str(j.get("pick_cuota") or j.get("momio_pick_ml", "-110"))
                c_dec = float(j.get("pick_cuota_dec") or parsear_cuota_decimal(c_am))
                ev = float(j.get("ev_estimado") or ((prob * c_dec - 1.0) * 100.0))

                if ev > 0.0 and prob >= 0.53:
                    candidatos.append({
                        "id": f"NFL_ML_{j.get('id_evento')}_{j.get('pick_seleccion')}",
                        "deporte": "NFL",
                        "icono": "🏈",
                        "tipo": "Juego",
                        "color": "#84CC16",
                        "color_bg": "rgba(132, 204, 22, 0.13)",
                        "color_border": "rgba(132, 204, 22, 0.35)",
                        "liga": f"NFL · Semana {j.get('semana', 'Actual')}",
                        "partido": j.get("partido") or f"{j.get('equipo_visita', '')} @ {j.get('equipo_local', '')}",
                        "fecha": j.get("fecha_cdmx") or j.get("gameday", ""),
                        "hora": j.get("hora_cdmx") or "",
                        "mercado": "Moneyline",
                        "seleccion": j.get("pick_seleccion", j.get("pick_moneyline", "")),
                        "cuota": c_am,
                        "cuota_dec": c_dec,
                        "probabilidad": prob,
                        "edge": float(j.get("pick_edge") or 0.0),
                        "ev_pct": round(ev, 1),
                        "confianza": conf,
                        "pagina": "pages/2_🏈_NFL.py",
                        "detalle": j.get("pick_detalle") or "Ventaja matemática en Moneyline",
                    })
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 3b. NFL Spread / ATS (solo recomendar == True y +EV)
    p_nfl_sp = RAIZ / "data" / "nfl" / "predictions" / "predicciones_nfl_spread.json"
    if p_nfl_sp.exists():
        try:
            with open(p_nfl_sp, "r", encoding="utf-8") as f:
                data_sp = json.load(f)
            preds_sp = data_sp.get("predicciones", []) if isinstance(data_sp, dict) else data_sp
            for j in preds_sp:
                if not j.get("recomendar"):
                    continue
                f_j = str(j.get("gameday") or "")[:10]
                if f_j and f_j < hoy_cdmx:
                    continue
                prob = float(j.get("prob_seleccion") or 0.5)
                ev = float(j.get("ev_esperado_pct") or 0.0)
                if ev > 0.0 and prob >= 0.53:
                    linea_pk = j.get("linea_pick", "")
                    sel_sp = f"{j.get('pick', '')} {linea_pk}".strip()
                    partido_sp = f"{j.get('away_team', '')} @ {j.get('home_team', '')}".strip()
                    candidatos.append({
                        "id": f"NFL_SPREAD_{partido_sp}_{sel_sp}",
                        "deporte": "NFL",
                        "icono": "🏈",
                        "tipo": "Juego",
                        "color": "#84CC16",
                        "color_bg": "rgba(132, 204, 22, 0.13)",
                        "color_border": "rgba(132, 204, 22, 0.35)",
                        "liga": f"NFL · Spread ATS",
                        "partido": partido_sp,
                        "fecha": j.get("gameday") or hoy_cdmx,
                        "hora": "",
                        "mercado": "Spread (ATS)",
                        "seleccion": sel_sp,
                        "cuota": "-110",
                        "cuota_dec": 1.909,
                        "probabilidad": prob,
                        "edge": float(j.get("edge_modelo") or 0.0),
                        "ev_pct": round(ev, 1),
                        "confianza": "ALTA",
                        "pagina": "pages/2_🏈_NFL.py",
                        "detalle": f"Cobertura estimada {prob*100:.1f}% vs -110",
                    })
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 4. Fútbol Mundial (8 Ligas)
    p_futbol = RAIZ / "data" / "futbol" / "predicciones_futbol_mundial.json"
    if not p_futbol.exists():
        p_futbol = RAIZ / "data" / "futbol" / "predicciones_futbol.json"
    if p_futbol.exists():
        try:
            with open(p_futbol, "r", encoding="utf-8") as f:
                data_futbol = json.load(f)
            for j in data_futbol:
                f_j = str(j.get("fecha_cdmx") or j.get("fecha", ""))[:10]
                if f_j and f_j < hoy_cdmx:
                    continue
                estado = str(j.get("estado", "")).upper()
                res = str(j.get("resultado_pick", "PENDIENTE")).upper()
                if "FINAL" in estado or "FULL_TIME" in estado or res in ["GANADA", "PERDIDA", "PUSH"]:
                    continue

                conf = str(j.get("confianza") or "MEDIA").strip().upper()
                if conf in CONFIANZAS_EXCLUIDAS or conf not in ("ALTA", "MEDIA"):
                    continue

                prob = float(j.get("pick_probabilidad") or 0.5)
                c_am = str(j.get("pick_cuota") or "-110")
                c_dec = float(j.get("pick_cuota_dec") or parsear_cuota_decimal(c_am))
                ev = float(j.get("pick_ev") or ((prob * c_dec - 1.0) * 100.0))

                if ev > 0.0 and prob >= 0.53:
                    candidatos.append({
                        "id": f"FUTBOL_{j.get('id_evento')}_{j.get('pick_mercado')}_{j.get('pick_seleccion')}",
                        "deporte": "Fútbol",
                        "icono": "⚽",
                        "tipo": "Juego",
                        "color": "#10B981",
                        "color_bg": "rgba(16, 185, 129, 0.13)",
                        "color_border": "rgba(16, 185, 129, 0.35)",
                        "liga": f"{j.get('liga_bandera', '')} {j.get('liga_nombre', 'Fútbol')}".strip(),
                        "partido": j.get("partido") or f"{j.get('equipo_visita', '')} @ {j.get('equipo_local', '')}",
                        "fecha": j.get("fecha_cdmx") or j.get("fecha", ""),
                        "hora": j.get("hora_cdmx") or "",
                        "mercado": j.get("pick_mercado", "Fútbol"),
                        "seleccion": j.get("pick_seleccion", ""),
                        "cuota": c_am,
                        "cuota_dec": c_dec,
                        "probabilidad": prob,
                        "edge": float(j.get("pick_edge") or 0.0),
                        "ev_pct": round(ev, 1),
                        "confianza": conf,
                        "pagina": "pages/3_⚽_Futbol.py",
                        "detalle": j.get("pick_detalle") or "Modelo xG y ventaja en momio",
                    })
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # Filtrar según modo
    if modo == "props":
        candidatos = [c for c in candidatos if c.get("tipo") == "Prop"]
    elif modo == "juegos":
        candidatos = [c for c in candidatos if c.get("tipo") == "Juego"]

    # Ordenar estrictamente por seguridad (confianza + probabilidad) y mayor EV%
    candidatos.sort(
        key=lambda x: (
            1 if str(x.get("confianza", "")).upper() == "ALTA" else 0,
            round(x.get("probabilidad", 0.0), 4),
            round(x.get("ev_pct", 0.0), 2),
        ),
        reverse=True,
    )

    if modo == "balanceado":
        # Asegura representación de los 3 deportes activos (1 NBA, 1 NFL, 1 Fútbol)
        balanceados = []
        deportes_cubiertos = set()
        for dep in ["NBA", "NFL", "Fútbol"]:
            pick_dep = next((c for c in candidatos if c["deporte"] == dep), None)
            if pick_dep:
                balanceados.append(pick_dep)
                deportes_cubiertos.add(pick_dep["id"])
        # Completar hasta max_picks con los restantes de mayor seguridad y EV
        for c in candidatos:
            if len(balanceados) >= max_picks:
                break
            if c["id"] not in deportes_cubiertos:
                balanceados.append(c)
                deportes_cubiertos.add(c["id"])
        resultado = balanceados[:max_picks]
    else:
        # Modo global o filtrado: deduplicar para que no haya dos picks del mismo partido
        resultado = []
        seen_matches = set()
        for c in candidatos:
            match_key = f"{c['deporte']}_{c['partido']}"
            if match_key in seen_matches:
                continue
            seen_matches.add(match_key)
            resultado.append(c)
            if len(resultado) >= max_picks:
                break

    for idx, item in enumerate(resultado):
        item["estrellas"] = etiqueta_top(idx + 1)
    return resultado


# Alias de retrocompatibilidad
def obtener_top_picks_del_dia(max_picks: int = TOP_N_PICKS) -> list[dict]:
    return obtener_picks_candado_del_dia(max_picks=max_picks, modo="global")


def render_top_picks_section():
    """Renderiza la sección destacada de Top 5 Picks Más Confiables del Día (+EV) con botón de boleta rápida."""
    # Control de Modo de Candados
    if "candados_modo" not in st.session_state:
        st.session_state["candados_modo"] = "global"

    opciones_modo = {
        "🔥 Top 5 Más Seguros Global": "global",
        "🌐 Balance Multi-Deporte (NBA, NFL, Fútbol)": "balanceado",
        "📊 Solo Props de Jugador": "props",
        "🏟️ Solo Mercados de Juego (ML / Totales / Spread)": "juegos",
    }

    # Encabezado limpio Obsidian Quant
    st.markdown(
        '<div class="oq-section-head">'
        '<span class="oq-section-title">🔒 Top 5 Picks Candado del Día</span>'
        '<span style="font-size:0.68rem; font-weight:750; color:#FBBF24; background:rgba(245,158,11,0.12); '
        'border:1px solid rgba(245,158,11,0.32); padding:0.18rem 0.55rem; border-radius:999px; letter-spacing:0.05em;">'
        'ALTA CONFIANZA · +EV</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Selector de modalidad rápida
    modo_sel_label = st.radio(
        "Filtro de Candados",
        list(opciones_modo.keys()),
        horizontal=True,
        label_visibility="collapsed",
        key="radio_candados_modo",
    )
    modo_activo = opciones_modo.get(modo_sel_label, "global")

    candados = obtener_picks_candado_del_dia(max_picks=TOP_N_PICKS, modo=modo_activo)
    if not candados:
        st.info("No hay pronósticos activos con Valor Esperado positivo (+EV) para los filtros seleccionados.")
        return

    # Barra de Acción Rápida
    todos_en_boleta = all(esta_en_boleta(p["id"]) for p in candados)
    col_act1, col_act2 = st.columns([3, 1.5], gap="small")

    with col_act1:
        avg_ev = sum(p["ev_pct"] for p in candados) / len(candados)
        st.caption(f"Mostrando **{len(candados)} picks candado** · EV promedio: **+{avg_ev:.1f}%**")

    with col_act2:
        if todos_en_boleta:
            st.markdown(
                '<div style="text-align:right;">'
                '<span style="background:rgba(16,185,129,0.12); color:#34D399; border:1px solid rgba(16,185,129,0.35); '
                'padding:0.32rem 0.7rem; border-radius:8px; font-size:0.78rem; font-weight:750;">'
                '✅ Todos en tu Boleta</span></div>',
                unsafe_allow_html=True,
            )
        else:
            if st.button("⚡ Agregar todos a Boleta", key="btn_agregar_todos_candados", type="primary", use_container_width=True):
                for p in candados:
                    if not esta_en_boleta(p["id"]):
                        slip_item = {
                            "id": p["id"],
                            "deporte": p["deporte"],
                            "icono": p["icono"],
                            "partido": p["partido"],
                            "mercado": p["mercado"],
                            "seleccion": p["seleccion"],
                            "cuota": p["cuota"],
                            "cuota_dec": p["cuota_dec"],
                            "prob": p["probabilidad"],
                        }
                        alternar_en_boleta(slip_item)
                st.toast(f"🔒 {len(candados)} Picks Candado agregados a tu Boleta.", icon="✅")
                st.rerun()

    from core.ui_boleta import render_boton_boleta, render_widget_boleta

    # Grilla limpia de máximo 3 columnas por fila (legibilidad perfecta en laptop y desktop)
    cols_per_row = min(3, max(1, len(candados)))
    for row_start in range(0, len(candados), cols_per_row):
        row_items = candados[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for offset, p in enumerate(row_items):
            idx = row_start + offset
            with cols[offset]:
                hora_str = f"{p['hora']} CDMX" if p.get("hora") else "Hoy"
                cuota_str = p.get("cuota") or "N/D"
                sport_key = p["deporte"].lower().replace("ú", "u")
                ev_val = float(p.get("ev_pct") or 0.0)

                card_html = (
                    f'<div class="top-pick-card" style="border-top: 2px solid {p["color"]};">'
                    f'<div>'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem;">'
                    f'<span class="top-pick-badge" style="background:{p["color_bg"]}; color:{p["color"]}; border:1px solid {p["color_border"]};">'
                    f'{p["icono"]} {p["liga"]}'
                    f'</span>'
                    f'<span style="font-size:0.71rem; color:#687385; font-weight:600; font-family:var(--font-mono);">'
                    f'{hora_str}'
                    f'</span>'
                    f'</div>'
                    f'<div class="top-pick-match">{p["partido"]}</div>'
                    f'<div class="top-pick-box">'
                    f'<div style="font-size:0.66rem; color:#687385; text-transform:uppercase; font-weight:700; letter-spacing:0.06em;">'
                    f'{p["mercado"]}'
                    f'</div>'
                    f'<div class="top-pick-sel">{p["seleccion"]}</div>'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; font-size:0.74rem; color:#9AA4B2; font-family:var(--font-mono);">'
                    f'<span>Momio: <b style="color:#F3F5F9;">{cuota_str}</b></span>'
                    f'<span style="color:#FBBF24; font-weight:750;">{p.get("estrellas", etiqueta_top(idx + 1))}</span>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                    f'<div style="display:flex; justify-content:space-between; align-items:flex-end; margin-top:0.2rem;">'
                    f'<div>'
                    f'<div style="font-size:0.64rem; color:#687385; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;">Prob. IA</div>'
                    f'<div class="top-pick-prob" style="color:{p["color"]};">{p["probabilidad"]*100:.1f}%</div>'
                    f'</div>'
                    f'<span style="background:rgba(34,197,94,0.12); color:#22C55E; border:1px solid rgba(34,197,94,0.32); '
                    f'padding:0.22rem 0.58rem; border-radius:6px; font-size:0.78rem; font-weight:800; font-family:var(--font-mono);">'
                    f'+{ev_val:.1f}% EV</span>'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

                slip_item = {
                    "id": p["id"],
                    "deporte": p["deporte"],
                    "icono": p["icono"],
                    "partido": p["partido"],
                    "mercado": p["mercado"],
                    "seleccion": p["seleccion"],
                    "cuota": cuota_str,
                    "cuota_dec": p["cuota_dec"],
                    "prob": p["probabilidad"],
                }

                b_c1, b_c2 = st.columns([1, 1], gap="small")
                with b_c1:
                    render_boton_boleta(slip_item, key=f"btn_slip_{sport_key}_{idx}")
                with b_c2:
                    if st.button(f"Ver {p['deporte']} →", key=f"btn_top_pick_{sport_key}_{idx}", use_container_width=True):
                        st.switch_page(p["pagina"])

    # Mostrar Boleta en el cuerpo principal únicamente cuando tenga picks (evita ruido vacío)
    if obtener_boleta():
        render_widget_boleta()
