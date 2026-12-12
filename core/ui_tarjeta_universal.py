"""Componente universal de tarjetas de pronóstico — Obsidian Quant Terminal.

Homologa la experiencia visual en todos los deportes (NBA, NFL, Fútbol, MLB) y mercados
(Totales, Spread, Moneyline, Player Props) con jerarquía plana, tipografía tabular
y cero bordes doblemente anidados.
"""
from __future__ import annotations

from html import escape
import logging
import re
from typing import Any, Dict, Optional, Union
import streamlit as st

from core.ui_grafica_cobertura import render_grafica_cobertura


def _color_por_seleccion(sel_str: str) -> str:
    """Retorna color semántico Obsidian según dirección del pick."""
    s = str(sel_str).strip().upper()
    if "OVER" in s or "MÁS" in s or "MAS" in s:
        return "#10B981"  # Esmeralda
    if "UNDER" in s or "MENOS" in s:
        return "#3B82F6"  # Azul zafiro

    tokens = s.split()
    if s == "1" or "LOCAL" in tokens or "HOME" in tokens:
        return "#10B981"
    if s == "2" or "VISITA" in tokens or "AWAY" in tokens:
        return "#3B82F6"
    if s == "X" or "EMPATE" in tokens or "DRAW" in tokens:
        return "#8B5CF6"

    if "LOCAL" in s or "HOME" in s:
        return "#10B981"
    if "VISITA" in s or "AWAY" in s:
        return "#3B82F6"
    return "#10B981"


def _color_por_ev(ev_val: float) -> str:
    """Retorna color semántico del EV%."""
    if ev_val >= 5.0:
        return "#22C55E"
    if ev_val > 0.0:
        return "#F59E0B"
    return "#F43F5E"


def _formatear_momio_americano(am_odds: Any, dec_odds: float) -> str:
    """Asegura formato legible de momio americano."""
    if am_odds and str(am_odds).strip() not in ["", "None", "N/D"]:
        s = str(am_odds).strip().upper()
        if s.startswith("+") or s.startswith("-") or s == "EVEN":
            return s
        try:
            val = float(s)
            return f"+{int(val)}" if val > 0 else f"{int(val)}"
        except Exception:
            return s
    if dec_odds and dec_odds > 1.0:
        if dec_odds >= 2.0:
            return f"+{int(round((dec_odds - 1.0) * 100))}"
        return f"-{int(round(100.0 / (dec_odds - 1.0)))}"
    return "-110"


def render_tarjeta_universal(
    deporte: str,
    titulo: str,
    subtitulo: str,
    mercado: str,
    linea_casa: Union[str, float, None],
    proyeccion_modelo: Union[str, float, None],
    seleccion: str,
    momio_americano: Any = None,
    cuota_decimal: float = 1.909,
    ev_pct: float = 0.0,
    estrellas: str = "⭐",
    tendencia: str = "",
    alerta_contexto: Optional[str] = None,
    jugador: Optional[str] = None,
    equipo: Optional[str] = None,
    rival: Optional[str] = None,
    desplegar_grafica_directa: bool = False,
    key_suffix: str = "",
    etiqueta_linea: str = "Línea Casa",
    etiqueta_proyeccion: str = "Proyección IA",
    boton_boleta: Optional[Dict[str, Any]] = None,
    contenido_desglose: Optional[Any] = None,
    contenido_lesiones: Optional[Any] = None,
    mostrar_grafica: bool = True,
    probabilidad_modelo: Optional[float] = None,
    probabilidad_implicita: Optional[float] = None,
):
    """Renderiza una tarjeta de pronóstico homologada con estética Obsidian Quant."""
    color_pick = _color_por_seleccion(seleccion)
    color_ev = _color_por_ev(ev_pct)
    momio_am = _formatear_momio_americano(momio_americano, cuota_decimal)

    prob_imp_pct = None
    if probabilidad_implicita is not None and float(probabilidad_implicita) > 0:
        val_imp = float(probabilidad_implicita)
        prob_imp_pct = val_imp * 100.0 if val_imp <= 1.0 else val_imp
    elif cuota_decimal and float(cuota_decimal) > 0:
        prob_imp_pct = 100.0 / float(cuota_decimal)

    prob_mod_pct = None
    if probabilidad_modelo is not None and float(probabilidad_modelo) > 0:
        val_mod = float(probabilidad_modelo)
        prob_mod_pct = val_mod * 100.0 if val_mod <= 1.0 else val_mod
    elif ev_pct is not None and prob_imp_pct is not None:
        prob_mod_pct = prob_imp_pct * (1.0 + float(ev_pct) / 100.0)

    is_spread = "spread" in str(mercado).lower() or "hándicap" in str(mercado).lower()
    lin_str = f"{float(linea_casa):.1f}" if isinstance(linea_casa, (int, float)) else str(linea_casa or "N/D")
    if isinstance(linea_casa, (int, float)) and float(linea_casa) > 0 and is_spread:
        lin_str = f"+{float(linea_casa):.1f}"

    proy_str = f"{float(proyeccion_modelo):.1f}" if isinstance(proyeccion_modelo, (int, float)) else str(proyeccion_modelo or "N/D")
    if isinstance(proyeccion_modelo, (int, float)) and float(proyeccion_modelo) > 0 and is_spread:
        proy_str = f"+{float(proyeccion_modelo):.1f}"

    signo_ev = "+" if ev_pct > 0 else ""
    estrellas_str = str(estrellas or "").strip()
    if estrellas_str.startswith("🏆") or estrellas_str.startswith("🔒"):
        badge_html = f'<div class="oq-tier-badge">{escape(estrellas_str)}</div>'
    elif estrellas_str:
        badge_html = f'<div style="font-size:0.95rem; margin-bottom:0.15rem;">{escape(estrellas_str)}</div>'
    else:
        badge_html = ""

    html_prob_mod = (
        f'<div class="oq-prob-meta">Prob IA: <b style="color:#F3F5F9;">{prob_mod_pct:.1f}%</b></div>'
        if prob_mod_pct is not None
        else ""
    )
    html_prob_imp = (
        f'<div class="oq-sel-imp">Implícita: {prob_imp_pct:.1f}%</div>'
        if prob_imp_pct is not None
        else ""
    )
    sub_html = f'<div class="oq-pick-sub">{escape(str(subtitulo))}</div>' if subtitulo else ""

    with st.container(border=True):
        # 1 + 2. Encabezado + Grilla plana de 3 métricas ejecutivas (sin st.metric anidado)
        st.markdown(
            f"""<div class="oq-pick-head">
              <div>
                <div class="oq-pick-title">{escape(str(titulo))}<span class="oq-pick-market-tag">{escape(str(mercado))}</span></div>
                {sub_html}
              </div>
              <div class="oq-pick-badges">
                {badge_html}
                <div class="oq-ev-value" style="color:{color_ev};">{signo_ev}{ev_pct:.1f}% EV</div>
                {html_prob_mod}
              </div>
            </div>
            <div class="oq-pick-grid">
              <div class="oq-stat-tile">
                <span class="oq-stat-label">{escape(str(etiqueta_linea))}</span>
                <span class="oq-stat-val">{escape(lin_str)}</span>
              </div>
              <div class="oq-stat-tile">
                <span class="oq-stat-label">{escape(str(etiqueta_proyeccion))}</span>
                <span class="oq-stat-val">{escape(proy_str)}</span>
              </div>
              <div class="oq-sel-tile" style="background:{color_pick}1a; border:1px solid {color_pick}66;">
                <span class="oq-sel-main" style="color:{color_pick};">{escape(str(seleccion))}</span>
                <span class="oq-sel-odds">{escape(momio_am)} ({cuota_decimal:.2f})</span>
                {html_prob_imp}
              </div>
            </div>""",
            unsafe_allow_html=True,
        )

        # 3. Tendencia narrativa
        if tendencia:
            st.markdown(
                f'<div class="oq-trend-bar">📈 <b style="color:#CBD5E1;">Tendencia:</b> {escape(str(tendencia))}</div>',
                unsafe_allow_html=True,
            )

        # 4. Alerta contextual
        if alerta_contexto:
            st.markdown(
                f'<div class="oq-alert-bar">{escape(str(alerta_contexto))}</div>',
                unsafe_allow_html=True,
            )

        # 5. Analítica, Gráfica y Desglose Unificado
        lin_num = float(linea_casa) if isinstance(linea_casa, (int, float)) else None
        if lin_num is None:
            m_lin = re.search(r"(\d+(?:\.\d+)?)", str(seleccion))
            if m_lin:
                try:
                    lin_num = float(m_lin.group(1))
                except Exception as _exc:
                    logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

        key_graf = f"{deporte}_{abs(hash(str(titulo) + str(mercado) + str(seleccion) + str(key_suffix))) % 10000000}"

        if desplegar_grafica_directa:
            if mostrar_grafica:
                render_grafica_cobertura(
                    deporte=deporte,
                    mercado=mercado,
                    seleccion=seleccion,
                    linea=lin_num,
                    equipo=equipo,
                    rival=rival,
                    jugador=jugador,
                    key_suffix=key_graf,
                    modo_compacto=True,
                )
            if callable(contenido_desglose):
                contenido_desglose()
            if callable(contenido_lesiones):
                contenido_lesiones()
        else:
            tabs_config = []
            if mostrar_grafica:
                tabs_config.append(("📊 Gráfica L5", "grafica"))
            if callable(contenido_desglose):
                tabs_config.append(("⚖️ Desglose de Mercados", "desglose"))
            if callable(contenido_lesiones):
                tabs_config.append(("🏥 Reporte de Lesiones", "lesiones"))

            if len(tabs_config) > 1:
                tiene_graf = any(t[1] == "grafica" for t in tabs_config)
                sub_txt = "Gráfica, Mercados y Bajas" if tiene_graf else "Mercados y Bajas"
                with st.expander(f"🔍 Analítica Completa ({sub_txt})", expanded=False):
                    creadas = st.tabs([t[0] for t in tabs_config])
                    for tab_ui, (_, tipo) in zip(creadas, tabs_config):
                        with tab_ui:
                            if tipo == "grafica":
                                render_grafica_cobertura(
                                    deporte=deporte,
                                    mercado=mercado,
                                    seleccion=seleccion,
                                    linea=lin_num,
                                    equipo=equipo,
                                    rival=rival,
                                    jugador=jugador,
                                    key_suffix=key_graf,
                                    modo_compacto=True,
                                )
                            elif tipo == "desglose":
                                contenido_desglose()
                            elif tipo == "lesiones":
                                contenido_lesiones()
            elif len(tabs_config) == 1:
                with st.expander(
                    f"{tabs_config[0][0]} vs línea" if tabs_config[0][1] == "grafica" else tabs_config[0][0],
                    expanded=False,
                ):
                    if tabs_config[0][1] == "grafica":
                        render_grafica_cobertura(
                            deporte=deporte,
                            mercado=mercado,
                            seleccion=seleccion,
                            linea=lin_num,
                            equipo=equipo,
                            rival=rival,
                            jugador=jugador,
                            key_suffix=key_graf,
                            modo_compacto=True,
                        )
                    elif tabs_config[0][1] == "desglose":
                        contenido_desglose()
                    elif tabs_config[0][1] == "lesiones":
                        contenido_lesiones()

        # 6. Botón opcional de agregar a la boleta
        if boton_boleta:
            try:
                from core.ui_boleta import render_boton_boleta
                render_boton_boleta(boton_boleta, key=f"btn_slip_{key_graf}")
            except Exception as _exc:
                logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)
