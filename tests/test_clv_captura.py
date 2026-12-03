"""Pruebas unitarias para captura y sincronización de CLV (Closing Line Value) NBA."""
from __future__ import annotations

import json
import pandas as pd
import pytest

from nba import auditoria_publica as ap
from nba.cierres_programados import (
    capturar_cierres_partidos_nba,
    sincronizar_cierres_a_historial_props,
)


def test_capturar_cierres_partidos_nba_ml_totales_spread(tmp_path):
    """Debe calcular CLV de cuota y línea para Moneyline, Totales (OVER/UNDER) y Spread."""
    p_parq = tmp_path / "historial_picks_nba.parquet"
    p_csv = tmp_path / "historial_picks_nba.csv"

    df_hist = pd.DataFrame([
        {
            "id_juego": "401800001_ml",
            "fecha": "2026-11-28",
            "hora_cdmx": "18:00",
            "equipo_local": "Charlotte Hornets",
            "equipo_visitante": "Brooklyn Nets",
            "mercado": "Moneyline",
            "seleccion": "Brooklyn Nets ML",
            "linea": 0.0,
            "cuota": 2.97,
            "probabilidad": 0.42,
            "edge": 0.08,
            "confianza": "ALTA",
            "resultado": "GANADA",
            "unidades_ganadas": 1.97,
        },
        {
            "id_juego": "401800001_tot",
            "fecha": "2026-11-28",
            "hora_cdmx": "18:00",
            "equipo_local": "Charlotte Hornets",
            "equipo_visitante": "Brooklyn Nets",
            "mercado": "Totales (OVER)",
            "seleccion": "OVER 212.5",
            "linea": 212.5,
            "cuota": 1.93,
            "probabilidad": 0.59,
            "edge": 0.07,
            "confianza": "ALTA",
            "resultado": "GANADA",
            "unidades_ganadas": 0.93,
        },
        {
            "id_juego": "401800001_spread",
            "fecha": "2026-11-28",
            "hora_cdmx": "18:00",
            "equipo_local": "Charlotte Hornets",
            "equipo_visitante": "Brooklyn Nets",
            "mercado": "Spread",
            "seleccion": "Brooklyn Nets +5.5",
            "linea": 5.5,
            "cuota": 1.95,
            "probabilidad": 0.58,
            "edge": 0.06,
            "confianza": "ALTA",
            "resultado": "GANADA",
            "unidades_ganadas": 0.95,
        },
    ])
    df_hist.to_parquet(p_parq, index=False)

    mock_espn = [
        {
            "id_evento": "401800001",
            "equipo_local": "Charlotte Hornets",
            "equipo_visita": "Brooklyn Nets",
            "estado": "STATUS_FINAL",
            "moneyline_local_dec": 1.50,
            "moneyline_visita_dec": 2.65,   # bajó de 2.97 -> 2.65 (+12.08% CLV)
            "total_linea": 215.5,           # subió de 212.5 -> 215.5 (+3.0 pts CLV para OVER)
            "over_momio": "-110",           # 1.909
            "under_momio": "-110",
            "spread_local_linea": "-4.5",
            "spread_local_momio": "-110",
            "spread_visita_linea": "+4.5",  # bajó de +5.5 -> +4.5 (+1.0 pt CLV)
            "spread_visita_momio": "-110",
        }
    ]

    res = capturar_cierres_partidos_nba(
        fechas=["2026-11-28"],
        ruta_parquet=p_parq,
        ruta_csv=p_csv,
        proveedor_fn=lambda f: mock_espn,
    )
    assert res["actualizados"] == 3
    df_out = pd.read_parquet(p_parq)

    ml_row = df_out[df_out["mercado"] == "Moneyline"].iloc[0]
    assert ml_row["cuota_cierre"] == pytest.approx(2.65, rel=1e-3)
    assert ml_row["clv_pct"] == pytest.approx(12.08, abs=0.1)

    tot_row = df_out[df_out["mercado"] == "Totales (OVER)"].iloc[0]
    assert tot_row["linea_cierre"] == 215.5
    assert tot_row["clv_linea"] == 3.0
    assert pd.isna(tot_row["clv_pct"])  # línea se movió: no mezclar cuotas de líneas distintas

    sp_row = df_out[df_out["mercado"] == "Spread"].iloc[0]
    assert sp_row["linea_cierre"] == 4.5
    assert sp_row["clv_linea"] == 1.0
    assert pd.isna(sp_row["clv_pct"])  # línea se movió: no mezclar cuotas de líneas distintas


def test_registrar_cierres_props_con_sufijo_y_movimiento_linea(tmp_path, monkeypatch):
    """registrar_cierres debe emparejar nombres con sufijos y líneas movidas, y sincronizar al parquet."""
    p_led = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(ap, "LEDGER", p_led)
    monkeypatch.setattr(ap, "LOCK", tmp_path / ".ledger.lock")
    monkeypatch.setattr(ap, "DIR_AUDIT", tmp_path)

    df_picks = pd.DataFrame([
        {
            "fecha": "2026-11-29",
            "player_name": "Kelly Oubre Jr.",
            "team": "PHI",
            "game": "PHI @ MIA",
            "market": "Total Points",
            "line": 14.5,
            "pick_type": "OVER",
            "pick_odds_decimal": 1.95,
            "model_prob": 0.56,
            "ev_pct": 5.5,
            "stars": "⭐⭐⭐",
            "es_top20_oficial": True,
        }
    ])
    res_reg = ap.registrar_picks(df_picks)
    assert res_reg["nuevos"] == 1

    # Bovada cierra con player_clean sin "Jr." y la línea subió de 14.5 -> 15.5
    df_bovada_cierre = pd.DataFrame([
        {
            "player_clean": "Kelly Oubre",
            "market": "Total Points",
            "line": 15.5,
            "over_decimal": 1.87,
            "under_decimal": 1.95,
            "is_milestone": 0,
        }
    ])
    n_cierres = ap.registrar_cierres(df_bovada_cierre)
    assert n_cierres == 1

    # Verificar que sincronizar_cierres_a_historial_props propaga al parquet
    p_props_parq = tmp_path / "historial_props_nba.parquet"
    p_props_csv = tmp_path / "historial_props_nba.csv"
    pd.DataFrame([
        {
            "fecha": "2026-11-29",
            "jugador": "Kelly Oubre Jr.",
            "mercado": "Total Points",
            "seleccion": "Kelly Oubre Jr. · OVER 14.5",
            "linea": 14.5,
            "cuota": 1.95,
            "linea_apertura": 14.5,
            "cuota_apertura": 1.95,
            "linea_cierre": None,
            "cuota_cierre": None,
            "clv_pct": None,
        }
    ]).to_parquet(p_props_parq, index=False)

    n_sync = sincronizar_cierres_a_historial_props(
        ruta_ledger=p_led,
        ruta_parquet=p_props_parq,
        ruta_csv=p_props_csv,
    )
    assert n_sync == 1
    df_sync = pd.read_parquet(p_props_parq)
    assert df_sync.iloc[0]["linea_cierre"] == 15.5
    assert df_sync.iloc[0]["cuota_cierre"] == pytest.approx(1.87, rel=1e-3)
    assert df_sync.iloc[0]["clv_linea"] == 1.0
    assert pd.isna(df_sync.iloc[0]["clv_pct"])  # línea movida: CLV se mide en clv_linea (+1.0 pt)


def test_preservar_columnas_clv_frente_a_mysql():
    """Al recargar desde MySQL (sin columnas CLV), no deben borrarse los cierres guardados en Parquet."""
    from nba.registro import _preservar_columnas_clv

    df_local = pd.DataFrame([
        {
            "id_juego": "401910082_tot",
            "fecha": "2026-12-02",
            "equipo_visitante": "Brooklyn Nets",
            "equipo_local": "Oklahoma City Thunder",
            "mercado": "Totales (OVER)",
            "linea_cierre": 223.5,
            "cuota_cierre": 1.9091,
            "clv_pct": float("nan"),
            "clv_linea": 2.0,
        },
        {
            "id_juego": "401910079_ml",
            "fecha": "2026-12-02",
            "equipo_visitante": "Orlando Magic",
            "equipo_local": "Dallas Mavericks",
            "mercado": "Moneyline",
            "linea_cierre": 0.0,
            "cuota_cierre": 1.885,
            "clv_pct": -1.59,
            "clv_linea": float("nan"),
        },
    ])
    df_mysql = pd.DataFrame([
        {
            "id_juego": "401910082_tot",
            "fecha": "2026-12-02",
            "equipo_visitante": "Brooklyn Nets",
            "equipo_local": "Oklahoma City Thunder",
            "mercado": "Totales (OVER)",
            "resultado": "GANADA",
        },
        {
            "id_juego": "401910079_ml",
            "fecha": "2026-12-02",
            "equipo_visitante": "Orlando Magic",
            "equipo_local": "Dallas Mavericks",
            "mercado": "Moneyline",
            "resultado": "PERDIDA",
        },
    ])

    res = _preservar_columnas_clv(df_mysql, df_local)
    tot = res[res["id_juego"] == "401910082_tot"].iloc[0]
    ml = res[res["id_juego"] == "401910079_ml"].iloc[0]
    assert tot["linea_cierre"] == 223.5
    assert tot["clv_linea"] == 2.0
    assert ml["cuota_cierre"] == pytest.approx(1.885, rel=1e-3)
    assert ml["clv_pct"] == pytest.approx(-1.59, abs=0.01)


def test_capturar_cierres_ignora_fallback_sin_linea_real(tmp_path):
    """Si ESPN ya removió odds tras finalizar (total_linea=None, spread_linea=None), no debe registrar -110 falso."""
    p_parq = tmp_path / "historial_picks_nba.parquet"
    pd.DataFrame([
        {
            "id_juego": "401800099_tot",
            "fecha": "2026-11-28",
            "hora_cdmx": "18:00",
            "equipo_local": "Home",
            "equipo_visitante": "Away",
            "mercado": "Totales (OVER)",
            "seleccion": "OVER 220.5",
            "linea": 220.5,
            "cuota": 1.91,
            "probabilidad": 0.57,
            "edge": 0.05,
            "confianza": "ALTA",
            "resultado": "GANADA",
            "unidades_ganadas": 0.91,
        }
    ]).to_parquet(p_parq, index=False)

    mock_sin_odds = [
        {
            "id_evento": "401800099",
            "equipo_local": "Home",
            "equipo_visita": "Away",
            "estado": "STATUS_FINAL",
            "total_linea": None,
            "over_momio": "-110",
            "under_momio": "-110",
            "spread_local_linea": None,
            "spread_visita_linea": None,
        }
    ]
    res = capturar_cierres_partidos_nba(
        fechas=["2026-11-28"],
        ruta_parquet=p_parq,
        ruta_csv=None,
        proveedor_fn=lambda f: mock_sin_odds,
    )
    assert res["actualizados"] == 0
