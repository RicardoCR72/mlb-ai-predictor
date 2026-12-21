"""Ingeniería de features xG proxy, tiros a puerta, forma y reversión a la media (cero fuga temporal).

Calcula para cada partido del histórico:
- xG proxy calibrado a partir de tiros a puerta (HST/AST), tiros fuera (HS-HST) y córners (HC/AC)
- Medias móviles exponenciales (EWM 5 y 12 partidos) por equipo con `.shift(1)` estricto
- Reversión a la media de goles vs xG (`luck_for`, `luck_ag`)
- Días de descanso entre partidos (`rest_days`) para capturar fatiga/rotación
- Snapshot compacto por equipo (`extraer_snapshot_equipos_xg`) para inferencia en vivo (<1 ms)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Pesos calibrados estándar de fútbol para estimar xG a partir de box-score de tiros
# E[xg_proxy] ≈ 0.275 * SOT + 0.045 * (Shots - SOT) + 0.025 * Corners + 0.05
PESO_SOT = 0.275
PESO_OFF_TARGET = 0.045
PESO_CORNER = 0.025
BASE_XG = 0.05


def calcular_xg_proxy_series(
    tiros: pd.Series,
    tiros_puerta: pd.Series,
    corners: pd.Series,
    goles_fallback: pd.Series,
) -> pd.Series:
    """Calcula xG proxy por equipo en cada partido; cae a goles reales si la liga no reporta tiros."""
    s = pd.to_numeric(tiros, errors="coerce")
    sot = pd.to_numeric(tiros_puerta, errors="coerce")
    cor = pd.to_numeric(corners, errors="coerce").fillna(0.0)
    off = (s - sot).clip(lower=0.0)
    xg = BASE_XG + PESO_SOT * sot + PESO_OFF_TARGET * off + PESO_CORNER * cor
    # Donde falten tiros (ej. Liga MX / MLS), usar goles reales suavizados
    return xg.where(sot.notna() & s.notna(), pd.to_numeric(goles_fallback, errors="coerce"))


def construir_features_partidos_xg(df_hist: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Dict[str, float]]]]:
    """Genera features prepartido sin fuga temporal y snapshot final de cada equipo por liga."""
    df = df_hist.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values(["liga_codigo", "fecha", "local_norm", "visita_norm"]).reset_index(drop=True)
    df["match_idx"] = np.arange(len(df))

    df["xg_local_obs"] = calcular_xg_proxy_series(
        df.get("tiros_local", pd.Series(np.nan, index=df.index)),
        df.get("tiros_puerta_local", pd.Series(np.nan, index=df.index)),
        df.get("corners_local", pd.Series(np.nan, index=df.index)),
        df["goles_local"],
    )
    df["xg_visita_obs"] = calcular_xg_proxy_series(
        df.get("tiros_visita", pd.Series(np.nan, index=df.index)),
        df.get("tiros_puerta_visita", pd.Series(np.nan, index=df.index)),
        df.get("corners_visita", pd.Series(np.nan, index=df.index)),
        df["goles_visita"],
    )

    # Pasar a formato largo (2 filas por partido: equipo local y visitante) para calcular EWM por equipo
    pts_h = np.where(df["goles_local"] > df["goles_visita"], 3.0, np.where(df["goles_local"] == df["goles_visita"], 1.0, 0.0))
    pts_a = np.where(df["goles_visita"] > df["goles_local"], 3.0, np.where(df["goles_local"] == df["goles_visita"], 1.0, 0.0))

    h_rows = pd.DataFrame({
        "match_idx": df["match_idx"],
        "liga_codigo": df["liga_codigo"],
        "fecha": df["fecha"],
        "equipo": df["local_norm"],
        "es_local": 1,
        "gf": df["goles_local"].astype(float),
        "ga": df["goles_visita"].astype(float),
        "xgf": df["xg_local_obs"].astype(float),
        "xga": df["xg_visita_obs"].astype(float),
        "sot_f": pd.to_numeric(df.get("tiros_puerta_local", np.nan), errors="coerce"),
        "sot_a": pd.to_numeric(df.get("tiros_puerta_visita", np.nan), errors="coerce"),
        "pts": pts_h,
    })
    a_rows = pd.DataFrame({
        "match_idx": df["match_idx"],
        "liga_codigo": df["liga_codigo"],
        "fecha": df["fecha"],
        "equipo": df["visita_norm"],
        "es_local": 0,
        "gf": df["goles_visita"].astype(float),
        "ga": df["goles_local"].astype(float),
        "xgf": df["xg_visita_obs"].astype(float),
        "xga": df["xg_local_obs"].astype(float),
        "sot_f": pd.to_numeric(df.get("tiros_puerta_visita", np.nan), errors="coerce"),
        "sot_a": pd.to_numeric(df.get("tiros_puerta_local", np.nan), errors="coerce"),
        "pts": pts_a,
    })

    largo = pd.concat([h_rows, a_rows], ignore_index=True)
    largo = largo.sort_values(["liga_codigo", "equipo", "fecha", "match_idx"]).reset_index(drop=True)

    grp = largo.groupby(["liga_codigo", "equipo"], sort=False)

    # Partidos previos jugados y días de descanso (estrictamente pre-partido)
    largo["n_prev"] = grp.cumcount()
    largo["rest_days"] = grp["fecha"].diff().dt.days.clip(lower=2, upper=21).fillna(7.0)

    # EWM pre-partido (shift(1) obligatorio para cero fuga)
    for col, pref in [("xgf", "xgf"), ("xga", "xga"), ("gf", "gf"), ("ga", "ga"), ("sot_f", "sotf"), ("sot_a", "sota"), ("pts", "ppg")]:
        shifted = grp[col].shift(1)
        largo[f"{pref}_ewm5"] = shifted.groupby([largo["liga_codigo"], largo["equipo"]]).transform(
            lambda s: s.ewm(span=5, min_periods=2).mean()
        )
        largo[f"{pref}_ewm12"] = shifted.groupby([largo["liga_codigo"], largo["equipo"]]).transform(
            lambda s: s.ewm(span=12, min_periods=3).mean()
        )

    # Reversión a la media (suerte reciente = goles reales - xG esperado)
    largo["luck_f_ewm5"] = largo["gf_ewm5"] - largo["xgf_ewm5"]
    largo["luck_a_ewm5"] = largo["ga_ewm5"] - largo["xga_ewm5"]

    feat_cols = [
        "n_prev", "rest_days",
        "xgf_ewm5", "xga_ewm5", "xgf_ewm12", "xga_ewm12",
        "gf_ewm5", "ga_ewm5", "sotf_ewm5", "sota_ewm5",
        "ppg_ewm5", "ppg_ewm12", "luck_f_ewm5", "luck_a_ewm5",
    ]

    h_feat = largo[largo["es_local"] == 1][["match_idx"] + feat_cols].rename(
        columns={c: f"h_{c}" for c in feat_cols}
    )
    a_feat = largo[largo["es_local"] == 0][["match_idx"] + feat_cols].rename(
        columns={c: f"a_{c}" for c in feat_cols}
    )

    out = df.merge(h_feat, on="match_idx", how="left").merge(a_feat, on="match_idx", how="left")

    # Features diferenciales y totales combinados
    out["diff_xg_net_5"] = (out["h_xgf_ewm5"] - out["h_xga_ewm5"]) - (out["a_xgf_ewm5"] - out["a_xga_ewm5"])
    out["diff_xg_net_12"] = (out["h_xgf_ewm12"] - out["h_xga_ewm12"]) - (out["a_xgf_ewm12"] - out["a_xga_ewm12"])
    out["diff_sot_net_5"] = (out["h_sotf_ewm5"] - out["h_sota_ewm5"]) - (out["a_sotf_ewm5"] - out["a_sota_ewm5"])
    out["diff_ppg_12"] = out["h_ppg_ewm12"] - out["a_ppg_ewm12"]
    out["diff_luck_5"] = (out["h_luck_f_ewm5"] - out["h_luck_a_ewm5"]) - (out["a_luck_f_ewm5"] - out["a_luck_a_ewm5"])
    out["diff_rest"] = out["h_rest_days"] - out["a_rest_days"]

    # Esperado combinado de goles para O/U 2.5
    out["sum_xg_5"] = 0.5 * (out["h_xgf_ewm5"] + out["a_xga_ewm5"]) + 0.5 * (out["a_xgf_ewm5"] + out["h_xga_ewm5"])
    out["sum_xg_12"] = 0.5 * (out["h_xgf_ewm12"] + out["a_xga_ewm12"]) + 0.5 * (out["a_xgf_ewm12"] + out["h_xga_ewm12"])
    out["sum_sot_5"] = 0.5 * (out["h_sotf_ewm5"] + out["a_sota_ewm5"]) + 0.5 * (out["a_sotf_ewm5"] + out["h_sota_ewm5"])
    out["sum_luck_5"] = (out["h_luck_f_ewm5"] + out["a_luck_f_ewm5"])

    # Snapshot actualizado por equipo (incluyendo el último partido jugado) para inferencia en vivo
    snapshot: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (liga_cod, eq), sub in largo.groupby(["liga_codigo", "equipo"], sort=False):
        s_xgf5 = float(sub["xgf"].ewm(span=5, min_periods=1).mean().iloc[-1])
        s_xga5 = float(sub["xga"].ewm(span=5, min_periods=1).mean().iloc[-1])
        s_xgf12 = float(sub["xgf"].ewm(span=12, min_periods=1).mean().iloc[-1])
        s_xga12 = float(sub["xga"].ewm(span=12, min_periods=1).mean().iloc[-1])
        s_gf5 = float(sub["gf"].ewm(span=5, min_periods=1).mean().iloc[-1])
        s_ga5 = float(sub["ga"].ewm(span=5, min_periods=1).mean().iloc[-1])
        s_ppg12 = float(sub["pts"].ewm(span=12, min_periods=1).mean().iloc[-1])
        s_sotf5 = float(sub["sot_f"].ewm(span=5, min_periods=1).mean().iloc[-1]) if sub["sot_f"].notna().any() else float(s_xgf5 / 0.30)
        s_sota5 = float(sub["sot_a"].ewm(span=5, min_periods=1).mean().iloc[-1]) if sub["sot_a"].notna().any() else float(s_xga5 / 0.30)
        snapshot.setdefault(str(liga_cod), {})[str(eq)] = {
            "xgf_ewm5": round(s_xgf5, 4),
            "xga_ewm5": round(s_xga5, 4),
            "xgf_ewm12": round(s_xgf12, 4),
            "xga_ewm12": round(s_xga12, 4),
            "gf_ewm5": round(s_gf5, 4),
            "ga_ewm5": round(s_ga5, 4),
            "sotf_ewm5": round(s_sotf5, 4),
            "sota_ewm5": round(s_sota5, 4),
            "ppg_ewm12": round(s_ppg12, 4),
            "luck_f_ewm5": round(s_gf5 - s_xgf5, 4),
            "luck_a_ewm5": round(s_ga5 - s_xga5, 4),
            "last_date": str(sub["fecha"].iloc[-1].date()),
            "n_juegos": int(len(sub)),
        }

    return out, snapshot
