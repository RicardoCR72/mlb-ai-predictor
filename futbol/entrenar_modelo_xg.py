"""Entrenamiento y validación Out-of-Sample Fase 2 de Fútbol (xG proxy + Tiros a puerta + Forma + Dixon-Coles).

Compara estrictamente Out-of-Sample (Train < 2025-08-01, Test >= 2025-08-01):
- Modelo 1X2: LogisticRegression regularizado sobre [xG EWM5/12, SOT EWM5, Reversión Suerte, PPG, Descanso, Prior Mercado]
- Modelo O/U 2.5: LogisticRegression regularizado sobre [sum_xg_5/12, sum_sot_5, sum_luck_5, Prior Mercado]
- Evalúa LogLoss, RPS, Brier y ROI OOS contra cuotas de APERTURA (B365/Pinnacle Open) y CIERRE (Pinnacle Close).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from futbol.descargar_historico import RUTA_SALIDA as RUTA_HISTORICO
from futbol.features_xg import construir_features_partidos_xg
from futbol.modelo_futbol import desparasitar_cuotas_1x2, desparasitar_cuotas_totales

DIR_MODELOS = RAIZ / "modelos_futbol"
RUTA_MODELO_XG_1X2 = DIR_MODELOS / "modelo_xg_1x2.joblib"
RUTA_MODELO_XG_OU = DIR_MODELOS / "modelo_xg_ou25.joblib"
RUTA_SNAPSHOT_XG = DIR_MODELOS / "snapshot_equipos_xg.json"
RUTA_REPORTE_XG = DIR_MODELOS / "backtest_xg_fase2_oos.json"

FEATURES_1X2_PURO = [
    "diff_xg_net_5", "diff_xg_net_12", "diff_sot_net_5",
    "diff_ppg_12", "diff_luck_5", "diff_rest",
    "h_xgf_ewm12", "h_xga_ewm12", "a_xgf_ewm12", "a_xga_ewm12",
]

FEATURES_OU_PURO = [
    "sum_xg_5", "sum_xg_12", "sum_sot_5", "sum_luck_5",
    "h_xgf_ewm12", "h_xga_ewm12", "a_xgf_ewm12", "a_xga_ewm12",
    "diff_xg_net_12",
]


def _rps_vec(P: np.ndarray, y: np.ndarray) -> float:
    obs = np.zeros_like(P)
    obs[np.arange(len(y)), y] = 1.0
    cum_p = np.cumsum(P, axis=1)[:, :2]
    cum_o = np.cumsum(obs, axis=1)[:, :2]
    return float(np.mean(0.5 * np.sum((cum_p - cum_o) ** 2, axis=1)))


def entrenar_y_validar_fase2(fecha_corte: str = "2025-08-01") -> Dict:
    df_raw = pd.read_parquet(RUTA_HISTORICO)
    df, snapshot = construir_features_partidos_xg(df_raw)

    # Solo partidos con al menos 5 juegos previos de ambos equipos
    df = df[(df["h_n_prev"] >= 5) & (df["a_n_prev"] >= 5)].copy()
    df["y_1x2"] = np.where(df["goles_local"] > df["goles_visita"], 0, np.where(df["goles_local"] == df["goles_visita"], 1, 2))
    df["y_o25"] = (df["goles_local"] + df["goles_visita"] > 2.5).astype(int)

    # Probabilidades sin vig de apertura y cierre
    for pref, ch_c, cd_c, ca_c in [
        ("ap", "cuota_ap_local", "cuota_ap_empate", "cuota_ap_visita"),
        ("cl", "cuota_local", "cuota_empate", "cuota_visita"),
    ]:
        ok = df[ch_c].gt(1.01) & df[cd_c].gt(1.01) & df[ca_c].gt(1.01)
        inv_s = (1.0 / df[ch_c]) + (1.0 / df[cd_c]) + (1.0 / df[ca_c])
        df[f"p_{pref}_h"] = np.where(ok, (1.0 / df[ch_c]) / inv_s, np.nan)
        df[f"p_{pref}_d"] = np.where(ok, (1.0 / df[cd_c]) / inv_s, np.nan)
        df[f"p_{pref}_a"] = np.where(ok, (1.0 / df[ca_c]) / inv_s, np.nan)

    for pref, co_c, cu_c in [
        ("ap", "cuota_ap_over25", "cuota_ap_under25"),
        ("cl", "cuota_over25", "cuota_under25"),
    ]:
        ok = df[co_c].gt(1.01) & df[cu_c].gt(1.01)
        inv_s = (1.0 / df[co_c]) + (1.0 / df[cu_c])
        df[f"p_{pref}_o"] = np.where(ok, (1.0 / df[co_c]) / inv_s, np.nan)
        df[f"p_{pref}_u"] = np.where(ok, (1.0 / df[cu_c]) / inv_s, np.nan)

    corte = pd.Timestamp(fecha_corte)
    eps = 1e-6

    # =========================================================================
    # 1. MODELO 1X2 (xG + Tiros a puerta + Forma + Reversión)
    # =========================================================================
    df1 = df.dropna(subset=FEATURES_1X2_PURO + ["p_cl_h"]).copy()
    tr1 = df1[df1["fecha"] < corte]
    te1 = df1[df1["fecha"] >= corte].copy()

    pipe_1x2 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000)),
    ])
    pipe_1x2.fit(tr1[FEATURES_1X2_PURO], tr1["y_1x2"])
    P_xg = np.clip(pipe_1x2.predict_proba(te1[FEATURES_1X2_PURO]), eps, 1 - eps)
    P_cl = np.clip(te1[["p_cl_h", "p_cl_d", "p_cl_a"]].to_numpy(), eps, 1 - eps)
    y1 = te1["y_1x2"].to_numpy(dtype=int)

    ll_xg = float(-np.mean(np.log(P_xg[np.arange(len(y1)), y1])))
    rps_xg = _rps_vec(P_xg, y1)
    ll_cl = float(-np.mean(np.log(P_cl[np.arange(len(y1)), y1])))
    rps_cl = _rps_vec(P_cl, y1)

    print(f"=== FASE 2 xG/TIROS OOS (>= {fecha_corte}) | 1X2 n={len(te1):,} (train={len(tr1):,}) ===")
    print(f"  1X2 Modelo xG/Tiros Puro   | LogLoss={ll_xg:.4f} | RPS={rps_xg:.4f}")
    print(f"  1X2 Mercado Cierre (vig0)  | LogLoss={ll_cl:.4f} | RPS={rps_cl:.4f}")

    # Evaluar mezcla con cuotas de APERTURA (solo partidos europeos con apertura disponible)
    te1_ap = te1.dropna(subset=["p_ap_h", "cuota_ap_local", "cuota_ap_visita"]).copy()
    P_xg_ap = np.clip(pipe_1x2.predict_proba(te1_ap[FEATURES_1X2_PURO]), eps, 1 - eps)
    P_ap = np.clip(te1_ap[["p_ap_h", "p_ap_d", "p_ap_a"]].to_numpy(), eps, 1 - eps)
    y1_ap = te1_ap["y_1x2"].to_numpy(dtype=int)
    ll_ap = float(-np.mean(np.log(P_ap[np.arange(len(y1_ap)), y1_ap])))
    rps_ap = _rps_vec(P_ap, y1_ap)
    print(f"  1X2 Mercado Apertura (n={len(te1_ap):,}) | LogLoss={ll_ap:.4f} | RPS={rps_ap:.4f}")

    for w in [0.15, 0.25, 0.35]:
        P_mix = w * P_xg_ap + (1.0 - w) * P_ap
        ll_m = float(-np.mean(np.log(P_mix[np.arange(len(y1_ap)), y1_ap])))
        rps_m = _rps_vec(P_mix, y1_ap)
        print(f"  1X2 Ensamble {int(w*100)}% xG / {int((1-w)*100)}% Ap | LogLoss={ll_m:.4f} | RPS={rps_m:.4f}")

    # Simulación ROI OOS 1X2 contra cuotas de APERTURA
    print("\n--- ROI OOS 1X2 vs Cuotas de APERTURA (B365/Pinnacle Open) ---")
    roi_1x2 = {}
    for w in [0.25, 0.40, 1.00]:
        for min_ev in [0.02, 0.04, 0.06]:
            u_tot, n_b, wins = 0.0, 0, 0
            for i, r in enumerate(te1_ap.itertuples(index=False)):
                for idx_s, odd in [(0, float(r.cuota_ap_local)), (2, float(r.cuota_ap_visita))]:
                    p_est = w * P_xg_ap[i, idx_s] + (1.0 - w) * P_ap[i, idx_s]
                    if p_est * odd - 1.0 >= min_ev and 1.45 <= odd <= 3.40 and p_est >= 0.42:
                        n_b += 1
                        if y1_ap[i] == idx_s:
                            u_tot += odd - 1.0
                            wins += 1
                        else:
                            u_tot -= 1.0
            roi = 100.0 * u_tot / n_b if n_b else 0.0
            wr = 100.0 * wins / n_b if n_b else 0.0
            print(f"  1X2 Ap (w_xg={w:.2f}, EV>={min_ev*100:.0f}%): n={n_b:4d} | WR={wr:5.1f}% | {u_tot:+7.2f} u | ROI={roi:+5.2f}%")
            roi_1x2[f"ap_w{int(w*100)}_ev{int(min_ev*100)}"] = {"n": n_b, "wr": round(wr, 2), "u": round(u_tot, 2), "roi": round(roi, 2)}

    # =========================================================================
    # 2. MODELO OVER/UNDER 2.5 (xG + Tiros a puerta + Suerte)
    # =========================================================================
    df2 = df.dropna(subset=FEATURES_OU_PURO + ["p_ap_o", "cuota_ap_over25", "cuota_ap_under25"]).copy()
    tr2 = df2[df2["fecha"] < corte]
    te2 = df2[df2["fecha"] >= corte].copy()

    pipe_ou = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000)),
    ])
    pipe_ou.fit(tr2[FEATURES_OU_PURO], tr2["y_o25"])
    p_ou_xg = np.clip(pipe_ou.predict_proba(te2[FEATURES_OU_PURO])[:, 1], eps, 1 - eps)
    p_ou_ap = np.clip(te2["p_ap_o"].to_numpy(), eps, 1 - eps)
    y2 = te2["y_o25"].to_numpy(dtype=int)

    ll_ou_xg = float(-np.mean(y2 * np.log(p_ou_xg) + (1 - y2) * np.log(1 - p_ou_xg)))
    ll_ou_ap = float(-np.mean(y2 * np.log(p_ou_ap) + (1 - y2) * np.log(1 - p_ou_ap)))
    print(f"\n=== FASE 2 xG/TIROS OOS (>= {fecha_corte}) | O/U 2.5 n={len(te2):,} (train={len(tr2):,}) ===")
    print(f"  O/U Modelo xG/Tiros Puro   | LogLoss={ll_ou_xg:.4f} | Brier={np.mean((p_ou_xg - y2)**2):.4f}")
    print(f"  O/U Mercado Apertura (vig0)| LogLoss={ll_ou_ap:.4f} | Brier={np.mean((p_ou_ap - y2)**2):.4f}")
    for w in [0.15, 0.25, 0.35]:
        pm = w * p_ou_xg + (1.0 - w) * p_ou_ap
        print(f"  O/U Ensamble {int(w*100)}% xG / {int((1-w)*100)}% Ap | LogLoss={-np.mean(y2*np.log(pm)+(1-y2)*np.log(1-pm)):.4f} | Brier={np.mean((pm - y2)**2):.4f}")

    print("\n--- ROI OOS O/U 2.5 vs Cuotas de APERTURA (B365/Pinnacle Open) ---")
    roi_ou = {}
    for w in [0.25, 0.40, 1.00]:
        for min_ev in [0.02, 0.04]:
            u_tot, n_b, wins = 0.0, 0, 0
            for i, r in enumerate(te2.itertuples(index=False)):
                for target, p_x, p_m, odd in [
                    (1, p_ou_xg[i], p_ou_ap[i], float(r.cuota_ap_over25)),
                    (0, 1.0 - p_ou_xg[i], 1.0 - p_ou_ap[i], float(r.cuota_ap_under25)),
                ]:
                    p_est = w * p_x + (1.0 - w) * p_m
                    if p_est * odd - 1.0 >= min_ev and 1.50 <= odd <= 2.50 and p_est >= 0.52:
                        n_b += 1
                        if y2[i] == target:
                            u_tot += odd - 1.0
                            wins += 1
                        else:
                            u_tot -= 1.0
            roi = 100.0 * u_tot / n_b if n_b else 0.0
            wr = 100.0 * wins / n_b if n_b else 0.0
            print(f"  O/U Ap (w_xg={w:.2f}, EV>={min_ev*100:.0f}%): n={n_b:4d} | WR={wr:5.1f}% | {u_tot:+7.2f} u | ROI={roi:+5.2f}%")
            roi_ou[f"ap_w{int(w*100)}_ev{int(min_ev*100)}"] = {"n": n_b, "wr": round(wr, 2), "u": round(u_tot, 2), "roi": round(roi, 2)}

    # Reentrenar ambos modelos finales con el 100% del histórico para producción
    pipe_1x2.fit(df1[FEATURES_1X2_PURO], df1["y_1x2"])
    pipe_ou.fit(df2[FEATURES_OU_PURO], df2["y_o25"])

    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe_1x2, "features": FEATURES_1X2_PURO}, RUTA_MODELO_XG_1X2)
    joblib.dump({"pipeline": pipe_ou, "features": FEATURES_OU_PURO}, RUTA_MODELO_XG_OU)
    RUTA_SNAPSHOT_XG.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    reporte = {
        "fecha_corte": fecha_corte,
        "1x2_oos": {"n": int(len(te1)), "ll_xg": round(ll_xg, 4), "rps_xg": round(rps_xg, 4), "ll_cl": round(ll_cl, 4), "rps_cl": round(rps_cl, 4)},
        "ou25_oos": {"n": int(len(te2)), "ll_xg": round(ll_ou_xg, 4), "ll_ap": round(ll_ou_ap, 4)},
        "roi_1x2_ap": roi_1x2,
        "roi_ou_ap": roi_ou,
    }
    RUTA_REPORTE_XG.write_text(json.dumps(reporte, indent=2), encoding="utf-8")
    return reporte


if __name__ == "__main__":
    entrenar_y_validar_fase2()
