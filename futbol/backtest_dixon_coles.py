"""Backtest walk-forward Out-of-Sample (OOS) del modelo Dixon-Coles MLE en 8 ligas.

Evalúa estrictamente sin fuga temporal (entrenando solo con partidos < fecha_corte
y probando sobre los siguientes 30 días) frente a cuotas reales de cierre (Pinnacle/Mercado):
- Log-Loss 1X2 y Ranked Probability Score (RPS)
- Log-Loss Over/Under 2.5
- ROI OOS real por mercado y umbral de edge/EV (con y sin mezcla Bayesiana con el mercado)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd

from futbol.descargar_historico import RUTA_SALIDA as RUTA_HISTORICO
from futbol.entrenar_dixon_coles import ajustar_dixon_coles_liga, predecir_lambdas_dixon_coles
from futbol.modelo_futbol import construir_matriz_dixon_coles, desparasitar_cuotas_1x2, desparasitar_cuotas_totales

RUTA_REPORTE_OOS = RAIZ / "modelos_futbol" / "backtest_dixon_coles_oos.json"


def rps_1x2(p_h: float, p_d: float, p_a: float, y_idx: int) -> float:
    """Ranked Probability Score (menor es mejor; estándar académico en fútbol)."""
    probs = np.array([p_h, p_d, p_a], dtype=float)
    obs = np.zeros(3, dtype=float)
    obs[y_idx] = 1.0
    cum_p = np.cumsum(probs)[:2]
    cum_o = np.cumsum(obs)[:2]
    return float(0.5 * np.sum((cum_p - cum_o) ** 2))


def ejecutar_backtest_oos(
    fecha_inicio_test: str = "2025-08-01",
    paso_dias: int = 45,
    xi: float = 0.0020,
    l2_reg: float = 0.08,
) -> Dict:
    df = pd.read_parquet(RUTA_HISTORICO)
    df["fecha"] = pd.to_datetime(df["fecha"])
    t_start = pd.Timestamp(fecha_inicio_test)
    t_end = df["fecha"].max()

    registros: List[Dict] = []

    for liga_cod, df_l in df.groupby("liga_codigo"):
        df_l = df_l.sort_values("fecha").reset_index(drop=True)
        corte = t_start
        while corte < t_end:
            sig = corte + pd.Timedelta(days=paso_dias)
            train = df_l[df_l["fecha"] < corte]
            test = df_l[(df_l["fecha"] >= corte) & (df_l["fecha"] < sig)]
            corte = sig
            if len(train) < 120 or test.empty:
                continue

            mod = ajustar_dixon_coles_liga(train, xi=xi, l2_reg=l2_reg, fecha_referencia=train["fecha"].max())

            for r in test.itertuples(index=False):
                pred = predecir_lambdas_dixon_coles(mod, r.equipo_local, r.equipo_visita)
                if pred is None:
                    continue
                lam_h, lam_a, rho, _ = pred
                grid = construir_matriz_dixon_coles(lam_h, lam_a, rho=rho, max_goles=10)
                p_dc_h = float(np.sum(np.tril(grid, -1)))
                p_dc_d = float(np.sum(np.diag(grid)))
                p_dc_a = float(np.sum(np.triu(grid, 1)))
                i_idx, j_idx = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
                p_dc_o25 = float(np.sum(grid[i_idx + j_idx > 2.5]))
                p_dc_u25 = 1.0 - p_dc_o25

                gh, ga = int(r.goles_local), int(r.goles_visita)
                y_1x2 = 0 if gh > ga else (1 if gh == ga else 2)
                y_o25 = 1 if (gh + ga) > 2.5 else 0

                ch, cd, ca = float(r.cuota_local), float(r.cuota_empate), float(r.cuota_visita)
                co, cu = float(r.cuota_over25), float(r.cuota_under25)

                has_1x2 = np.isfinite(ch) and np.isfinite(cd) and np.isfinite(ca) and ch > 1.01 and cd > 1.01 and ca > 1.01
                has_o25 = np.isfinite(co) and np.isfinite(cu) and co > 1.01 and cu > 1.01

                if has_1x2:
                    pm_h, pm_d, pm_a = desparasitar_cuotas_1x2(1.0 / ch, 1.0 / cd, 1.0 / ca)
                else:
                    pm_h = pm_d = pm_a = np.nan

                if has_o25:
                    pm_o, pm_u = desparasitar_cuotas_totales(1.0 / co, 1.0 / cu)
                else:
                    pm_o = pm_u = np.nan

                registros.append({
                    "liga": str(liga_cod),
                    "fecha": str(r.fecha.date()),
                    "y_1x2": y_1x2,
                    "y_o25": y_o25,
                    "p_dc_h": p_dc_h, "p_dc_d": p_dc_d, "p_dc_a": p_dc_a,
                    "p_dc_o25": p_dc_o25, "p_dc_u25": p_dc_u25,
                    "pm_h": pm_h, "pm_d": pm_d, "pm_a": pm_a,
                    "pm_o": pm_o, "pm_u": pm_u,
                    "ch": ch if has_1x2 else np.nan,
                    "cd": cd if has_1x2 else np.nan,
                    "ca": ca if has_1x2 else np.nan,
                    "co": co if has_o25 else np.nan,
                    "cu": cu if has_o25 else np.nan,
                })

    ev = pd.DataFrame(registros)
    print(f"=== BACKTEST WALK-FORWARD OOS (>= {fecha_inicio_test}) | n={len(ev):,} partidos ===")

    # 1. Calidad probabilística 1X2
    ev1 = ev.dropna(subset=["pm_h"]).copy()
    eps = 1e-6

    def eval_1x2(p_cols, nombre):
        P = np.clip(ev1[p_cols].to_numpy(dtype=float), eps, 1.0 - eps)
        P = P / P.sum(axis=1, keepdims=True)
        y = ev1["y_1x2"].to_numpy(dtype=int)
        ll = float(-np.mean(np.log(P[np.arange(len(y)), y])))
        rps = float(np.mean([rps_1x2(P[i, 0], P[i, 1], P[i, 2], y[i]) for i in range(len(y))]))
        print(f"  1X2 {nombre:26s} | n={len(ev1):,} | LogLoss={ll:.4f} | RPS={rps:.4f}")
        return {"n": int(len(ev1)), "logloss": round(ll, 4), "rps": round(rps, 4)}

    m_dc = eval_1x2(["p_dc_h", "p_dc_d", "p_dc_a"], "Dixon-Coles MLE Puro")
    m_mkt = eval_1x2(["pm_h", "pm_d", "pm_a"], "Mercado Pinnacle (sin vig)")

    # Evaluar mezclas Bayesianas w * DC + (1-w) * MKT
    res_mezclas = {}
    for w in [0.25, 0.35, 0.50]:
        for side, dc_c, mk_c in [("h", "p_dc_h", "pm_h"), ("d", "p_dc_d", "pm_d"), ("a", "p_dc_a", "pm_a")]:
            ev1[f"pb_{side}"] = w * ev1[dc_c] + (1.0 - w) * ev1[mk_c]
        res_mezclas[f"w_{int(w*100)}"] = eval_1x2(["pb_h", "pb_d", "pb_a"], f"Ensamble {int(w*100)}% DC / {int((1-w)*100)}% MKT")

    # 2. Calidad probabilística Over/Under 2.5
    ev2 = ev.dropna(subset=["pm_o"]).copy()
    if not ev2.empty:
        y2 = ev2["y_o25"].to_numpy(dtype=int)
        for col, name in [("p_dc_o25", "Dixon-Coles Puro O/U 2.5"), ("pm_o", "Pinnacle sin vig O/U 2.5")]:
            p = np.clip(ev2[col].to_numpy(dtype=float), eps, 1.0 - eps)
            ll = float(-np.mean(y2 * np.log(p) + (1 - y2) * np.log(1 - p)))
            brier = float(np.mean((p - y2) ** 2))
            print(f"  O/U {name:26s} | n={len(ev2):,} | LogLoss={ll:.4f} | Brier={brier:.4f}")
        p_mix = np.clip(0.35 * ev2["p_dc_o25"].to_numpy() + 0.65 * ev2["pm_o"].to_numpy(), eps, 1.0 - eps)
        ll_m = float(-np.mean(y2 * np.log(p_mix) + (1 - y2) * np.log(1 - p_mix)))
        br_m = float(np.mean((p_mix - y2) ** 2))
        print(f"  O/U {'Ensamble 35% DC / 65% MKT':26s} | n={len(ev2):,} | LogLoss={ll_m:.4f} | Brier={br_m:.4f}")

    # 3. Simulación de ROI OOS contra cuotas reales de cierre (1X2 y O/U 2.5)
    print("\n=== SIMULACION ROI OOS (vs CUOTAS REALES DE CIERRE PINNACLE) ===")
    roi_summary = {}
    for w in [0.35, 0.50, 1.00]:
        for min_ev in [0.02, 0.04, 0.06]:
            u_tot, n_bets, wins = 0.0, 0, 0
            for r in ev1.itertuples(index=False):
                # Evaluar Home / Away ML (excluir longshots extremos cuota > 3.5)
                for idx_s, p_dc, p_m, odd in [(0, r.p_dc_h, r.pm_h, r.ch), (2, r.p_dc_a, r.pm_a, r.ca)]:
                    p_est = w * p_dc + (1.0 - w) * p_m
                    ev_val = p_est * odd - 1.0
                    if ev_val >= min_ev and 1.40 <= odd <= 3.50 and p_est >= 0.42:
                        n_bets += 1
                        if r.y_1x2 == idx_s:
                            u_tot += odd - 1.0
                            wins += 1
                        else:
                            u_tot -= 1.0
            roi = 100.0 * u_tot / n_bets if n_bets else 0.0
            wr = 100.0 * wins / n_bets if n_bets else 0.0
            print(f"  1X2 (w_dc={w:.2f}, EV>={min_ev*100:.0f}%): n={n_bets:4d} | WR={wr:5.1f}% | {u_tot:+7.2f} u | ROI={roi:+5.2f}%")
            roi_summary[f"1x2_w{int(w*100)}_ev{int(min_ev*100)}"] = {"n": n_bets, "wr": round(wr, 2), "u": round(u_tot, 2), "roi": round(roi, 2)}

    if not ev2.empty:
        for w in [0.35, 0.50, 1.00]:
            for min_ev in [0.02, 0.04]:
                u_tot, n_bets, wins = 0.0, 0, 0
                for r in ev2.itertuples(index=False):
                    for target, p_dc, p_m, odd in [(1, r.p_dc_o25, r.pm_o, r.co), (0, r.p_dc_u25, r.pm_u, r.cu)]:
                        p_est = w * p_dc + (1.0 - w) * p_m
                        ev_val = p_est * odd - 1.0
                        if ev_val >= min_ev and 1.50 <= odd <= 2.60 and p_est >= 0.52:
                            n_bets += 1
                            if r.y_o25 == target:
                                u_tot += odd - 1.0
                                wins += 1
                            else:
                                u_tot -= 1.0
                roi = 100.0 * u_tot / n_bets if n_bets else 0.0
                wr = 100.0 * wins / n_bets if n_bets else 0.0
                print(f"  O/U (w_dc={w:.2f}, EV>={min_ev*100:.0f}%): n={n_bets:4d} | WR={wr:5.1f}% | {u_tot:+7.2f} u | ROI={roi:+5.2f}%")
                roi_summary[f"ou_w{int(w*100)}_ev{int(min_ev*100)}"] = {"n": n_bets, "wr": round(wr, 2), "u": round(u_tot, 2), "roi": round(roi, 2)}

    reporte = {
        "fecha_inicio_test": fecha_inicio_test,
        "n_total": int(len(ev)),
        "dc_puro_1x2": m_dc,
        "mercado_1x2": m_mkt,
        "mezclas_1x2": res_mezclas,
        "roi_oos": roi_summary,
    }
    RUTA_REPORTE_OOS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_REPORTE_OOS.write_text(json.dumps(reporte, indent=2), encoding="utf-8")
    return reporte


if __name__ == "__main__":
    ejecutar_backtest_oos()
