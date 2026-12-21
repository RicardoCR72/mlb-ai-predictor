"""Motor predictivo Dixon-Coles bivariado y cuantitativo para fútbol mundial (V2).

Innovaciones V2:
1. Matriz Bivariada Dixon-Coles con corrección de interdependencia en bajas anotaciones
   tau(0,0), tau(1,0), tau(0,1), tau(1,1) calibrada según rho por liga (-0.095 a -0.125).
2. Probabilidades exactas y desparasitadas para 1X2, Over/Under, Ambos Anotan (BTTS) y Doble Oportunidad (1X/X2).
3. Inferencia xG con ventajas de localía diferenciadas por liga y sesgo de totales.
4. Filtro riguroso de Valor Esperado (EV > 0 y Edge >= +2.5%): Elimina sesgo artificial de underdogs
   y previene apuestas con EV negativo originadas por el vig del bookmaker.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import poisson

from futbol.constantes import obtener_info_liga

_CACHE_MODELO_DC: Optional[Dict[str, Any]] = None
_CACHE_MODELO_XG: Optional[Dict[str, Any]] = None
_DIR_MODELOS = Path(__file__).resolve().parents[1] / "modelos_futbol"
_RUTA_MODELO_DC = _DIR_MODELOS / "dixon_coles_8_ligas.json"


def _cargar_modelo_dixon_coles() -> Dict[str, Any]:
    """Carga y cachea el artefacto entrenado Dixon-Coles MLE por equipo."""
    global _CACHE_MODELO_DC
    if _CACHE_MODELO_DC is not None:
        return _CACHE_MODELO_DC
    if _RUTA_MODELO_DC.exists():
        try:
            _CACHE_MODELO_DC = json.loads(_RUTA_MODELO_DC.read_text(encoding="utf-8"))
            return _CACHE_MODELO_DC
        except Exception:
            pass
    _CACHE_MODELO_DC = {}
    return _CACHE_MODELO_DC


def _cargar_modelos_xg() -> Dict[str, Any]:
    """Carga y cachea los modelos Fase 2 (xG/Tiros 1X2 y O/U 2.5) + snapshot de equipos."""
    global _CACHE_MODELO_XG
    if _CACHE_MODELO_XG is not None:
        return _CACHE_MODELO_XG
    res: Dict[str, Any] = {}
    try:
        import joblib
        p_1x2 = _DIR_MODELOS / "modelo_xg_1x2.joblib"
        p_ou = _DIR_MODELOS / "modelo_xg_ou25.joblib"
        p_snap = _DIR_MODELOS / "snapshot_equipos_xg.json"
        if p_1x2.exists() and p_ou.exists() and p_snap.exists():
            res["m_1x2"] = joblib.load(p_1x2)
            res["m_ou"] = joblib.load(p_ou)
            res["snapshot"] = json.loads(p_snap.read_text(encoding="utf-8"))
    except Exception:
        res = {}
    _CACHE_MODELO_XG = res
    return _CACHE_MODELO_XG


def _predecir_xg_fase2(
    liga_cod: str,
    home_team: str,
    away_team: str,
    linea_tot: float,
) -> Optional[Dict[str, float]]:
    """Calcula probabilidades 1X2 y O/U 2.5 desde el modelo xG/Tiros Fase 2 si ambos equipos están en snapshot."""
    art = _cargar_modelos_xg()
    snap_liga = (art.get("snapshot") or {}).get(liga_cod)
    if not snap_liga:
        return None
    try:
        import pandas as pd
        from futbol.entrenar_dixon_coles import resolver_equipo_en_modelo
        k_h = resolver_equipo_en_modelo(home_team, snap_liga)
        k_a = resolver_equipo_en_modelo(away_team, snap_liga)
        if not k_h or not k_a:
            return None
        h = snap_liga[k_h]
        a = snap_liga[k_a]
        feats = {
            "diff_xg_net_5": (h["xgf_ewm5"] - h["xga_ewm5"]) - (a["xgf_ewm5"] - a["xga_ewm5"]),
            "diff_xg_net_12": (h["xgf_ewm12"] - h["xga_ewm12"]) - (a["xgf_ewm12"] - a["xga_ewm12"]),
            "diff_sot_net_5": (h["sotf_ewm5"] - h["sota_ewm5"]) - (a["sotf_ewm5"] - a["sota_ewm5"]),
            "diff_ppg_12": h["ppg_ewm12"] - a["ppg_ewm12"],
            "diff_luck_5": (h["luck_f_ewm5"] - h["luck_a_ewm5"]) - (a["luck_f_ewm5"] - a["luck_a_ewm5"]),
            "diff_rest": 0.0,
            "h_xgf_ewm12": h["xgf_ewm12"],
            "h_xga_ewm12": h["xga_ewm12"],
            "a_xgf_ewm12": a["xgf_ewm12"],
            "a_xga_ewm12": a["xga_ewm12"],
            "sum_xg_5": 0.5 * (h["xgf_ewm5"] + a["xga_ewm5"]) + 0.5 * (a["xgf_ewm5"] + h["xga_ewm5"]),
            "sum_xg_12": 0.5 * (h["xgf_ewm12"] + a["xga_ewm12"]) + 0.5 * (a["xgf_ewm12"] + h["xga_ewm12"]),
            "sum_sot_5": 0.5 * (h["sotf_ewm5"] + a["sota_ewm5"]) + 0.5 * (a["sotf_ewm5"] + h["sota_ewm5"]),
            "sum_luck_5": h["luck_f_ewm5"] + a["luck_f_ewm5"],
        }
        m1 = art["m_1x2"]
        X1 = pd.DataFrame([[feats[c] for c in m1["features"]]], columns=m1["features"])
        p1 = m1["pipeline"].predict_proba(X1)[0]
        out = {"p_h": float(p1[0]), "p_d": float(p1[1]), "p_a": float(p1[2])}
        if abs(float(linea_tot) - 2.5) <= 0.05:
            m2 = art["m_ou"]
            X2 = pd.DataFrame([[feats[c] for c in m2["features"]]], columns=m2["features"])
            p_o = float(m2["pipeline"].predict_proba(X2)[0, 1])
            out["p_o25"] = p_o
            out["p_u25"] = 1.0 - p_o
        return out
    except Exception:
        return None


def desparasitar_cuotas_1x2(p_h: float, p_d: float, p_a: float) -> Tuple[float, float, float]:
    """Elimina el margen de la casa (overround) para obtener probabilidades reales sin vig."""
    suma = p_h + p_d + p_a
    if suma <= 0:
        return 0.40, 0.28, 0.32
    return round(p_h / suma, 4), round(p_d / suma, 4), round(p_a / suma, 4)


def desparasitar_cuotas_totales(p_o: float, p_u: float) -> Tuple[float, float]:
    """Elimina el margen de la casa en mercado de Totales Over / Under."""
    suma = p_o + p_u
    if suma <= 0:
        return 0.50, 0.50
    return round(p_o / suma, 4), round(p_u / suma, 4)


def estimar_xg_partido(
    p_home_real: float,
    p_draw_real: float,
    p_away_real: float,
    linea_total: float = 2.5,
    p_over_real: float = 0.50,
    media_liga_tot: float = 2.65,
    media_local_liga: float = 1.50,
    media_visita_liga: float = 1.15,
) -> Tuple[float, float]:
    """Deriva los goles esperados (xG) para local y visitante con priors de liga."""
    base_tot = (linea_total * 0.70) + (media_liga_tot * 0.30)
    over_delta = (p_over_real - 0.50) * 0.80
    lambda_total = max(base_tot + over_delta, 1.60)

    # Distribución empírica con ancla a ventaja histórica de localía
    denom = max(p_home_real + p_away_real, 0.01)
    ratio_home_mkt = p_home_real / denom
    ratio_home_liga = media_local_liga / max(media_liga_tot, 0.01)

    # Combinación equilibrada de mercado y liga
    ratio_home = float(np.clip(0.75 * ratio_home_mkt + 0.25 * ratio_home_liga, 0.20, 0.80))

    lambda_home = round(float(lambda_total * ratio_home), 2)
    lambda_away = round(float(lambda_total * (1.0 - ratio_home)), 2)

    return max(lambda_home, 0.30), max(lambda_away, 0.25)


def construir_matriz_dixon_coles(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.115,
    max_goles: int = 10,
) -> np.ndarray:
    """Construye la matriz bivariada ajustada de Dixon-Coles (1997).

    Ajusta la probabilidad de marcadores bajos (0-0, 1-0, 0-1, 1-1) mediante el factor tau.
    """
    grid = np.zeros((max_goles, max_goles), dtype=float)

    for i in range(max_goles):
        p_i = poisson.pmf(i, lambda_home)
        for j in range(max_goles):
            p_j = poisson.pmf(j, lambda_away)
            prob_base = p_i * p_j

            # Ajuste de Dixon-Coles para dependencia de marcadores bajos
            if i == 0 and j == 0:
                tau = 1.0 - (lambda_home * lambda_away * rho)
            elif i == 1 and j == 0:
                tau = 1.0 + (lambda_away * rho)
            elif i == 0 and j == 1:
                tau = 1.0 + (lambda_home * rho)
            elif i == 1 and j == 1:
                tau = 1.0 - rho
            else:
                tau = 1.0

            grid[i, j] = max(prob_base * tau, 0.0)

    # Re-normalización exacta
    suma_total = np.sum(grid)
    if suma_total > 0:
        grid /= suma_total

    return grid


def calcular_ev(prob: float, cuota_dec: float) -> float:
    """Calcula el valor esperado (EV) neto de una apuesta por unidad apostada."""
    if cuota_dec <= 1.0 or prob <= 0.0:
        return -1.0
    return (prob * cuota_dec) - 1.0


def proyectar_partido_futbol(partido: Dict[str, Any]) -> Dict[str, Any]:
    """Calcula la proyección integral de fútbol con modelo Dixon-Coles V2 y selección de valor."""
    liga_cod = partido.get("liga_codigo", "mex.1")
    info_liga = obtener_info_liga(liga_cod)
    def_local = float(info_liga.get("media_goles_local", 1.50))
    def_visita = float(info_liga.get("media_goles_visita", 1.15))
    try:
        from futbol.constantes import obtener_medias_goles_liga
        media_local, media_visita = obtener_medias_goles_liga(liga_cod, defaults=(def_local, def_visita))
    except Exception:
        media_local, media_visita = def_local, def_visita
    media_liga_tot = media_local + media_visita
    rho_liga = float(info_liga.get("rho_dixon_coles", -0.115))
    linea_tot = float(partido.get("linea_total") or info_liga.get("linea_default", 2.5))

    cuota_dec_home = float(partido.get("ml_local_dec") or 1.91)
    cuota_dec_away = float(partido.get("ml_visita_dec") or 1.91)
    cuota_dec_draw = float(partido.get("ml_empate_dec") or 3.20)
    cuota_dec_over = float(partido.get("over_momio_dec") or 1.87)
    cuota_dec_under = float(partido.get("under_momio_dec") or 1.87)

    p_raw_h = float(partido.get("ml_local_prob") or (1.0 / cuota_dec_home if cuota_dec_home > 1.0 else 0.40))
    p_raw_d = float(partido.get("ml_empate_prob") or (1.0 / cuota_dec_draw if cuota_dec_draw > 1.0 else 0.28))
    p_raw_a = float(partido.get("ml_visita_prob") or (1.0 / cuota_dec_away if cuota_dec_away > 1.0 else 0.32))

    p_raw_o = float(partido.get("over_prob_implicita") or (1.0 / cuota_dec_over if cuota_dec_over > 1.0 else 0.52))
    p_raw_u = float(partido.get("under_prob_implicita") or (1.0 / cuota_dec_under if cuota_dec_under > 1.0 else 0.48))

    # 1. Probabilidades de mercado desparasitadas (Vig-free)
    p_mkt_h, p_mkt_d, p_mkt_a = desparasitar_cuotas_1x2(p_raw_h, p_raw_d, p_raw_a)
    p_mkt_o, p_mkt_u = desparasitar_cuotas_totales(p_raw_o, p_raw_u)

    # 2. Inferencia de xG Local y Visita: usar fuerzas reales entrenadas Dixon-Coles MLE por equipo
    home_team = partido.get("equipo_local", "Local")
    away_team = partido.get("equipo_visita", "Visita")
    modelo_fuente = "fallback_mercado"
    modelo_dc = _cargar_modelo_dixon_coles()
    liga_dc = (modelo_dc.get("ligas") or {}).get(liga_cod)

    pred_dc = None
    if liga_dc:
        try:
            from futbol.entrenar_dixon_coles import predecir_lambdas_dixon_coles
            pred_dc = predecir_lambdas_dixon_coles(liga_dc, home_team, away_team)
        except Exception:
            pred_dc = None

    if pred_dc is not None:
        xg_local, xg_visita, rho_dc, _ = pred_dc
        rho_liga = float(rho_dc)
        modelo_fuente = "dixon_coles_mle_v3"
    else:
        xg_local, xg_visita = estimar_xg_partido(
            p_home_real=p_mkt_h,
            p_draw_real=p_mkt_d,
            p_away_real=p_mkt_a,
            linea_total=linea_tot,
            p_over_real=p_mkt_o,
            media_liga_tot=media_liga_tot,
            media_local_liga=media_local,
            media_visita_liga=media_visita,
        )

    # 3. Matriz bivariada 10x10 Dixon-Coles
    max_g = 10
    grid = construir_matriz_dixon_coles(xg_local, xg_visita, rho=rho_liga, max_goles=max_g)

    # 1X2 Dixon-Coles + Ensamble xG/Tiros Fase 2 (si disponible)
    p_dc_home = float(np.sum(np.tril(grid, -1)))
    p_dc_draw = float(np.sum(np.diag(grid)))
    p_dc_away = float(np.sum(np.triu(grid, 1)))

    i_idx, j_idx = np.meshgrid(np.arange(max_g), np.arange(max_g), indexing="ij")
    p_dc_over = float(np.sum(grid[i_idx + j_idx > linea_tot]))
    p_dc_under = float(np.sum(grid[i_idx + j_idx < linea_tot]))

    pred_xg2 = _predecir_xg_fase2(liga_cod, home_team, away_team, linea_tot)
    if pred_xg2 is not None and modelo_fuente == "dixon_coles_mle_v3":
        # Ensamble propio: 55% xG/Tiros Fase 2 + 45% Dixon-Coles MLE
        p_mod_home = 0.55 * pred_xg2["p_h"] + 0.45 * p_dc_home
        p_mod_draw = 0.55 * pred_xg2["p_d"] + 0.45 * p_dc_draw
        p_mod_away = 0.55 * pred_xg2["p_a"] + 0.45 * p_dc_away
        if "p_o25" in pred_xg2:
            p_mod_over = 0.55 * pred_xg2["p_o25"] + 0.45 * p_dc_over
            p_mod_under = 0.55 * pred_xg2["p_u25"] + 0.45 * p_dc_under
        else:
            p_mod_over, p_mod_under = p_dc_over, p_dc_under
        modelo_fuente = "ensamble_xg_dixon_coles_v3"
    else:
        p_mod_home, p_mod_draw, p_mod_away = p_dc_home, p_dc_draw, p_dc_away
        p_mod_over, p_mod_under = p_dc_over, p_dc_under

    # Ponderación Bayesiana calibrada en backtest OOS (30% Modelo propio / 70% Mercado sin vig)
    w_dc = 0.30 if modelo_fuente != "fallback_mercado" else 0.15
    w_mkt = 1.0 - w_dc
    p_final_home = w_dc * p_mod_home + w_mkt * p_mkt_h
    p_final_draw = w_dc * p_mod_draw + w_mkt * p_mkt_d
    p_final_away = w_dc * p_mod_away + w_mkt * p_mkt_a

    suma_ml = p_final_home + p_final_draw + p_final_away
    p_final_home = round(p_final_home / suma_ml, 4)
    p_final_draw = round(p_final_draw / suma_ml, 4)
    p_final_away = round(p_final_away / suma_ml, 4)

    p_final_over = w_dc * p_mod_over + w_mkt * p_mkt_o
    p_final_under = w_dc * p_mod_under + w_mkt * p_mkt_u
    suma_tot = p_final_over + p_final_under
    p_final_over = round(p_final_over / suma_tot, 4)
    p_final_under = round(p_final_under / suma_tot, 4)

    # Ambos Anotan (BTTS)
    p_btts_si_dc = float(np.sum(grid[1:, 1:]))
    p_btts_no_dc = 1.0 - p_btts_si_dc
    media_btts = float(info_liga.get("media_btts_pct", 0.52))
    p_btts_si = round(0.70 * p_btts_si_dc + 0.30 * media_btts, 4)
    p_btts_no = round(1.0 - p_btts_si, 4)

    cuota_dec_home = float(partido.get("ml_local_dec") or 1.91)
    cuota_dec_away = float(partido.get("ml_visita_dec") or 1.91)
    cuota_dec_draw = float(partido.get("ml_empate_dec") or 3.20)
    cuota_dec_over = float(partido.get("over_momio_dec") or 1.87)
    cuota_dec_under = float(partido.get("under_momio_dec") or 1.87)

    # Calibración conjunta en el símplex 1X2 (preserva normalización al 100% y valor real del favorito)
    from core.calibracion_probabilidades import calibrar_probabilidades_1x2, calibrar_probabilidad
    p_final_home_cal, p_final_draw_cal, p_final_away_cal = calibrar_probabilidades_1x2(
        p_final_home, p_final_draw, p_final_away, temp=1.05
    )
    p_final_over_cal = float(calibrar_probabilidad(p_final_over, cuota_dec_over))
    p_final_under_cal = float(calibrar_probabilidad(p_final_under, cuota_dec_under))

    # Doble Oportunidad calibrada
    p_1x = round(p_final_home_cal + p_final_draw_cal, 4)
    p_x2 = round(p_final_away_cal + p_final_draw_cal, 4)

    # Empate No Acción (Draw No Bet)
    denom_dnb = max(p_final_home_cal + p_final_away_cal, 0.01)
    p_dnb_home = round(p_final_home_cal / denom_dnb, 4)
    p_dnb_away = round(p_final_away_cal / denom_dnb, 4)

    # Marcador más probable
    max_idx = np.unravel_index(np.argmax(grid), grid.shape)
    marcador_esperado = f"{max_idx[0]} - {max_idx[1]}"
    prob_marcador = round(float(grid[max_idx]), 3)

    # Edges directos calibrados contra probabilidad implícita del bookmaker
    p_impl_home = 1.0 / cuota_dec_home if cuota_dec_home > 1.0 else p_raw_h
    p_impl_away = 1.0 / cuota_dec_away if cuota_dec_away > 1.0 else p_raw_a
    p_impl_draw = 1.0 / cuota_dec_draw if cuota_dec_draw > 1.0 else p_raw_d
    p_impl_over = 1.0 / cuota_dec_over if cuota_dec_over > 1.0 else p_raw_o
    p_impl_under = 1.0 / cuota_dec_under if cuota_dec_under > 1.0 else p_raw_u

    edge_home = round(p_final_home_cal - p_impl_home, 4)
    edge_away = round(p_final_away_cal - p_impl_away, 4)
    edge_draw = round(p_final_draw_cal - p_impl_draw, 4)
    edge_over = round(p_final_over_cal - p_impl_over, 4)
    edge_under = round(p_final_under_cal - p_impl_under, 4)

    # EV para cada mercado estándar con probabilidades calibradas
    ev_home = calcular_ev(p_final_home_cal, cuota_dec_home)
    ev_away = calcular_ev(p_final_away_cal, cuota_dec_away)
    ev_draw = calcular_ev(p_final_draw_cal, cuota_dec_draw)
    ev_over = calcular_ev(p_final_over_cal, cuota_dec_over)
    ev_under = calcular_ev(p_final_under_cal, cuota_dec_under)

    home_team = partido.get("equipo_local", "Local")
    away_team = partido.get("equipo_visita", "Visita")
    xg_total = xg_local + xg_visita
    delta_xg = xg_total - linea_tot

    # 4. Generación y Evaluación de Candidatos con Filtro de Valor Riguroso y Margen de Goles
    candidatos: List[Dict[str, Any]] = []

    # Mercado Totales: OVER (Requiere margen de xG >= +0.28, Edge >= +4.5%, EV >= +2.5% y Prob >= 54%)
    if delta_xg >= 0.28 and edge_over >= 0.045 and ev_over >= 0.025 and p_final_over_cal >= 0.54:
        candidatos.append({
            "mercado": "Totales (Over/Under)",
            "seleccion": f"OVER {linea_tot:g} Goles",
            "probabilidad": p_final_over_cal,
            "edge": edge_over,
            "ev": ev_over,
            "cuota": partido.get("over_momio") or "-115",
            "cuota_dec": cuota_dec_over,
            "detalle": f"xG Proyectado: {xg_total:.2f} goles vs línea {linea_tot:g} (Over Calibrado: {p_final_over_cal*100:.1f}%, EV: +{ev_over*100:.1f}%)",
        })

    # Mercado Totales: UNDER (Requiere margen de xG <= -0.28, Edge >= +4.5%, EV >= +2.5% y Prob >= 54%)
    if delta_xg <= -0.28 and edge_under >= 0.045 and ev_under >= 0.025 and p_final_under_cal >= 0.54:
        candidatos.append({
            "mercado": "Totales (Over/Under)",
            "seleccion": f"UNDER {linea_tot:g} Goles",
            "probabilidad": p_final_under_cal,
            "edge": edge_under,
            "ev": ev_under,
            "cuota": partido.get("under_momio") or "-115",
            "cuota_dec": cuota_dec_under,
            "detalle": f"xG Proyectado: {xg_total:.2f} goles vs línea {linea_tot:g} (Under Calibrado: {p_final_under_cal*100:.1f}%, EV: +{ev_under*100:.1f}%)",
        })

    # Mercado Moneyline: Mutuamente excluyente. Solo califica el equipo con favoritismo neto y convicción prob >= 48% con ventaja
    if p_final_home_cal >= 0.48 and p_final_home_cal > (p_final_away_cal + 0.08) and edge_home >= 0.025 and ev_home >= 0.020:
        candidatos.append({
            "mercado": "Moneyline",
            "seleccion": f"{home_team} ML",
            "probabilidad": p_final_home_cal,
            "edge": edge_home,
            "ev": ev_home,
            "cuota": partido.get("moneyline_local") or "-110",
            "cuota_dec": cuota_dec_home,
            "confianza": "ALTA" if edge_home >= 0.055 and ev_home >= 0.040 and p_final_home_cal >= 0.52 else "MEDIA",
            "detalle": f"Ventaja local proyectada (Prob Calibrada: {p_final_home_cal*100:.1f}%, xG: {xg_local:.2f} vs {xg_visita:.2f}, EV: +{ev_home*100:.1f}%)",
        })
    elif p_final_away_cal >= 0.48 and p_final_away_cal > (p_final_home_cal + 0.08) and edge_away >= 0.025 and ev_away >= 0.020:
        candidatos.append({
            "mercado": "Moneyline",
            "seleccion": f"{away_team} ML",
            "probabilidad": p_final_away_cal,
            "edge": edge_away,
            "ev": ev_away,
            "cuota": partido.get("moneyline_visita") or "-110",
            "cuota_dec": cuota_dec_away,
            "confianza": "ALTA" if edge_away >= 0.055 and ev_away >= 0.040 and p_final_away_cal >= 0.50 else "MEDIA",
            "detalle": f"Superioridad visitante proyectada (Prob Calibrada: {p_final_away_cal*100:.1f}%, xG: {xg_visita:.2f} vs {xg_local:.2f}, EV: +{ev_away*100:.1f}%)",
        })

    # Mercado Doble Oportunidad (1X / X2): cuota sintética realista con vig del bookmaker (* 0.95, nunca * 1.05)
    cuota_dec_1x = round(1.0 / (1.0 / cuota_dec_home + 1.0 / cuota_dec_draw) * 0.95, 2) if cuota_dec_home > 1.0 and cuota_dec_draw > 1.0 else 1.25
    p_1x_impl = 1.0 / cuota_dec_1x if cuota_dec_1x > 1.0 else 1.0
    edge_1x = round(p_1x - p_1x_impl, 4)
    ev_1x = calcular_ev(p_1x, cuota_dec_1x)
    if cuota_dec_1x >= 1.25 and p_1x >= 0.65 and edge_1x >= 0.025 and ev_1x >= 0.020 and p_final_home_cal >= 0.38:
        candidatos.append({
            "mercado": "Doble Oportunidad (1X/X2)",
            "seleccion": f"{home_team} o Empate (1X)",
            "probabilidad": p_1x,
            "edge": edge_1x,
            "ev": ev_1x,
            "cuota": f"{cuota_dec_1x:.2f}",
            "cuota_dec": cuota_dec_1x,
            "confianza": "ALTA" if p_1x >= 0.75 and edge_1x >= 0.05 else "MEDIA",
            "detalle": f"Doble Oportunidad Local sólida (Prob 1X: {p_1x*100:.1f}%, EV: {ev_1x*100:+.1f}%)",
        })

    cuota_dec_x2 = round(1.0 / (1.0 / cuota_dec_away + 1.0 / cuota_dec_draw) * 0.95, 2) if cuota_dec_away > 1.0 and cuota_dec_draw > 1.0 else 1.25
    p_x2_impl = 1.0 / cuota_dec_x2 if cuota_dec_x2 > 1.0 else 1.0
    edge_x2 = round(p_x2 - p_x2_impl, 4)
    ev_x2 = calcular_ev(p_x2, cuota_dec_x2)
    if cuota_dec_x2 >= 1.25 and p_x2 >= 0.65 and edge_x2 >= 0.025 and ev_x2 >= 0.020 and p_final_away_cal >= 0.38:
        candidatos.append({
            "mercado": "Doble Oportunidad (1X/X2)",
            "seleccion": f"Empate o {away_team} (X2)",
            "probabilidad": p_x2,
            "edge": edge_x2,
            "ev": ev_x2,
            "cuota": f"{cuota_dec_x2:.2f}",
            "cuota_dec": cuota_dec_x2,
            "confianza": "ALTA" if p_x2 >= 0.75 and edge_x2 >= 0.05 else "MEDIA",
            "detalle": f"Doble Oportunidad Visitante sólida (Prob X2: {p_x2*100:.1f}%, EV: {ev_x2*100:+.1f}%)",
        })

    # Mercado Moneyline: Empate de alto valor
    if p_final_draw_cal >= 0.30 and edge_draw >= 0.050 and ev_draw >= 0.040:
        candidatos.append({
            "mercado": "Moneyline",
            "seleccion": "Empate (X)",
            "probabilidad": p_final_draw_cal,
            "edge": edge_draw,
            "ev": ev_draw,
            "cuota": partido.get("moneyline_empate") or "+250",
            "cuota_dec": cuota_dec_draw,
            "confianza": "MEDIA" if p_final_draw_cal >= 0.32 else "LONGSHOT",
            "detalle": f"Empate de alto valor proyectado (Prob Calibrada: {p_final_draw_cal*100:.1f}%, xG: {xg_local:.2f} vs {xg_visita:.2f}, EV: +{ev_draw*100:.1f}%)",
        })

    # Mercado Ambos Anotan (BTTS): SÍ — SOLO si existe cuota real publicada (nunca inventar 1.85)
    cuota_dec_btts_si_raw = partido.get("btts_si_momio_dec") or partido.get("btts_momio_dec")
    cuota_dec_btts_si = float(cuota_dec_btts_si_raw) if cuota_dec_btts_si_raw else 0.0
    if cuota_dec_btts_si > 1.05:
        cuota_btts_si_str = partido.get("btts_si_momio") or partido.get("btts_momio") or f"{cuota_dec_btts_si:.2f}"
        p_btts_si_impl = 1.0 / cuota_dec_btts_si
        p_btts_si_cal = float(calibrar_probabilidad(p_btts_si, cuota_dec_btts_si))
        ev_btts_si = calcular_ev(p_btts_si_cal, cuota_dec_btts_si)
        edge_btts_si = p_btts_si_cal - p_btts_si_impl
        if p_btts_si_cal >= 0.56 and edge_btts_si >= 0.025 and ev_btts_si >= 0.020 and xg_local >= 1.20 and xg_visita >= 1.10:
            candidatos.append({
                "mercado": "Ambos Anotan (BTTS)",
                "seleccion": "Ambos Anotan: SÍ",
                "probabilidad": p_btts_si_cal,
                "edge": round(edge_btts_si, 4),
                "ev": round(ev_btts_si, 4),
                "cuota": cuota_btts_si_str,
                "cuota_dec": cuota_dec_btts_si,
                "confianza": "ALTA" if p_btts_si_cal >= 0.62 and edge_btts_si >= 0.05 else "MEDIA",
                "detalle": f"Flujo ofensivo mutuo alto (xG {xg_local:.2f} y {xg_visita:.2f}, BTTS SÍ Calibrado: {p_btts_si_cal*100:.1f}%, EV: {ev_btts_si*100:+.1f}%)",
            })

    # Mercado Ambos Anotan (BTTS): NO — SOLO si existe cuota real publicada (nunca inventar 1.95)
    cuota_dec_btts_no_raw = partido.get("btts_no_momio_dec")
    cuota_dec_btts_no = float(cuota_dec_btts_no_raw) if cuota_dec_btts_no_raw else 0.0
    if cuota_dec_btts_no > 1.05:
        cuota_btts_no_str = partido.get("btts_no_momio") or f"{cuota_dec_btts_no:.2f}"
        p_btts_no_impl = 1.0 / cuota_dec_btts_no
        p_btts_no_cal = float(calibrar_probabilidad(p_btts_no, cuota_dec_btts_no))
        ev_btts_no = calcular_ev(p_btts_no_cal, cuota_dec_btts_no)
        edge_btts_no = p_btts_no_cal - p_btts_no_impl
        if p_btts_no_cal >= 0.54 and edge_btts_no >= 0.025 and ev_btts_no >= 0.020 and (xg_local < 1.15 or xg_visita < 1.05 or xg_total <= 2.25):
            candidatos.append({
                "mercado": "Ambos Anotan (BTTS)",
                "seleccion": "Ambos Anotan: NO",
                "probabilidad": p_btts_no_cal,
                "edge": round(edge_btts_no, 4),
                "ev": round(ev_btts_no, 4),
                "cuota": cuota_btts_no_str,
                "cuota_dec": cuota_dec_btts_no,
                "confianza": "ALTA" if p_btts_no_cal >= 0.60 and edge_btts_no >= 0.05 else "MEDIA",
                "detalle": f"Solidez defensiva proyectada (xG {xg_local:.2f} y {xg_visita:.2f}, BTTS NO Calibrado: {p_btts_no_cal*100:.1f}%, EV: {ev_btts_no*100:+.1f}%)",
            })

    # Si ningún candidato supera el umbral de valor puro, crear un LEAN objetivo sin inventar edge positivo
    if candidatos:
        # Ponderación de selección basada en Probabilidad + Edge + EV
        def ranking_score(c: Dict[str, Any]) -> float:
            p = float(c.get("probabilidad", 0.5))
            ed = float(c.get("edge", 0.0))
            ev = float(c.get("ev", 0.0))
            return (p ** 1.35) * (1.0 + 2.0 * max(ed, 0.0)) * (1.0 + max(ev, 0.0))

        candidatos.sort(key=ranking_score, reverse=True)
        mejor = candidatos[0]

        c_prob = mejor["probabilidad"]
        c_edge = mejor.get("edge", 0.0)
        c_ev = mejor.get("ev", 0.0)

        if c_prob < 0.45:
            confianza = "LONGSHOT"
        elif c_prob >= 0.52 and c_edge >= 0.065 and c_ev >= 0.040:
            confianza = "ALTA"
        elif c_edge >= 0.045 and c_ev >= 0.025:
            confianza = "MEDIA"
        else:
            confianza = "NEUTRAL"
    else:
        # Selección pasiva (Lean neutral): Escoge el resultado de mayor probabilidad matemática
        if p_final_over_cal >= p_final_under_cal:
            sel_lean = f"OVER {linea_tot:g} Goles"
            prob_lean = p_final_over_cal
            ed_lean = edge_over
            ev_lean = ev_over
            cuota_lean = partido.get("over_momio") or "-115"
            cuota_dec_lean = cuota_dec_over
        else:
            sel_lean = f"UNDER {linea_tot:g} Goles"
            prob_lean = p_final_under_cal
            ed_lean = edge_under
            ev_lean = ev_under
            cuota_lean = partido.get("under_momio") or "-115"
            cuota_dec_lean = cuota_dec_under

        mejor = {
            "mercado": "Totales (Over/Under)",
            "seleccion": sel_lean,
            "probabilidad": prob_lean,
            "edge": ed_lean,
            "ev": ev_lean,
            "cuota": cuota_lean,
            "cuota_dec": cuota_dec_lean,
            "detalle": f"Línea de mercado eficiente (xG Total: {xg_total:.2f} vs línea {linea_tot:g}). Descartado para proteger bankroll.",
        }
        confianza = "NEUTRAL"

    return {
        "modelo_fuente": modelo_fuente,
        "xg_local": xg_local,
        "xg_visita": xg_visita,
        "total_proyectado": round(xg_local + xg_visita, 2),
        "marcador_mas_probable": marcador_esperado,
        "prob_marcador_mas_probable": prob_marcador,
        # Probabilidades 1X2 Calibradas en el Símplex
        "prob_local": p_final_home_cal,
        "prob_empate": p_final_draw_cal,
        "prob_visita": p_final_away_cal,
        "prob_local_cruda": p_final_home,
        "prob_empate_cruda": p_final_draw,
        "prob_visita_cruda": p_final_away,
        # Probabilidades Totales
        "prob_over": p_final_over,
        "prob_under": p_final_under,
        # Probabilidades Avanzadas Dixon-Coles
        "prob_btts_si": p_btts_si,
        "prob_btts_no": p_btts_no,
        "prob_1x": p_1x,
        "prob_x2": p_x2,
        "prob_dnb_local": p_dnb_home,
        "prob_dnb_visita": p_dnb_away,
        # Edges
        "edge_local": round(edge_home, 4),
        "edge_visita": round(edge_away, 4),
        "edge_empate": round(edge_draw, 4),
        "edge_over": round(edge_over, 4),
        "edge_under": round(edge_under, 4),
        # Pick Oficial y Métricas
        "pick_mercado": mejor["mercado"],
        "pick_seleccion": mejor["seleccion"],
        "pick_probabilidad": round(mejor["probabilidad"], 4),
        "pick_edge": round(float(mejor.get("edge", 0.0)), 4),
        "pick_ev": round(float(mejor.get("ev", 0.0)), 4),
        "pick_cuota": mejor.get("cuota"),
        "pick_cuota_dec": mejor.get("cuota_dec"),
        "pick_detalle": mejor.get("detalle", ""),
        "confianza": confianza,
        "candidatos": candidatos,
    }
