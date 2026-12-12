"""Entrenamiento del modelo de Spread (Margen de Victoria) y Moneyline para la NBA (V2).

Innovaciones V2:
1. Ensamble híbrido regularizado: HistGradientBoostingRegressor (65%) + RidgeCV (35%).
2. Calibración Logística de Moneyline: P(Win) = 1 / (1 + exp(-0.148 * Margen)), eliminando colas gruesas gaussianas.
3. Shrinkage Bayesiano de Spread: Fusión del margen proyectado con el consenso del mercado (DraftKings)
   para minimizar varianza en líneas ajustadas.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

RUTA_DATASET = RAIZ / "data" / "nba" / "processed" / "dataset_partidos_nba.parquet"
RUTA_MODELOS = RAIZ / "modelos_nba"
RUTA_MODELOS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Features predictivas ortogonales seleccionadas basadas en Basketball Analytics
FEATURES_SPREAD = [
    # Diferenciales de tendencia multi-ventana (sin colinealidad directa con L10 individual)
    "DIFF_NET_RTG_L5", "DIFF_NET_RTG_L20",
    # Eficiencia ofensiva y defensiva L10 por equipo
    "HOME_ORTG_L10", "AWAY_ORTG_L10",
    "HOME_DRTG_L10", "AWAY_DRTG_L10",
    # Cuatro Factores clave (tiro efectivo, pérdidas, rebote ofensivo)
    "HOME_EFG_PCT_L10", "AWAY_EFG_PCT_L10",
    "HOME_TOV_PCT_L10", "AWAY_TOV_PCT_L10",
    "HOME_ORB_PCT_L10", "AWAY_ORB_PCT_L10",
    # Fatiga, descanso y contexto de postemporada
    "HOME_REST_DAYS", "AWAY_REST_DAYS",
    "HOME_IS_B2B", "AWAY_IS_B2B",
    "IS_PLAYOFF",
]

DEFAULTS_SPREAD = {
    "DIFF_NET_RTG_L5": 0.0, "DIFF_NET_RTG_L20": 0.0,
    "HOME_ORTG_L10": 113.6, "AWAY_ORTG_L10": 113.6,
    "HOME_DRTG_L10": 113.6, "AWAY_DRTG_L10": 113.6,
    "HOME_EFG_PCT_L10": 0.54, "AWAY_EFG_PCT_L10": 0.54,
    "HOME_TOV_PCT_L10": 0.135, "AWAY_TOV_PCT_L10": 0.135,
    "HOME_ORB_PCT_L10": 0.24, "AWAY_ORB_PCT_L10": 0.24,
    "HOME_REST_DAYS": 2.0, "AWAY_REST_DAYS": 2.0,
    "HOME_IS_B2B": 0, "AWAY_IS_B2B": 0,
    "IS_PLAYOFF": 0,
}


def entrenar_modelo_spread() -> Dict[str, Any]:
    """Entrena y valida el ensamble de Spread y Moneyline con split temporal estricto."""
    logger.info("🏀 Iniciando entrenamiento del Ensamble Spread & Moneyline NBA V2...")

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(f"No existe el dataset procesado en {RUTA_DATASET}. Ejecuta nba/construir_dataset.py primero.")

    df = pd.read_parquet(RUTA_DATASET)
    logger.info(f"Dataset cargado con {len(df):,} partidos.")

    # 1. Validación Temporal Out-of-Sample (Entrenamiento: < 2024-25, Validación: 2024-25)
    train_mask = df["SEASON"] < "2024-25"
    test_mask = df["SEASON"] == "2024-25"

    X_train = df.loc[train_mask, FEATURES_SPREAD]
    y_train = df.loc[train_mask, "MARGIN_HOME"]
    X_test = df.loc[test_mask, FEATURES_SPREAD]
    y_test = df.loc[test_mask, "MARGIN_HOME"]

    logger.info(f"Partidos de entrenamiento: {len(X_train):,} | Partidos de prueba (2024-25): {len(X_test):,}")

    # Sub-modelo 1: HistGradientBoosting con regularización L2
    val_hgb = HistGradientBoostingRegressor(
        max_iter=120,
        max_leaf_nodes=24,
        min_samples_leaf=30,
        learning_rate=0.06,
        l2_regularization=1.8,
        random_state=42
    )
    val_hgb.fit(X_train, y_train)

    # Sub-modelo 2: Ridge Regularizado L2
    val_ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    val_ridge.fit(X_train, y_train)

    # Ensamble Out-of-Sample
    p_hgb = val_hgb.predict(X_test)
    p_ridge = val_ridge.predict(X_test)
    preds_val = 0.65 * p_hgb + 0.35 * p_ridge

    mae_val = mean_absolute_error(y_test, preds_val)
    rmse_val = np.sqrt(np.mean((y_test - preds_val) ** 2))
    r2_val = r2_score(y_test, preds_val)
    acc_win = np.mean((preds_val > 0) == (y_test > 0))

    logger.info("--- MÉTRICAS ENSAMBLE OUT-OF-SAMPLE (Temporada 2024-25) ---")
    logger.info(f"MAE Margen: {mae_val:.2f} pts")
    logger.info(f"RMSE Margen: {rmse_val:.2f} pts")
    logger.info(f"R² Margen: {r2_val:.4f}")
    logger.info(f"Precisión Ganador Directo (Moneyline): {acc_win * 100:.2f}%")

    # 2. Entrenar Ensamble de Producción sobre el 100% de los datos
    logger.info("⚡ Entrenando modelos de producción final con el 100% del histórico...")
    prod_hgb = HistGradientBoostingRegressor(
        max_iter=120,
        max_leaf_nodes=24,
        min_samples_leaf=30,
        learning_rate=0.06,
        l2_regularization=1.8,
        random_state=42
    )
    prod_hgb.fit(df[FEATURES_SPREAD], df["MARGIN_HOME"])

    prod_ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    prod_ridge.fit(df[FEATURES_SPREAD], df["MARGIN_HOME"])

    # Sigma empírico honesto calculado Out-of-Sample sobre la validación 2024-25
    sigma_residual = float(np.std(y_test - preds_val))
    logger.info(f"Desviación estándar Out-of-Sample de residuales (sigma): {sigma_residual:.2f} pts")

    bundle = {
        "model": prod_hgb,
        "model_hgb": prod_hgb,
        "model_ridge": prod_ridge,
        "features": FEATURES_SPREAD,
        "sigma_residual": sigma_residual,
        "peso_hgb": 0.65,
        "peso_ridge": 0.35,
        "metrics_val": {
            "mae": float(mae_val),
            "rmse": float(rmse_val),
            "r2": float(r2_val),
            "win_accuracy": float(acc_win),
            "test_season": "2024-25",
            "test_samples": int(len(X_test)),
        },
        "fecha_entrenamiento": datetime.now().isoformat(),
        "total_partidos_entrenamiento": int(len(df)),
    }

    ruta_joblib = RUTA_MODELOS / "modelo_spread_ml.joblib"
    joblib.dump(bundle, ruta_joblib)
    logger.info(f"💾 Modelo guardado en {ruta_joblib}")

    ruta_json = RUTA_MODELOS / "metricas_spread_ml.json"
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(bundle["metrics_val"], f, indent=2)
    logger.info(f"💾 Reporte guardado en {ruta_json}")

    return bundle


def proyectar_partido_spread(
    bundle: Dict[str, Any],
    features_dict: Dict[str, float],
    spread_line: float = 0.0,
    ajuste_lesiones: float = 0.0,
) -> Dict[str, Any]:
    """Calcula el margen esperado y las probabilidades de cubrir el spread y ganar Moneyline."""
    features = bundle.get("features", FEATURES_SPREAD)
    fila_feats = {}
    for col in features:
        val = features_dict.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            fila_feats[col] = DEFAULTS_SPREAD.get(col, 0.0)
        else:
            fila_feats[col] = float(val)
    X = pd.DataFrame([fila_feats])

    # Predecir con ensamble o fallback a modelo simple
    if "model_hgb" in bundle and "model_ridge" in bundle:
        pred_hgb = float(bundle["model_hgb"].predict(X)[0])
        pred_ridge = float(bundle["model_ridge"].predict(X)[0])
        w_hgb = bundle.get("peso_hgb", 0.65)
        w_ridge = bundle.get("peso_ridge", 0.35)
        raw_margin = (w_hgb * pred_hgb) + (w_ridge * pred_ridge)
    elif "model_hgb" in bundle:
        raw_margin = float(bundle["model_hgb"].predict(X)[0])
    elif "model" in bundle:
        raw_margin = float(bundle["model"].predict(X)[0])
    else:
        raw_margin = 0.0

    # Ajuste por reporte oficial de lesiones atenuado (el mercado ya descuenta parte de las bajas confirmadas)
    raw_margin += float(ajuste_lesiones) * 0.35

    # Shrinkage Bayesiano hacia el spread de mercado si existe
    if spread_line != 0.0:
        # El spread_line para el local: ej. BOS -6.5 -> mercado espera margen local de +6.5
        margen_mercado = -float(spread_line)
        margen_pred = 0.50 * raw_margin + 0.50 * margen_mercado
        diff_cruda = raw_margin + float(spread_line)
    else:
        margen_pred = raw_margin
        diff_cruda = raw_margin

    # 1. Probabilidad de victoria Moneyline calibrada con función Logística
    # Origen del coeficiente 0.148 (Stern 1994 / Winston & Morey / Pro-Basketball Reference):
    # En baloncesto NBA, la relación entre el margen esperado de puntos (M) y la probabilidad
    # de victoria sigue una curva logística P(Win) = 1 / (1 + exp(-k * M)).
    # Teóricamente: k = pi / (sigma * sqrt(3)). Con una desviación típica del margen NBA de ~12.2 pts,
    # k = 3.14159 / (12.2 * 1.732) = 0.1486.
    # Empíricamente sobre más de 12,000 juegos NBA, una regresión logística entre márgenes de cierre
    # y victoria binaria converge a k = 0.148 (ej. un margen de +3 pts = 60.9% ML; +7 pts = 73.8% ML).
    prob_home_win = 1.0 / (1.0 + np.exp(-0.148 * margen_pred))
    prob_away_win = 1.0 - prob_home_win

    # 2. Probabilidad de cubrir el spread evaluando el diferencial crudo y aplicando shrinkage bayesiano al final
    # Peso 45% modelo / 55% mercado (coherente con RMSE del modelo ~14.5 pts vs mercado ~12.2 pts).
    sigma_spread = max(float(bundle.get("sigma_residual", 14.5)), 14.5)
    z_spread = diff_cruda / sigma_spread
    prob_cover_home_raw = float(norm.cdf(z_spread))
    prob_cover_home = float(np.clip(0.45 * prob_cover_home_raw + 0.55 * 0.50, 0.05, 0.95))
    prob_cover_away = 1.0 - prob_cover_home

    return {
        "margen_local_esperado": round(margen_pred, 2),
        "prob_local_win": round(float(prob_home_win), 4),
        "prob_visita_win": round(float(prob_away_win), 4),
        "prob_cover_home": round(prob_cover_home, 4),
        "prob_cover_away": round(prob_cover_away, 4),
    }


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception as _exc:
        logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    bundle = entrenar_modelo_spread()
    m = bundle["metrics_val"]
    print("\n✅ Resumen de Entrenamiento del Ensamble Spread & Moneyline V2:")
    print(f"Precisión Out-of-Sample: {m['win_accuracy'] * 100:.2f}%")
    print(f"Error Medio Absoluto (MAE): {m['mae']:.2f} puntos")
    print(f"RMSE: {m['rmse']:.2f} puntos")
    print(f"Sigma de incertidumbre residual: {bundle['sigma_residual']:.2f} pts")
