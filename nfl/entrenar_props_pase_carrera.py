"""Entrena modelos NFL para props de pase y carrera.

Division temporal:
* Entrenamiento y desarrollo: 2012-2023
* Seleccion: 2024
* Confirmacion: 2025
* Fuera de muestra: 2026

Para cada objetivo compara una variante base y otra con lesiones. La variante
con lesiones solo se selecciona si reduce MAE tanto en 2024 como en 2025.
Despues de seleccionar, el modelo de produccion se reajusta con 2012-2025.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
PROCESSED = RAIZ_PROYECTO / "data" / "nfl" / "processed"
DIRECTORIO_MODELOS = RAIZ_PROYECTO / "modelos_nfl" / "props"

RUTA_PASE = PROCESSED / "nfl_props_pase_features_2012_2026.parquet"
RUTA_CARRERA = PROCESSED / "nfl_props_carrera_features_2012_2026.parquet"
RUTA_PREDICCIONES = (
    DIRECTORIO_MODELOS / "predicciones_validacion_pase_carrera.csv"
)
RUTA_METADATA = DIRECTORIO_MODELOS / "metadata_props_pase_carrera.json"

TRAIN_SEASONS = list(range(2012, 2024))
SELECTION_SEASON = 2024
CONFIRMATION_SEASON = 2025
OOS_SEASON = 2026

FEATURES_CATEGORICAS = [
    "position",
    "team",
    "opponent_team",
    "roof",
    "surface",
]

FEATURES_COMUNES = [
    "player_games_before",
    "player_games_before_season",
    "is_home",
    "rest",
    "is_starting_qb",
    "temp",
    "wind",
    "spread_line",
    "total_line",
    "home_moneyline",
    "away_moneyline",
    "div_game",
]

METRICAS_PASE = [
    "passing_attempts",
    "passing_completions",
    "passing_yards",
    "passing_tds",
    "interceptions",
    "sacks",
    "passing_air_yards",
    "passing_yards_after_catch",
    "passing_first_downs",
    "passing_epa",
]

METRICAS_CARRERA = [
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_first_downs",
    "rushing_epa",
    "rushing_fumbles",
    "rushing_fumbles_lost",
]

OBJETIVOS = {
    "passing_yards": {
        "dataset": "pase",
        "archivo": "props_passing_yards.joblib",
        "baseline": "player_passing_yards_avg_5",
        "loss": "squared_error",
    },
    "passing_tds": {
        "dataset": "pase",
        "archivo": "props_passing_tds.joblib",
        "baseline": "player_passing_tds_avg_5",
        "loss": "poisson",
    },
    "rushing_yards": {
        "dataset": "carrera",
        "archivo": "props_rushing_yards.joblib",
        "baseline": "player_rushing_yards_avg_5",
        "loss": "absolute_error",
    },
    "rushing_tds": {
        "dataset": "carrera",
        "archivo": "props_rushing_tds.joblib",
        "baseline": "player_rushing_tds_avg_5",
        "loss": "poisson",
    },
}


def features_rolling(metricas):
    columnas = []
    for metrica in metricas:
        for ventana in [3, 5, 8]:
            columnas.append(f"player_{metrica}_avg_{ventana}")
        columnas.append(f"player_{metrica}_avg_season")
    return columnas


def features_contexto(metricas):
    columnas = []
    for metrica in metricas:
        for ventana in [3, 5, 8]:
            columnas.append(f"team_{metrica}_avg_{ventana}")
            columnas.append(f"opp_allowed_{metrica}_avg_{ventana}")
    return columnas


FEATURES_PASE_V2 = [
    "team_fav_margin",
    "team_implied_total",
    "opp_implied_total",
    "opp_allowed_ypa_3",
    "opp_allowed_ypa_5",
    "opp_allowed_ypa_8",
    "opp_allowed_pass_td_rate_3",
    "opp_allowed_pass_td_rate_5",
    "opp_allowed_pass_td_rate_8",
    "opp_sack_rate_3",
    "opp_sack_rate_5",
    "opp_sack_rate_8",
    "team_ypa_3",
    "team_ypa_5",
    "team_ypa_8",
    "pass_att_trend_3_vs_8",
    "player_air_yards_per_att_5",
    "player_yac_share_5",
    "expected_pass_yards_matchup",
    "script_x_attempts",
    "outdoor_wind_risk",
]


def agregar_features_pase_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas de script de partido, matchup aéreo y clima exterior para QBs.

    Se aplica de forma idéntica tanto en entrenamiento como en predicción semanal en vivo.
    """
    out = df.copy()
    is_home = pd.to_numeric(out.get("is_home", 0), errors="coerce").fillna(0.0)
    spread = pd.to_numeric(out.get("spread_line", 0.0), errors="coerce").fillna(0.0)
    total = pd.to_numeric(out.get("total_line", 44.0), errors="coerce").fillna(44.0)

    # spread_line > 0 = favorito local -> team_fav_margin < 0 = equipo underdog (lanza más)
    team_fav_margin = np.where(is_home == 1, spread, -spread)
    out["team_fav_margin"] = team_fav_margin
    out["team_implied_total"] = (total + team_fav_margin) / 2.0
    out["opp_implied_total"] = (total - team_fav_margin) / 2.0

    for w in (3, 5, 8):
        o_att = pd.to_numeric(out.get(f"opp_allowed_passing_attempts_avg_{w}", 33.0), errors="coerce").fillna(33.0).clip(lower=1.0)
        o_yds = pd.to_numeric(out.get(f"opp_allowed_passing_yards_avg_{w}", 220.0), errors="coerce").fillna(220.0)
        o_tds = pd.to_numeric(out.get(f"opp_allowed_passing_tds_avg_{w}", 1.4), errors="coerce").fillna(1.4)
        o_sck = pd.to_numeric(out.get(f"opp_allowed_sacks_avg_{w}", 2.3), errors="coerce").fillna(2.3)
        t_att = pd.to_numeric(out.get(f"team_passing_attempts_avg_{w}", 33.0), errors="coerce").fillna(33.0).clip(lower=1.0)
        t_yds = pd.to_numeric(out.get(f"team_passing_yards_avg_{w}", 220.0), errors="coerce").fillna(220.0)
        out[f"opp_allowed_ypa_{w}"] = (o_yds / o_att).clip(3.0, 12.0)
        out[f"opp_allowed_pass_td_rate_{w}"] = (o_tds / o_att).clip(0.0, 0.20)
        out[f"opp_sack_rate_{w}"] = (o_sck / (o_att + o_sck)).clip(0.0, 0.25)
        out[f"team_ypa_{w}"] = (t_yds / t_att).clip(3.0, 12.0)

    p_att3 = pd.to_numeric(out.get("player_passing_attempts_avg_3", 30.0), errors="coerce").fillna(30.0)
    p_att5 = pd.to_numeric(out.get("player_passing_attempts_avg_5", 30.0), errors="coerce").fillna(30.0).clip(lower=1.0)
    p_att8 = pd.to_numeric(out.get("player_passing_attempts_avg_8", 30.0), errors="coerce").fillna(30.0)
    p_ypa5 = pd.to_numeric(out.get("player_passing_yards_per_attempt_5", 7.0), errors="coerce").fillna(7.0).clip(3.0, 12.0)
    p_air5 = pd.to_numeric(out.get("player_passing_air_yards_avg_5", 200.0), errors="coerce").fillna(200.0)
    p_yac5 = pd.to_numeric(out.get("player_passing_yards_after_catch_avg_5", 100.0), errors="coerce").fillna(100.0)
    p_yds5 = pd.to_numeric(out.get("player_passing_yards_avg_5", 210.0), errors="coerce").fillna(210.0).clip(lower=1.0)

    out["pass_att_trend_3_vs_8"] = p_att3 - p_att8
    out["player_air_yards_per_att_5"] = (p_air5 / p_att5).clip(0.0, 20.0)
    out["player_yac_share_5"] = (p_yac5 / p_yds5).clip(0.0, 1.0)
    out["expected_pass_yards_matchup"] = p_att5 * ((p_ypa5 + out["opp_allowed_ypa_5"]) / 2.0)
    out["script_x_attempts"] = (-out["team_fav_margin"]) * p_att5

    roof_up = out.get("roof", pd.Series("", index=out.index)).astype(str).str.lower()
    es_exterior = roof_up.isin(["outdoors", "open", ""]).astype(float)
    wind = pd.to_numeric(out.get("wind", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    out["outdoor_wind_risk"] = es_exterior * np.maximum(wind - 10.0, 0.0)
    return out


FEATURES_PASE = list(dict.fromkeys(
    FEATURES_COMUNES
    + features_rolling(METRICAS_PASE)
    + features_contexto(METRICAS_PASE[:6])
    + [
        "player_passing_yards_std_5",
        "player_passing_yards_std_8",
        "player_completion_rate_5",
        "player_passing_yards_per_attempt_5",
        "player_passing_td_rate_5",
        "player_interception_rate_5",
    ]
    + FEATURES_PASE_V2
))

FEATURES_CARRERA_V2 = [
    "team_fav_margin",
    "team_implied_total",
    "opp_implied_total",
    "player_carry_share_3",
    "player_carry_share_5",
    "player_carry_share_8",
    "team_ypc_3",
    "team_ypc_5",
    "team_ypc_8",
    "opp_allowed_ypc_3",
    "opp_allowed_ypc_5",
    "opp_allowed_ypc_8",
    "carry_trend_3_vs_8",
    "carry_trend_3_vs_season",
    "expected_rush_yards_decomp",
    "expected_rush_yards_matchup",
    "script_x_carry_share",
    "es_qb",
    "es_rb",
]


def agregar_features_carrera_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas de volumen (carry share), script de partido y matchup terrestre.

    Se aplica de forma idéntica tanto en entrenamiento como en predicción semanal en vivo.
    """
    out = df.copy()
    is_home = pd.to_numeric(out.get("is_home", 0), errors="coerce").fillna(0.0)
    spread = pd.to_numeric(out.get("spread_line", 0.0), errors="coerce").fillna(0.0)
    total = pd.to_numeric(out.get("total_line", 44.0), errors="coerce").fillna(44.0)

    # En nflverse spread_line > 0 significa favorito el local -> team_fav_margin > 0 = equipo favorito
    team_fav_margin = np.where(is_home == 1, spread, -spread)
    out["team_fav_margin"] = team_fav_margin
    out["team_implied_total"] = (total + team_fav_margin) / 2.0
    out["opp_implied_total"] = (total - team_fav_margin) / 2.0

    for w in (3, 5, 8):
        p_car = pd.to_numeric(out.get(f"player_carries_avg_{w}", 0.0), errors="coerce").fillna(0.0)
        t_car = pd.to_numeric(out.get(f"team_carries_avg_{w}", 25.0), errors="coerce").fillna(25.0).clip(lower=1.0)
        o_car = pd.to_numeric(out.get(f"opp_allowed_carries_avg_{w}", 25.0), errors="coerce").fillna(25.0).clip(lower=1.0)
        t_yds = pd.to_numeric(out.get(f"team_rushing_yards_avg_{w}", 100.0), errors="coerce").fillna(100.0)
        o_yds = pd.to_numeric(out.get(f"opp_allowed_rushing_yards_avg_{w}", 100.0), errors="coerce").fillna(100.0)
        out[f"player_carry_share_{w}"] = (p_car / t_car).clip(0.0, 1.0)
        out[f"team_ypc_{w}"] = (t_yds / t_car).clip(0.0, 10.0)
        out[f"opp_allowed_ypc_{w}"] = (o_yds / o_car).clip(0.0, 10.0)

    ypc_5 = pd.to_numeric(out.get("player_rushing_yards_per_carry_5", 4.0), errors="coerce").fillna(4.0).clip(0.0, 12.0)
    car_3 = pd.to_numeric(out.get("player_carries_avg_3", 0.0), errors="coerce").fillna(0.0)
    car_5 = pd.to_numeric(out.get("player_carries_avg_5", 0.0), errors="coerce").fillna(0.0)
    car_8 = pd.to_numeric(out.get("player_carries_avg_8", 0.0), errors="coerce").fillna(0.0)
    car_sea = pd.to_numeric(out.get("player_carries_avg_season", car_5), errors="coerce").fillna(car_5)

    out["carry_trend_3_vs_8"] = car_3 - car_8
    out["carry_trend_3_vs_season"] = car_3 - car_sea
    out["expected_rush_yards_decomp"] = car_5 * ypc_5
    opp_car_5 = pd.to_numeric(out.get("opp_allowed_carries_avg_5", 25.0), errors="coerce").fillna(25.0)
    out["expected_rush_yards_matchup"] = (
        out["player_carry_share_5"] * opp_car_5 * ((ypc_5 + out["opp_allowed_ypc_5"]) / 2.0)
    )
    out["script_x_carry_share"] = out["team_fav_margin"] * out["player_carry_share_5"]
    pos_up = out.get("position", pd.Series("", index=out.index)).astype(str).str.upper()
    out["es_qb"] = (pos_up == "QB").astype(int)
    out["es_rb"] = (pos_up == "RB").astype(int)
    return out


def estrato_rushing_yards(position: object, prediccion: float) -> str:
    """Devuelve el estrato heterocedástico (posición + rango de proyección) para calibrar probabilidades."""
    pos_up = str(position or "").strip().upper()
    pred_val = float(prediccion or 0.0)
    if pos_up == "RB":
        if pred_val < 25.0:
            return "RB_0_25"
        if pred_val < 50.0:
            return "RB_25_50"
        return "RB_50_PLUS"
    return "QB_0_25" if pred_val < 25.0 else "QB_25_PLUS"


FEATURES_CARRERA = list(dict.fromkeys(
    FEATURES_COMUNES
    + features_rolling(METRICAS_CARRERA)
    + features_contexto(METRICAS_CARRERA[:4])
    + [
        "player_rushing_yards_std_5",
        "player_rushing_yards_std_8",
        "player_rushing_yards_per_carry_5",
        "player_rushing_td_rate_5",
    ]
    + FEATURES_CARRERA_V2
))

FEATURES_LESIONES = [
    "player_injury_score",
    "team_qb_injury_score",
    "team_qb_injury_count",
    "team_skill_injury_score",
    "team_skill_injury_count",
    "team_ol_injury_score",
    "team_ol_injury_count",
    "team_defense_injury_score",
    "team_defense_injury_count",
    "opp_qb_injury_score",
    "opp_qb_injury_count",
    "opp_skill_injury_score",
    "opp_skill_injury_count",
    "opp_ol_injury_score",
    "opp_ol_injury_count",
    "opp_defense_injury_score",
    "opp_defense_injury_count",
]


def cargar_datasets():
    for ruta in [RUTA_PASE, RUTA_CARRERA]:
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontro: {ruta}")

    pase = pd.read_parquet(RUTA_PASE)
    carrera = pd.read_parquet(RUTA_CARRERA)
    for df in [pase, carrera]:
        df["gameday"] = pd.to_datetime(df["gameday"], errors="coerce")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

    pase = pase[
        (pase["player_games_before"] >= 3)
        & (pase["player_passing_attempts_avg_5"] >= 10.0)
    ].copy()
    pase = agregar_features_pase_v2(pase)
    carrera = carrera[
        (carrera["player_games_before"] >= 3)
        & (carrera["player_carries_avg_5"] >= 2.0)
    ].copy()
    carrera = agregar_features_carrera_v2(carrera)

    orden = ["season", "week", "gameday", "game_id", "player_id"]
    return {
        "pase": pase.sort_values(orden).reset_index(drop=True),
        "carrera": carrera.sort_values(orden).reset_index(drop=True),
    }


def validar_columnas(df, features, objetivos):
    requeridas = set(features + FEATURES_LESIONES + FEATURES_CATEGORICAS + objetivos)
    faltantes = sorted(requeridas - set(df.columns))
    if faltantes:
        raise KeyError("Faltan columnas: " + ", ".join(faltantes))


def construir_pipeline(features_numericas, loss):
    preprocesador = ColumnTransformer(
        transformers=[
            (
                "numericas",
                SimpleImputer(strategy="median", add_indicator=True),
                features_numericas,
            ),
            (
                "categoricas",
                Pipeline(
                    steps=[
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                FEATURES_CATEGORICAS,
            ),
        ],
        remainder="drop",
    )

    if loss == "absolute_error":
        parametros = {
            "learning_rate": 0.03,
            "max_iter": 400,
            "max_leaf_nodes": 20,
            "min_samples_leaf": 50,
            "l2_regularization": 5.0,
            "early_stopping": False,
            "random_state": 42,
        }
    else:
        parametros = {
            "learning_rate": 0.03,
            "max_iter": 350,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 50 if loss == "squared_error" else 60,
            "l2_regularization": 6.0,
            "early_stopping": False,
            "random_state": 42,
        }
    modelo = HistGradientBoostingRegressor(loss=loss, **parametros)
    return Pipeline(
        steps=[
            ("preprocesamiento", preprocesador),
            ("modelo", modelo),
        ]
    )


def dividir(df):
    train = df[df["season"].isin(TRAIN_SEASONS)].copy()
    seleccion = df[df["season"] == SELECTION_SEASON].copy()
    confirmacion = df[df["season"] == CONFIRMATION_SEASON].copy()
    oos = df[df["season"] == OOS_SEASON].copy()
    return train, seleccion, confirmacion, oos


def evaluar(conjunto, predicciones, objetivo, variante, baseline_columna):
    columnas = [
        "game_id", "season", "week", "gameday", "player_id",
        "player_name", "position", "team", "opponent_team", objetivo,
    ]
    detalle = conjunto[columnas].copy()
    detalle["objetivo"] = objetivo
    detalle["variante"] = variante
    detalle["prediccion"] = np.maximum(predicciones, 0.0)
    detalle["baseline"] = conjunto[baseline_columna].to_numpy()
    detalle["error"] = detalle["prediccion"] - detalle[objetivo]
    detalle["error_absoluto"] = detalle["error"].abs()

    resultado = {
        "objetivo": objetivo,
        "variante": variante,
        "temporada": int(conjunto["season"].iloc[0]),
        "filas": int(len(conjunto)),
        "mae": float(mean_absolute_error(
            detalle[objetivo], detalle["prediccion"]
        )),
        "rmse": float(np.sqrt(mean_squared_error(
            detalle[objetivo], detalle["prediccion"]
        ))),
        "bias": float(detalle["error"].mean()),
        "mae_baseline": float(mean_absolute_error(
            detalle[objetivo], detalle["baseline"]
        )),
        "media_real": float(detalle[objetivo].mean()),
        "media_predicha": float(detalle["prediccion"].mean()),
    }
    return resultado, detalle


def imprimir_resultado(resultado):
    print("-" * 76)
    print(
        f"{resultado['objetivo']} | {resultado['variante']} | "
        f"Temporada {resultado['temporada']}"
    )
    print("-" * 76)
    print(f"Filas: {resultado['filas']:,}")
    print(f"MAE modelo: {resultado['mae']:.4f}")
    print(f"MAE baseline rolling-5: {resultado['mae_baseline']:.4f}")
    print(f"RMSE: {resultado['rmse']:.4f}")
    print(f"Bias: {resultado['bias']:+.4f}")
    print(f"Media real: {resultado['media_real']:.4f}")
    print(f"Media predicha: {resultado['media_predicha']:.4f}")


def entrenar_variante(
    train,
    evaluaciones,
    objetivo,
    variante,
    features,
    configuracion,
):
    columnas = list(dict.fromkeys(features + FEATURES_CATEGORICAS))
    pipeline = construir_pipeline(features, configuracion["loss"])
    pipeline.fit(train[columnas], train[objetivo])

    resultados = []
    detalles = []
    for conjunto in evaluaciones:
        if conjunto.empty:
            continue
        predicciones = pipeline.predict(conjunto[columnas])
        resultado, detalle = evaluar(
            conjunto,
            predicciones,
            objetivo,
            variante,
            configuracion["baseline"],
        )
        imprimir_resultado(resultado)
        resultados.append(resultado)
        detalles.append(detalle)
    return pipeline, resultados, detalles


def resultado_temporada(resultados, temporada):
    return next(r for r in resultados if r["temporada"] == temporada)


def seleccionar_variante(control, lesiones):
    control_2024 = resultado_temporada(control, 2024)["mae"]
    lesiones_2024 = resultado_temporada(lesiones, 2024)["mae"]
    control_2025 = resultado_temporada(control, 2025)["mae"]
    lesiones_2025 = resultado_temporada(lesiones, 2025)["mae"]
    mejora_2024 = lesiones_2024 < control_2024
    mejora_2025 = lesiones_2025 < control_2025
    return "lesiones" if mejora_2024 and mejora_2025 else "control"


def resumen_division(nombre, df):
    train, seleccion, confirmacion, oos = dividir(df)
    print(f"\nDivision temporal {nombre}:")
    print(f"Train 2012-2023: {len(train):,}")
    print(f"Seleccion 2024: {len(seleccion):,}")
    print(f"Confirmacion 2025: {len(confirmacion):,}")
    print(f"OOS 2026: {len(oos):,}")


def main():
    print("Cargando datasets de pase y carrera...")
    datasets = cargar_datasets()
    resumen_division("pase", datasets["pase"])
    resumen_division("carrera", datasets["carrera"])

    validar_columnas(
        datasets["pase"],
        FEATURES_PASE,
        ["passing_yards", "passing_tds"],
    )
    validar_columnas(
        datasets["carrera"],
        FEATURES_CARRERA,
        ["rushing_yards", "rushing_tds"],
    )

    DIRECTORIO_MODELOS.mkdir(parents=True, exist_ok=True)
    todos_resultados = []
    todos_detalles = []
    metadata = {
        "train_seasons": TRAIN_SEASONS,
        "selection_season": SELECTION_SEASON,
        "confirmation_season": CONFIRMATION_SEASON,
        "oos_season": OOS_SEASON,
        "objetivos": {},
    }

    for objetivo, configuracion in OBJETIVOS.items():
        print("\n" + "=" * 76)
        print(f"OBJETIVO: {objetivo}")
        print("=" * 76)

        df = datasets[configuracion["dataset"]]
        features_base = (
            FEATURES_PASE
            if configuracion["dataset"] == "pase"
            else FEATURES_CARRERA
        )
        features_lesiones = list(dict.fromkeys(features_base + FEATURES_LESIONES))
        train, seleccion, confirmacion, oos = dividir(df)
        evaluaciones = [seleccion, confirmacion, oos]

        _, resultados_control, detalles_control = entrenar_variante(
            train,
            evaluaciones,
            objetivo,
            "control",
            features_base,
            configuracion,
        )
        _, resultados_lesiones, detalles_lesiones = entrenar_variante(
            train,
            evaluaciones,
            objetivo,
            "lesiones",
            features_lesiones,
            configuracion,
        )

        seleccionada = seleccionar_variante(
            resultados_control, resultados_lesiones
        )
        print("\nComparacion lesiones vs control:")
        for temporada in [2024, 2025, 2026]:
            rc = resultado_temporada(resultados_control, temporada)
            rl = resultado_temporada(resultados_lesiones, temporada)
            print(
                f"{temporada}: control {rc['mae']:.4f} | "
                f"lesiones {rl['mae']:.4f} | "
                f"cambio {rl['mae'] - rc['mae']:+.4f}"
            )
        print(f"Modelo seleccionado: {seleccionada}")

        features_produccion = (
            features_lesiones if seleccionada == "lesiones" else features_base
        )
        columnas_produccion = list(dict.fromkeys(
            features_produccion + FEATURES_CATEGORICAS
        ))
        desarrollo_completo = df[df["season"].between(2012, 2025)].copy()
        modelo_produccion = construir_pipeline(
            features_produccion, configuracion["loss"]
        )
        modelo_produccion.fit(
            desarrollo_completo[columnas_produccion],
            desarrollo_completo[objetivo],
        )
        ruta_modelo = DIRECTORIO_MODELOS / configuracion["archivo"]
        joblib.dump(modelo_produccion, ruta_modelo)
        print(f"Modelo de produccion guardado en: {ruta_modelo}")

        todos_resultados.extend(resultados_control + resultados_lesiones)
        todos_detalles.extend(detalles_control + detalles_lesiones)
        metadata["objetivos"][objetivo] = {
            "dataset": configuracion["dataset"],
            "archivo": configuracion["archivo"],
            "loss": configuracion["loss"],
            "baseline": configuracion["baseline"],
            "variante_seleccionada": seleccionada,
            "features_numericas": features_produccion,
            "features_categoricas": FEATURES_CATEGORICAS,
            "n_train_produccion": int(len(desarrollo_completo)),
            "resultados": resultados_control + resultados_lesiones,
        }

    pd.concat(todos_detalles, ignore_index=True).to_csv(
        RUTA_PREDICCIONES, index=False
    )
    metadata["resumen_resultados"] = todos_resultados
    RUTA_METADATA.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("ARCHIVOS GENERADOS")
    print("=" * 76)
    for configuracion in OBJETIVOS.values():
        print(DIRECTORIO_MODELOS / configuracion["archivo"])
    print(RUTA_PREDICCIONES)
    print(RUTA_METADATA)
    print("\nEntrenamiento terminado correctamente.")


if __name__ == "__main__":
    main()
