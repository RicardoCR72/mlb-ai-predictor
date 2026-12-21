"""Entrenamiento MLE del modelo Dixon-Coles (1997) por equipo con decaimiento temporal.

Para cada una de las 8 ligas estima:
- Fuerza de ataque alpha_i y debilidad defensiva beta_i por equipo (regularizadas L2)
- Intercepto base de goles mu_L y ventaja de localía gamma_L
- Parámetro de correlación en marcadores bajos rho_L (0-0, 1-0, 0-1, 1-1)
- Pesos temporales exponenciales w(t) = exp(-xi * dias_transcurridos)

Guarda el artefacto ligero `modelos_futbol/dixon_coles_8_ligas.json` (~40 KB).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from futbol.descargar_historico import RUTA_SALIDA as RUTA_HISTORICO, normalizar_nombre_equipo

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("futbol_dixon_coles")

RUTA_MODELO_DC = RAIZ / "modelos_futbol" / "dixon_coles_8_ligas.json"

# Alias explícitos ESPN -> football-data.co.uk (normalizados)
ALIAS_EQUIPOS_ESPN_A_FD: Dict[str, str] = {
    # Premier League
    "manchester city": "man city",
    "manchester united": "man united",
    "wolverhampton wanderers": "wolves",
    "nottingham forest": "nott m forest",
    "newcastle united": "newcastle",
    "tottenham hotspur": "tottenham",
    "west ham united": "west ham",
    "brighton hove albion": "brighton",
    "brighton and hove albion": "brighton",
    "leicester city": "leicester",
    "ipswich town": "ipswich",
    "leeds united": "leeds",
    "afc bournemouth": "bournemouth",
    "luton town": "luton",
    "sheffield united": "sheffield united",
    # LaLiga
    "atletico madrid": "ath madrid",
    "athletic bilbao": "ath bilbao",
    "athletic": "ath bilbao",
    "real betis": "betis",
    "celta vigo": "celta",
    "deportivo alaves": "alaves",
    "rayo vallecano": "vallecano",
    "real sociedad": "sociedad",
    "real valladolid": "valladolid",
    "espanyol": "espanol",
    "rcd espanyol": "espanol",
    "real mallorca": "mallorca",
    "cd leganes": "leganes",
    "real oviedo": "oviedo",
    # Serie A
    "internazionale": "inter",
    "inter milan": "inter",
    "ac milan": "milan",
    "hellas verona": "verona",
    "as roma": "roma",
    "ss lazio": "lazio",
    "ssc napoli": "napoli",
    # Bundesliga
    "bayern munich": "bayern munich",
    "bayer leverkusen": "leverkusen",
    "borussia dortmund": "dortmund",
    "borussia monchengladbach": "m gladbach",
    "eintracht frankfurt": "ein frankfurt",
    "rb leipzig": "rb leipzig",
    "vfb stuttgart": "stuttgart",
    "sc freiburg": "freiburg",
    "vfl wolfsburg": "wolfsburg",
    "tsg hoffenheim": "hoffenheim",
    "fsv mainz 05": "mainz",
    "mainz 05": "mainz",
    "fc augsburg": "augsburg",
    "werder bremen": "werder bremen",
    "fc heidenheim": "heidenheim",
    "fc st pauli": "st pauli",
    "vfl bochum": "bochum",
    "holstein kiel": "holstein kiel",
    "fc koln": "fc koln",
    "cologne": "fc koln",
    "hamburger sv": "hamburg",
    # Ligue 1
    "paris saint germain": "paris sg",
    "olympique marseille": "marseille",
    "olympique lyonnais": "lyon",
    "olympique lyon": "lyon",
    "as monaco": "monaco",
    "stade rennais": "rennes",
    "stade brestois": "brest",
    "stade reims": "reims",
    "rc lens": "lens",
    "rc strasbourg": "strasbourg",
    "losc lille": "lille",
    "ogc nice": "nice",
    "as saint etienne": "st etienne",
    "saint etienne": "st etienne",
    # Eredivisie
    "psv eindhoven": "psv eindhoven",
    "az alkmaar": "az alkmaar",
    "fc utrecht": "utrecht",
    "fc twente": "twente",
    "fc groningen": "groningen",
    "sparta rotterdam": "sparta rotterdam",
    "nec nijmegen": "nijmegen",
    "pec zwolle": "zwolle",
    "sc heerenveen": "heerenveen",
    "go ahead eagles": "go ahead eagles",
    "fortuna sittard": "for sittard",
    "heracles almelo": "heracles",
    "rkc waalwijk": "waalwijk",
    "nac breda": "nac breda",
    "almere city": "almere city",
    "willem ii": "willem ii",
    # Liga MX
    "america": "club america",
    "guadalajara": "guadalajara chivas",
    "chivas": "guadalajara chivas",
    "tigres uanl": "tigres uanl",
    "unam": "pumas unam",
    "pumas": "pumas unam",
    "atletico san luis": "atl san luis",
    "queretaro": "queretaro",
    "mazatlan": "mazatlan",
    "juarez": "juarez",
    "fc juarez": "juarez",
    "leon": "club leon",
    "tijuana": "club tijuana",
    # MLS
    "inter miami": "inter miami",
    "lafc": "los angeles",
    "la galaxy": "los angeles galaxy",
    "new york city": "new york city",
    "new york red bulls": "new york red bulls",
    "atlanta united": "atlanta utd",
    "minnesota united": "minnesota united",
    "dc united": "dc united",
    "st louis city": "st louis city",
    "sporting kansas city": "sporting kansas city",
    "seattle sounders": "seattle sounders",
    "portland timbers": "portland timbers",
    "columbus crew": "columbus crew",
    "philadelphia union": "philadelphia union",
    "orlando city": "orlando city",
    "charlotte": "charlotte",
    "nashville": "nashville",
    "cincinnati": "cincinnati",
    "houston dynamo": "houston dynamo",
    "san jose earthquakes": "san jose earthquakes",
    "vancouver whitecaps": "vancouver whitecaps",
    "cf montreal": "montreal",
    "toronto": "toronto",
    "new england revolution": "new england revolution",
    "chicago fire": "chicago fire",
    "colorado rapids": "colorado rapids",
    "real salt lake": "real salt lake",
    "austin": "austin",
    "san diego": "san diego",
}


def ajustar_dixon_coles_liga(
    df_liga: pd.DataFrame,
    xi: float = 0.0020,
    l2_reg: float = 0.08,
    fecha_referencia: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Ajusta Dixon-Coles MLE regularizado con decaimiento temporal exponencial para una liga."""
    df = df_liga.dropna(subset=["fecha", "local_norm", "visita_norm", "goles_local", "goles_visita"]).copy()
    if len(df) < 40:
        raise ValueError(f"Muestra insuficiente ({len(df)} partidos) para ajustar Dixon-Coles.")

    ref = pd.Timestamp(fecha_referencia) if fecha_referencia is not None else df["fecha"].max()
    df = df[df["fecha"] <= ref].copy()

    equipos = sorted(set(df["local_norm"]).union(set(df["visita_norm"])))
    n_eq = len(equipos)
    idx_map = {eq: i for i, eq in enumerate(equipos)}

    h_idx = df["local_norm"].map(idx_map).to_numpy(dtype=np.int32)
    a_idx = df["visita_norm"].map(idx_map).to_numpy(dtype=np.int32)
    y_h = df["goles_local"].to_numpy(dtype=np.float64)
    y_a = df["goles_visita"].to_numpy(dtype=np.float64)

    dias = np.maximum((ref - df["fecha"]).dt.days.to_numpy(dtype=np.float64), 0.0)
    pesos = np.exp(-xi * dias)

    # Constantes precomputadas del log-factorial para acelerar la verosimilitud
    log_fact_sum = gammaln(y_h + 1.0) + gammaln(y_a + 1.0)
    m00 = (y_h == 0) & (y_a == 0)
    m10 = (y_h == 1) & (y_a == 0)
    m01 = (y_h == 0) & (y_a == 1)
    m11 = (y_h == 1) & (y_a == 1)

    # Vector de parámetros: [mu, gamma, rho, alpha_0..alpha_{n-1}, beta_0..beta_{n-1}]
    x0 = np.zeros(3 + 2 * n_eq, dtype=np.float64)
    x0[0] = np.log(max(float(np.mean(y_a)), 0.5))
    x0[1] = np.log(max(float(np.mean(y_h)), 0.5)) - x0[0]
    x0[2] = -0.10

    bounds = [(-1.5, 1.5), (-0.5, 1.0), (-0.25, 0.25)] + [(-2.0, 2.0)] * (2 * n_eq)

    def nll(params: np.ndarray) -> float:
        mu = params[0]
        gamma = params[1]
        rho = params[2]
        alpha = params[3 : 3 + n_eq]
        beta = params[3 + n_eq :]

        lam_h = np.exp(np.clip(mu + gamma + alpha[h_idx] + beta[a_idx], -3.0, 2.5))
        lam_a = np.exp(np.clip(mu + alpha[a_idx] + beta[h_idx], -3.0, 2.5))

        # Log-verosimilitud Poisson independiente
        ll = (
            y_h * np.log(lam_h) - lam_h
            + y_a * np.log(lam_a) - lam_a
            - log_fact_sum
        )

        # Factor tau de Dixon-Coles en marcadores bajos
        tau = np.ones_like(lam_h)
        if np.any(m00):
            tau[m00] = 1.0 - lam_h[m00] * lam_a[m00] * rho
        if np.any(m10):
            tau[m10] = 1.0 + lam_a[m10] * rho
        if np.any(m01):
            tau[m01] = 1.0 + lam_h[m01] * rho
        if np.any(m11):
            tau[m11] = 1.0 - rho

        if np.any(tau <= 1e-6):
            return 1e12

        ll = ll + np.log(tau)
        # Regularización L2 + anclaje suave de media cero en alpha y beta
        pen = l2_reg * (np.sum(alpha * alpha) + np.sum(beta * beta)) + 2.0 * (np.mean(alpha) ** 2 + np.mean(beta) ** 2)
        return float(-np.sum(pesos * ll) + pen)

    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400, "ftol": 1e-9})
    p = res.x
    mu = float(p[0])
    gamma = float(p[1])
    rho = float(p[2])
    alpha = p[3 : 3 + n_eq]
    beta = p[3 + n_eq :]

    # Re-centrar exactamente alpha y beta ajustando mu para interpretabilidad limpia
    mean_a = float(np.mean(alpha))
    mean_b = float(np.mean(beta))
    alpha = alpha - mean_a
    beta = beta - mean_b
    mu = mu + mean_a + mean_b

    # Conteo de juegos y nombre canónico por equipo
    nombres_canon: Dict[str, str] = {}
    conteo: Dict[str, int] = {}
    for _, row in df.iterrows():
        ln, vn = row["local_norm"], row["visita_norm"]
        nombres_canon[ln] = str(row["equipo_local"])
        nombres_canon[vn] = str(row["equipo_visita"])
        conteo[ln] = conteo.get(ln, 0) + 1
        conteo[vn] = conteo.get(vn, 0) + 1

    equipos_dict: Dict[str, Dict[str, Any]] = {}
    for eq, i in idx_map.items():
        equipos_dict[eq] = {
            "nombre": nombres_canon.get(eq, eq),
            "ataque": round(float(alpha[i]), 5),
            "defensa": round(float(beta[i]), 5),
            "n_juegos": int(conteo.get(eq, 0)),
        }

    return {
        "mu": round(mu, 5),
        "home_adv": round(gamma, 5),
        "rho": round(rho, 5),
        "xi": float(xi),
        "l2_reg": float(l2_reg),
        "n_partidos": int(len(df)),
        "n_equipos": int(n_eq),
        "fecha_min": str(df["fecha"].min().date()),
        "fecha_max": str(df["fecha"].max().date()),
        "converged": bool(res.success),
        "equipos": equipos_dict,
    }


def resolver_equipo_en_modelo(nombre_espn: str, equipos_modelo: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Mapea un nombre de equipo ESPN/DraftKings a su clave entrenada en Dixon-Coles."""
    if not nombre_espn or not equipos_modelo:
        return None
    norm = normalizar_nombre_equipo(nombre_espn)
    if norm in equipos_modelo:
        return norm
    alias = ALIAS_EQUIPOS_ESPN_A_FD.get(norm)
    if alias and alias in equipos_modelo:
        return alias

    # Búsqueda por substring exacta o mayor solapamiento de tokens
    tokens_in = set(norm.split())
    mejor_k = None
    mejor_score = 0.0
    for k in equipos_modelo:
        if norm in k or k in norm:
            score = min(len(norm), len(k)) / max(len(norm), len(k), 1)
            if score > mejor_score and score >= 0.55:
                mejor_score = score
                mejor_k = k
        else:
            tokens_k = set(k.split())
            inter = len(tokens_in & tokens_k)
            if inter > 0:
                score = inter / max(len(tokens_in), len(tokens_k))
                if score > mejor_score and score >= 0.5:
                    mejor_score = score
                    mejor_k = k
    return mejor_k


def predecir_lambdas_dixon_coles(
    modelo_liga: Dict[str, Any],
    equipo_local: str,
    equipo_visita: str,
) -> Optional[Tuple[float, float, float, bool]]:
    """Retorna (lambda_home, lambda_away, rho, ambos_encontrados) desde el modelo entrenado."""
    equipos = modelo_liga.get("equipos", {})
    k_loc = resolver_equipo_en_modelo(equipo_local, equipos)
    k_vis = resolver_equipo_en_modelo(equipo_visita, equipos)
    if not k_loc or not k_vis:
        return None

    mu = float(modelo_liga["mu"])
    gamma = float(modelo_liga["home_adv"])
    rho = float(modelo_liga["rho"])
    a_loc = float(equipos[k_loc]["ataque"])
    d_loc = float(equipos[k_loc]["defensa"])
    a_vis = float(equipos[k_vis]["ataque"])
    d_vis = float(equipos[k_vis]["defensa"])

    lam_h = float(np.clip(np.exp(mu + gamma + a_loc + d_vis), 0.25, 4.8))
    lam_a = float(np.clip(np.exp(mu + a_vis + d_loc), 0.20, 4.5))
    return round(lam_h, 3), round(lam_a, 3), rho, True


def entrenar_todas_las_ligas(xi: float = 0.0020, l2_reg: float = 0.08) -> Dict[str, Any]:
    """Entrena el modelo Dixon-Coles MLE para todas las ligas disponibles y guarda el artefacto JSON."""
    if not RUTA_HISTORICO.exists():
        from futbol.descargar_historico import descargar_historico_8_ligas
        df_all = descargar_historico_8_ligas()
    else:
        df_all = pd.read_parquet(RUTA_HISTORICO)

    artefacto: Dict[str, Any] = {
        "version": "dixon_coles_mle_v3",
        "entrenado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "xi": xi,
        "l2_reg": l2_reg,
        "ligas": {},
    }

    for liga_cod, df_liga in df_all.groupby("liga_codigo"):
        res = ajustar_dixon_coles_liga(df_liga, xi=xi, l2_reg=l2_reg)
        artefacto["ligas"][str(liga_cod)] = res
        top_eq = sorted(
            res["equipos"].values(),
            key=lambda e: e["ataque"] - e["defensa"],
            reverse=True,
        )[:3]
        top_str = ", ".join(f"{e['nombre']} ({e['ataque']-e['defensa']:+.2f})" for e in top_eq)
        logger.info(
            f"  {liga_cod}: n={res['n_partidos']} | mu={res['mu']:.3f} | home_adv={res['home_adv']:+.3f} | "
            f"rho={res['rho']:+.3f} | Top3: {top_str}"
        )

    RUTA_MODELO_DC.parent.mkdir(parents=True, exist_ok=True)
    RUTA_MODELO_DC.write_text(json.dumps(artefacto, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Modelo Dixon-Coles MLE guardado en {RUTA_MODELO_DC}")
    return artefacto


if __name__ == "__main__":
    entrenar_todas_las_ligas()
