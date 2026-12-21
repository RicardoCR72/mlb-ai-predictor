"""Descargador y normalizador de resultados históricos reales para las 8 ligas de Fútbol.

Fuente: football-data.co.uk (gratuita, incluye resultados oficiales y cuotas de cierre Pinnacle/Mercado):
- 6 ligas europeas (mmz4281): eng.1 (E0), esp.1 (SP1), ita.1 (I1), ger.1 (D1), fra.1 (F1), ned.1 (N1)
- 2 ligas americanas (new/): mex.1 (MEX), usa.1 (USA)

Genera `data/futbol/historico_8_ligas.parquet` listo para entrenar Dixon-Coles por equipo y
validar Out-of-Sample contra cuotas reales de cierre.
"""
from __future__ import annotations

import io
import logging
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("futbol_historico")

RAIZ = Path(__file__).resolve().parents[1]
RUTA_SALIDA = RAIZ / "data" / "futbol" / "historico_8_ligas.parquet"

LIGAS_EUROPA_FD: Dict[str, str] = {
    "eng.1": "E0",
    "esp.1": "SP1",
    "ita.1": "I1",
    "ger.1": "D1",
    "fra.1": "F1",
    "ned.1": "N1",
}

LIGAS_EXTRA_FD: Dict[str, str] = {
    "mex.1": "MEX",
    "usa.1": "USA",
}

TEMPORADAS_EUROPA: List[str] = ["2324", "2425", "2526", "2627"]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OverdogQuant/3.0)"}


def normalizar_nombre_equipo(nombre: str) -> str:
    """Normaliza nombres de equipo para hacer match robusto entre football-data.co.uk y ESPN."""
    s = str(nombre or "").strip()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("utf-8").lower()
    # Quitar prefijos/sufijos comunes de clubes
    s = re.sub(r"\b(fc|cf|sc|ac|as|cd|ud|sd|rc|rcd|afc|club|deportivo|atletico de|real club)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _parsear_fecha_fd(serie: pd.Series) -> pd.Series:
    """Parsea fechas de football-data.co.uk (dd/mm/yyyy o dd/mm/yy)."""
    dt = pd.to_datetime(serie, format="%d/%m/%Y", errors="coerce")
    mask_na = dt.isna()
    if mask_na.any():
        dt2 = pd.to_datetime(serie[mask_na], format="%d/%m/%y", errors="coerce")
        dt.loc[mask_na] = dt2
    mask_na = dt.isna()
    if mask_na.any():
        dt.loc[mask_na] = pd.to_datetime(serie[mask_na], dayfirst=True, errors="coerce")
    return dt


def _primera_columna_numerica(df: pd.DataFrame, candidatas: List[str]) -> pd.Series:
    """Combina en orden de prioridad las columnas de cuotas disponibles (Pinnacle cierre > apertura > promedio)."""
    res = pd.Series(np.nan, index=df.index, dtype=float)
    for col in candidatas:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            res = res.fillna(vals)
    return res


def _descargar_csv(url: str) -> Optional[pd.DataFrame]:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        if resp.status_code != 200 or len(resp.text) < 80:
            return None
        text = resp.content.decode("utf-8-sig", errors="replace")
        return pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    except Exception as exc:
        logger.debug(f"No se pudo descargar {url}: {exc}")
        return None


def descargar_historico_8_ligas(fecha_minima: str = "2023-07-01") -> pd.DataFrame:
    """Descarga y consolida resultados reales de las 8 ligas desde football-data.co.uk."""
    bloques: List[pd.DataFrame] = []

    # 1. Ligas europeas (mmz4281/<temp>/<div_code>.csv)
    for liga_cod, div_code in LIGAS_EUROPA_FD.items():
        n_liga = 0
        for temp in TEMPORADAS_EUROPA:
            url = f"https://www.football-data.co.uk/mmz4281/{temp}/{div_code}.csv"
            raw = _descargar_csv(url)
            if raw is None or raw.empty:
                continue
            if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(raw.columns):
                continue

            df = pd.DataFrame({
                "liga_codigo": liga_cod,
                "temporada": f"20{temp[:2]}-20{temp[2:]}",
                "fecha": _parsear_fecha_fd(raw["Date"]),
                "equipo_local": raw["HomeTeam"].astype(str).str.strip(),
                "equipo_visita": raw["AwayTeam"].astype(str).str.strip(),
                "goles_local": pd.to_numeric(raw["FTHG"], errors="coerce"),
                "goles_visita": pd.to_numeric(raw["FTAG"], errors="coerce"),
                "tiros_local": pd.to_numeric(raw["HS"], errors="coerce") if "HS" in raw.columns else np.nan,
                "tiros_visita": pd.to_numeric(raw["AS"], errors="coerce") if "AS" in raw.columns else np.nan,
                "tiros_puerta_local": pd.to_numeric(raw["HST"], errors="coerce") if "HST" in raw.columns else np.nan,
                "tiros_puerta_visita": pd.to_numeric(raw["AST"], errors="coerce") if "AST" in raw.columns else np.nan,
                "corners_local": pd.to_numeric(raw["HC"], errors="coerce") if "HC" in raw.columns else np.nan,
                "corners_visita": pd.to_numeric(raw["AC"], errors="coerce") if "AC" in raw.columns else np.nan,
                # Cuotas de apertura (para simular captura temprana antes del cierre)
                "cuota_ap_local": _primera_columna_numerica(raw, ["B365H", "PSH", "AvgH"]),
                "cuota_ap_empate": _primera_columna_numerica(raw, ["B365D", "PSD", "AvgD"]),
                "cuota_ap_visita": _primera_columna_numerica(raw, ["B365A", "PSA", "AvgA"]),
                "cuota_ap_over25": _primera_columna_numerica(raw, ["B365>2.5", "P>2.5", "Avg>2.5"]),
                "cuota_ap_under25": _primera_columna_numerica(raw, ["B365<2.5", "P<2.5", "Avg<2.5"]),
                # Cuotas de cierre (benchmark eficiente Pinnacle/Mercado)
                "cuota_local": _primera_columna_numerica(raw, ["PSCH", "PSH", "AvgCH", "AvgH", "B365CH", "B365H"]),
                "cuota_empate": _primera_columna_numerica(raw, ["PSCD", "PSD", "AvgCD", "AvgD", "B365CD", "B365D"]),
                "cuota_visita": _primera_columna_numerica(raw, ["PSCA", "PSA", "AvgCA", "AvgA", "B365CA", "B365A"]),
                "cuota_over25": _primera_columna_numerica(raw, ["PC>2.5", "P>2.5", "AvgC>2.5", "Avg>2.5", "B365C>2.5", "B365>2.5"]),
                "cuota_under25": _primera_columna_numerica(raw, ["PC<2.5", "P<2.5", "AvgC<2.5", "Avg<2.5", "B365C<2.5", "B365<2.5"]),
            })
            df = df.dropna(subset=["fecha", "goles_local", "goles_visita"])
            if not df.empty:
                bloques.append(df)
                n_liga += len(df)
        logger.info(f"  {liga_cod} ({div_code}): {n_liga:,} partidos descargados")

    # 2. Ligas americanas (new/MEX.csv, new/USA.csv)
    for liga_cod, code in LIGAS_EXTRA_FD.items():
        url = f"https://www.football-data.co.uk/new/{code}.csv"
        raw = _descargar_csv(url)
        if raw is None or raw.empty:
            logger.warning(f"  {liga_cod} ({code}): sin datos")
            continue
        if not {"Date", "Home", "Away", "HG", "AG"}.issubset(raw.columns):
            continue

        df = pd.DataFrame({
            "liga_codigo": liga_cod,
            "temporada": raw["Season"].astype(str).str.strip() if "Season" in raw.columns else "N/D",
            "fecha": _parsear_fecha_fd(raw["Date"]),
            "equipo_local": raw["Home"].astype(str).str.strip(),
            "equipo_visita": raw["Away"].astype(str).str.strip(),
            "goles_local": pd.to_numeric(raw["HG"], errors="coerce"),
            "goles_visita": pd.to_numeric(raw["AG"], errors="coerce"),
            "cuota_local": _primera_columna_numerica(raw, ["PSCH", "AvgCH", "B365CH", "MaxCH"]),
            "cuota_empate": _primera_columna_numerica(raw, ["PSCD", "AvgCD", "B365CD", "MaxCD"]),
            "cuota_visita": _primera_columna_numerica(raw, ["PSCA", "AvgCA", "B365CA", "MaxCA"]),
            "cuota_over25": np.nan,
            "cuota_under25": np.nan,
        })
        df = df.dropna(subset=["fecha", "goles_local", "goles_visita"])
        df = df[df["fecha"] >= pd.Timestamp(fecha_minima)]
        if not df.empty:
            bloques.append(df)
            logger.info(f"  {liga_cod} ({code}): {len(df):,} partidos descargados (>= {fecha_minima})")

    if not bloques:
        raise RuntimeError("No se pudieron descargar partidos históricos de ninguna liga.")

    completo = pd.concat(bloques, ignore_index=True)
    completo = completo[completo["fecha"] >= pd.Timestamp(fecha_minima)].copy()
    completo["goles_local"] = completo["goles_local"].astype(int)
    completo["goles_visita"] = completo["goles_visita"].astype(int)
    completo["local_norm"] = completo["equipo_local"].map(normalizar_nombre_equipo)
    completo["visita_norm"] = completo["equipo_visita"].map(normalizar_nombre_equipo)
    completo = (
        completo.sort_values(["liga_codigo", "fecha", "equipo_local"])
        .drop_duplicates(subset=["liga_codigo", "fecha", "local_norm", "visita_norm"], keep="last")
        .reset_index(drop=True)
    )

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    completo.to_parquet(RUTA_SALIDA, index=False)
    logger.info(f"Histórico consolidado guardado en {RUTA_SALIDA}: {len(completo):,} partidos ({completo['fecha'].min().date()} -> {completo['fecha'].max().date()})")
    return completo


if __name__ == "__main__":
    descargar_historico_8_ligas()
