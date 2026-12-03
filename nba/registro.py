"""Módulo de persistencia en base de datos y auditoría de rendimiento para la NBA.

1. Guarda predicciones y líneas en MySQL (nba_registro_picks) y respaldo local en Parquet/CSV.
2. Liquida automáticamente los resultados (GANADA, PERDIDA, PUSH) cuando concluyen los partidos.
3. Calcula métricas oficiales de rendimiento: Acierto (%), Unidades (+/- u) y ROI (%).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from core.constants import ZONA_CDMX

RUTA_PROCESSED = RAIZ / "data" / "nba" / "processed"
RUTA_HISTORIAL_PARQUET = RUTA_PROCESSED / "historial_picks_nba.parquet"
RUTA_HISTORIAL_CSV = RUTA_PROCESSED / "historial_picks_nba.csv"
RUTA_DATASET_PARTIDOS = RUTA_PROCESSED / "dataset_partidos_nba.parquet"

logger = logging.getLogger(__name__)


def obtener_conexion_mysql(timeout: int = 2):
    """Crea una conexión rápida a MySQL con timeout corto para no congelar la app si está offline."""
    try:
        from core.infrastructure.database import get_db_credentials
        import mysql.connector
        creds = get_db_credentials()
        creds["connection_timeout"] = timeout
        conn = mysql.connector.connect(**creds)
        return conn
    except Exception:
        return None

DDL_NBA_PICKS = """
CREATE TABLE IF NOT EXISTS nba_registro_picks (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    id_juego VARCHAR(64) NOT NULL,
    fecha DATE NOT NULL,
    hora_cdmx VARCHAR(16) NOT NULL,
    equipo_local VARCHAR(64) NOT NULL,
    equipo_visitante VARCHAR(64) NOT NULL,
    mercado VARCHAR(32) NOT NULL,
    seleccion VARCHAR(64) NOT NULL,
    linea DOUBLE DEFAULT NULL,
    cuota DOUBLE NOT NULL,
    probabilidad DOUBLE NOT NULL,
    edge DOUBLE NOT NULL,
    confianza VARCHAR(16) NOT NULL,
    marcador_local INT DEFAULT NULL,
    marcador_visitante INT DEFAULT NULL,
    resultado VARCHAR(16) DEFAULT 'PENDIENTE',
    unidades_ganadas DOUBLE DEFAULT NULL,
    actualizado_en DATETIME NOT NULL,
    UNIQUE KEY uq_nba_pick (id_juego, mercado)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


def preparar_tablas_nba(conn) -> bool:
    """Crea la tabla nba_registro_picks si no existe en MySQL."""
    try:
        cursor = conn.cursor()
        cursor.execute(DDL_NBA_PICKS)
        conn.commit()
        cursor.close()
        return True
    except Exception as err:
        logger.warning(f"No se pudo crear/verificar tabla en MySQL: {err}")
        return False


def es_liquidacion_valida(row: Any) -> bool:
    """Verifica si un pick está liquidado de forma válida con un marcador final de baloncesto real.
    Descarta marcadores 0-0, parciales de cuartos (<100 pts) o Moneyline PUSH (imposibles en la NBA).
    """
    if isinstance(row, pd.Series):
        res = row.get("resultado")
        ml = row.get("marcador_local")
        mv = row.get("marcador_visitante")
        mercado = str(row.get("mercado", ""))
    elif isinstance(row, dict):
        res = row.get("resultado")
        ml = row.get("marcador_local")
        mv = row.get("marcador_visita") if row.get("marcador_visita") is not None else row.get("marcador_visitante")
        mercado = str(row.get("mercado", ""))
    else:
        return False

    if res not in ["GANADA", "PERDIDA", "PUSH"]:
        return False
    if pd.isna(ml) or pd.isna(mv) or ml is None or mv is None:
        return False

    try:
        ml_i = int(ml)
        mv_i = int(mv)
        if ml_i <= 0 or mv_i <= 0 or (ml_i + mv_i) < 100:
            return False
        if "Moneyline" in mercado and res == "PUSH":
            return False
        return True
    except (ValueError, TypeError):
        return False


def guardar_predicciones_nba(predicciones: List[Dict[str, Any]]) -> None:
    """Guarda las predicciones del día en MySQL y en el archivo local de historial para todos los mercados."""
    if not predicciones:
        return

    ahora = datetime.now(ZONA_CDMX)
    ahora_dt = pd.Timestamp.now()
    ahora_str = ahora.strftime("%Y-%m-%d %H:%M:%S")

    # 1. Preparar filas con formato uniforme para todos los mercados disponibles
    nuevas_filas = []
    for p in predicciones:
        id_ev = str(p.get("id_evento") or p.get("id_juego") or "").strip()
        fecha_cdmx = str(p.get("fecha_cdmx", ahora.strftime("%Y-%m-%d")))
        hora_cdmx = str(p.get("hora_cdmx", "TBD"))
        eq_loc = str(p.get("equipo_local", ""))
        eq_vis = str(p.get("equipo_visita") or p.get("equipo_visitante", ""))
        m_loc = p.get("marcador_local")
        m_vis = p.get("marcador_visita") if p.get("marcador_visita") is not None else p.get("marcador_visitante")

        estado_p = str(p.get("estado", "")).upper()
        desc_p = str(p.get("descripcion_estado", "")).upper()
        es_final = ("FINAL" in estado_p) or ("FINAL" in desc_p)

        # Solo liquidar prematuramente si el juego es FINAL y tiene marcador de baloncesto verídico
        puede_liquidar = False
        if es_final and m_loc is not None and m_vis is not None:
            try:
                ml_i = int(m_loc)
                mv_i = int(m_vis)
                if ml_i > 0 and mv_i > 0 and (ml_i + mv_i) >= 100:
                    puede_liquidar = True
            except (ValueError, TypeError):
                puede_liquidar = False

        # 1. Si el partido incluye candidatos específicos con ventaja matemática (picks_candidatos):
        candidatos = p.get("candidatos", [])
        if candidatos:
            for cand in candidatos:
                c_cuota = float(cand.get("cuota_dec") or 1.909)
                c_mercado = cand.get("mercado", "")
                c_sel = cand.get("seleccion", "")
                c_prob = float(cand.get("probabilidad") or 0.5)
                c_edge = float(cand.get("edge") or 0.0)
                c_conf = cand.get("confianza", "MEDIA")

                linea_cand = 0.0
                if "Totales" in c_mercado:
                    linea_cand = float(p.get("linea_total") or 228.0)
                elif "Spread" in c_mercado:
                    import re
                    m_sp = re.search(r'([+-]\d+(?:\.\d+)?)', c_sel)
                    linea_cand = float(m_sp.group(1)) if m_sp else float(p.get("linea_spread") or 0.0)

                suffix = "_ml" if "Moneyline" in c_mercado else ("_tot" if "Totales" in c_mercado else "_spread")
                fila_c = {
                    "id_juego": f"{id_ev}{suffix}",
                    "fecha": fecha_cdmx,
                    "hora_cdmx": hora_cdmx,
                    "equipo_local": eq_loc,
                    "equipo_visitante": eq_vis,
                    "mercado": c_mercado,
                    "seleccion": c_sel,
                    "linea": linea_cand,
                    "cuota": round(c_cuota, 3),
                    "probabilidad": round(c_prob, 3),
                    "edge": round(c_edge, 3),
                    "confianza": c_conf,
                    "marcador_local": m_loc,
                    "marcador_visitante": m_vis,
                    "resultado": "PENDIENTE",
                    "unidades_ganadas": None,
                    "actualizado_en": ahora_dt,
                }
                if puede_liquidar:
                    r_res, r_u = liquidar_partido(pd.Series(fila_c))
                    fila_c["resultado"] = r_res
                    fila_c["unidades_ganadas"] = r_u
                nuevas_filas.append(fila_c)
            continue

        # 2. Si el objeto p ya es un pick atómico individual preformateado (con valor real probado)
        if p.get("pick_mercado") and p.get("confianza") in ["ALTA", "MEDIA"]:
            cuota_dec = float(p.get("pick_cuota_dec") or 0.0)
            if cuota_dec <= 1.0:
                from core.ui_boleta import parsear_cuota_decimal
                cuota_dec = parsear_cuota_decimal(p.get("pick_cuota"))
            if cuota_dec <= 1.0:
                if "UNDER" in p.get("pick_seleccion", "") or "OVER" in p.get("pick_seleccion", ""):
                    cuota_dec = 1.909
                elif any(x in str(p.get("pick_seleccion", "")) for x in [str(p.get("abbr_visita", "")), str(p.get("equipo_visita", ""))]):
                    cuota_dec = float(p.get("ml_visita_dec") or 1.91)
                else:
                    cuota_dec = float(p.get("ml_local_dec") or 1.91)
            linea_val = p.get("linea_total") if "Totales" in p.get("pick_mercado", "") else p.get("linea_spread")
            if linea_val is None:
                import re
                m_l = re.search(r'([+-]?\d+(?:\.\d+)?)', p.get("pick_seleccion", ""))
                linea_val = float(m_l.group(1)) if m_l else 0.0

            res_prev = p.get("resultado") or "PENDIENTE"
            u_prev = p.get("unidades_ganadas")
            fila_unica = {
                "id_juego": id_ev,
                "fecha": fecha_cdmx,
                "hora_cdmx": hora_cdmx,
                "equipo_local": eq_loc,
                "equipo_visitante": eq_vis,
                "mercado": str(p.get("pick_mercado", "")),
                "seleccion": str(p.get("pick_seleccion", "")),
                "linea": float(linea_val or 0.0),
                "cuota": round(cuota_dec, 3),
                "probabilidad": float(p.get("pick_probabilidad") or 0.5),
                "edge": float(p.get("pick_edge") or 0.0),
                "confianza": str(p.get("confianza") or "MEDIA"),
                "marcador_local": m_loc,
                "marcador_visitante": m_vis,
                "resultado": res_prev,
                "unidades_ganadas": u_prev,
                "actualizado_en": ahora_dt,
            }
            if puede_liquidar and fila_unica["resultado"] == "PENDIENTE":
                r_res, r_u = liquidar_partido(pd.Series(fila_unica))
                fila_unica["resultado"] = r_res
                fila_unica["unidades_ganadas"] = r_u
            nuevas_filas.append(fila_unica)
            continue

    df_nuevas = pd.DataFrame(nuevas_filas)

    # 2. Persistencia en Base de Datos MySQL si está disponible
    conn = None
    try:
        conn = obtener_conexion_mysql(timeout=5)
        if conn:
            preparar_tablas_nba(conn)
            cursor = conn.cursor()
            
            # Consultar picks ya registrados hoy para garantizar la inmutabilidad del primer snapshot
            cursor.execute("SELECT id_juego, mercado, equipo_visitante, equipo_local FROM nba_registro_picks WHERE fecha = %s;", (ahora.strftime("%Y-%m-%d"),))
            existentes_rows = cursor.fetchall()
            base_existentes = set()
            for r_db in existentes_rows:
                b_id = str(r_db[0]).split("_")[0]
                m_pil = "Totales" if "Totales" in str(r_db[1]) else ("Spread" if "Spread" in str(r_db[1]) else "Moneyline")
                base_existentes.add((b_id, m_pil))
                base_existentes.add((str(r_db[2]).upper(), str(r_db[3]).upper(), m_pil))

            filas_a_insertar = []
            for f in nuevas_filas:
                b_id_f = str(f["id_juego"]).split("_")[0]
                m_pil_f = "Totales" if "Totales" in str(f["mercado"]) else ("Spread" if "Spread" in str(f["mercado"]) else "Moneyline")
                eq_v = str(f.get("equipo_visitante", "")).upper()
                eq_l = str(f.get("equipo_local", "")).upper()
                if (b_id_f, m_pil_f) not in base_existentes and (eq_v, eq_l, m_pil_f) not in base_existentes:
                    filas_a_insertar.append(f)
                    base_existentes.add((b_id_f, m_pil_f))
                    base_existentes.add((eq_v, eq_l, m_pil_f))

            sql_insert = """
            INSERT INTO nba_registro_picks (
                id_juego, fecha, hora_cdmx, equipo_local, equipo_visitante,
                mercado, seleccion, linea, cuota, probabilidad, edge,
                confianza, marcador_local, marcador_visitante, resultado,
                unidades_ganadas, actualizado_en
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                marcador_local = CASE
                    WHEN VALUES(marcador_local) > 0 AND VALUES(marcador_visitante) > 0 THEN VALUES(marcador_local)
                    ELSE COALESCE(marcador_local, VALUES(marcador_local))
                END,
                marcador_visitante = CASE
                    WHEN VALUES(marcador_local) > 0 AND VALUES(marcador_visitante) > 0 THEN VALUES(marcador_visitante)
                    ELSE COALESCE(marcador_visitante, VALUES(marcador_visitante))
                END,
                resultado = CASE
                    WHEN VALUES(resultado) IN ('GANADA', 'PERDIDA', 'PUSH') AND COALESCE(VALUES(marcador_local), 0) + COALESCE(VALUES(marcador_visitante), 0) >= 100 THEN VALUES(resultado)
                    WHEN resultado IN ('GANADA', 'PERDIDA', 'PUSH') AND COALESCE(marcador_local, 0) + COALESCE(marcador_visitante, 0) >= 100 THEN resultado
                    ELSE VALUES(resultado)
                END,
                unidades_ganadas = CASE
                    WHEN VALUES(resultado) IN ('GANADA', 'PERDIDA', 'PUSH') AND COALESCE(VALUES(marcador_local), 0) + COALESCE(VALUES(marcador_visitante), 0) >= 100 THEN VALUES(unidades_ganadas)
                    WHEN resultado IN ('GANADA', 'PERDIDA', 'PUSH') AND COALESCE(marcador_local, 0) + COALESCE(marcador_visitante, 0) >= 100 THEN unidades_ganadas
                    ELSE VALUES(unidades_ganadas)
                END,
                actualizado_en = VALUES(actualizado_en);
            """
            for f in filas_a_insertar:
                cursor.execute(sql_insert, (
                    f["id_juego"], f["fecha"], f["hora_cdmx"], f["equipo_local"], f["equipo_visitante"],
                    f["mercado"], f["seleccion"], f["linea"], f["cuota"], f["probabilidad"], f["edge"],
                    f["confianza"], f["marcador_local"], f["marcador_visitante"], f["resultado"],
                    f["unidades_ganadas"], ahora_str
                ))
            conn.commit()
            cursor.close()
            logger.info(f"✅ {len(filas_a_insertar)} predicciones sincronizadas en MySQL (nba_registro_picks).")
    except Exception as err:
        logger.info(f"Base de datos remota no disponible en este momento ({err}). Guardando en almacenamiento local.")
    finally:
        if conn:
            try:
                conn.close()
            except Exception as _exc:
                logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 3. Persistencia en almacenamiento local (Parquet / CSV)
    df_existente = pd.DataFrame()
    if RUTA_HISTORIAL_PARQUET.exists():
        try:
            df_existente = pd.read_parquet(RUTA_HISTORIAL_PARQUET)
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    if not df_existente.empty:
        # Partidos válidamente liquidados (bloqueados permanentemente para no sobreescribir auditorías ganadas/perdidas reales)
        mask_liquidados = df_existente.apply(es_liquidacion_valida, axis=1)
        liquidados_prev = df_existente[mask_liquidados]
        ids_liquidados = set(liquidados_prev["id_juego"].astype(str)) if not liquidados_prev.empty else set()

        # Mapeo de (base_id, tipo_mercado) válidos en el historial para evitar duplicar picks
        base_mercados_existentes = set()
        for _, r_ex in liquidados_prev.iterrows():
            b_id = str(r_ex["id_juego"]).split("_")[0]
            tm = "Totales" if "Totales" in str(r_ex["mercado"]) else str(r_ex["mercado"])
            base_mercados_existentes.add((b_id, tm))

        def es_duplicado(r):
            if str(r["id_juego"]) in ids_liquidados:
                return True
            b_id = str(r["id_juego"]).split("_")[0]
            tm = "Totales" if "Totales" in str(r["mercado"]) else str(r["mercado"])
            return (b_id, tm) in base_mercados_existentes

        df_nuevas_filtradas = df_nuevas[~df_nuevas.apply(es_duplicado, axis=1)]

        if not df_nuevas_filtradas.empty:
            df_total = pd.concat([df_existente, df_nuevas_filtradas], ignore_index=True)
        else:
            df_total = df_existente
    else:
        df_total = df_nuevas

    if not df_total.empty:
        # Candado estricto: Máximo 1 pick por mercado (pilar) por partido en una fecha.
        # Inmutabilidad estricta: Se preserva de forma permanente el PRIMER snapshot registrado (keep="first").
        if "mercado" in df_total.columns:
            df_total["_pilar_tmp"] = df_total["mercado"].apply(
                lambda m: "Totales" if "Totales" in str(m) else ("Spread" if "Spread" in str(m) else ("Moneyline" if "Moneyline" in str(m) else str(m)))
            )
            df_total = df_total.sort_values(by="actualizado_en", ascending=True) if "actualizado_en" in df_total.columns else df_total
            cols_sub = ["fecha", "equipo_visitante", "equipo_local", "_pilar_tmp"]
            if all(c in df_total.columns for c in cols_sub):
                df_total = df_total.drop_duplicates(subset=cols_sub, keep="first")
            df_total.drop(columns=["_pilar_tmp"], inplace=True)
        df_total = df_total.drop_duplicates(subset=["id_juego", "mercado"], keep="first")

    if "fecha" in df_total.columns:
        df_total["fecha"] = df_total["fecha"].astype(str)
    if "actualizado_en" in df_total.columns:
        df_total["actualizado_en"] = pd.to_datetime(df_total["actualizado_en"], errors="coerce")

    df_total.to_parquet(RUTA_HISTORIAL_PARQUET, index=False)
    df_total.to_csv(RUTA_HISTORIAL_CSV, index=False, encoding="utf-8")
    logger.info(f"💾 Historial actualizado en {RUTA_HISTORIAL_PARQUET} ({len(df_total)} registros).")


def _es_seleccion_local(sel: str, eq_local: str, eq_vis: str, ab_local: str = "", ab_vis: str = "") -> bool:
    """Determina de forma precisa si la selección de una apuesta pertenece al equipo local o visitante.
    Previene colisiones por nombres comunes de ciudad o estado (ej. Los Angeles Lakers vs Los Angeles Clippers).
    """
    sel_l = str(sel or "").lower().strip()
    eq_loc_l = str(eq_local or "").lower().strip()
    eq_vis_l = str(eq_vis or "").lower().strip()

    # 1. Coincidencia por nombre completo exacto
    if eq_loc_l and eq_loc_l in sel_l:
        return True
    if eq_vis_l and eq_vis_l in sel_l:
        return False

    # 2. Coincidencia por Nickname característico (última palabra: 'lakers', 'clippers', 'pacers', 'cavaliers', etc.)
    loc_nick = eq_loc_l.split()[-1] if eq_loc_l else ""
    vis_nick = eq_vis_l.split()[-1] if eq_vis_l else ""
    if loc_nick and loc_nick in sel_l:
        return True
    if vis_nick and vis_nick in sel_l:
        return False

    # 3. Abreviatura oficial (tokens aislados)
    tokens = set(sel_l.split())
    if ab_local and ab_local.lower() in tokens:
        return True
    if ab_vis and ab_vis.lower() in tokens:
        return False

    # 4. Palabras únicas de cada equipo (excluyendo palabras compartidas)
    palabras_comunes = {"los", "angeles", "city", "golden", "state", "de", "the", "new", "york"}
    loc_words = {w for w in eq_loc_l.split() if w not in palabras_comunes and len(w) >= 3}
    vis_words = {w for w in eq_vis_l.split() if w not in palabras_comunes and len(w) >= 3}

    if any(w in sel_l for w in loc_words):
        return True
    if any(w in sel_l for w in vis_words):
        return False

    return True


def liquidar_partido(fila: pd.Series) -> Tuple[str, Optional[float]]:
    """Determina si un pick es GANADA, PERDIDA o PUSH y calcula el beneficio en unidades.
    Exige marcador final verificado de baloncesto (>0 y total >=100 puntos).
    """
    m_local = fila.get("marcador_local")
    m_visita = fila.get("marcador_visitante")

    if pd.isna(m_local) or pd.isna(m_visita) or m_local is None or m_visita is None:
        return "PENDIENTE", None

    try:
        m_local = int(m_local)
        m_visita = int(m_visita)
    except (ValueError, TypeError):
        return "PENDIENTE", None

    # En la NBA moderna ambos equipos anotan y el total supera los 100 puntos.
    # Un marcador 0-0 o parcial (ej. 24-26 en Q1) no es un partido finalizado.
    if m_local <= 0 or m_visita <= 0 or (m_local + m_visita) < 100:
        return "PENDIENTE", None

    cuota = float(fila.get("cuota") or 1.91)
    mercado = str(fila.get("mercado", ""))
    sel = str(fila.get("seleccion", "")).strip()
    linea = float(fila.get("linea") or 0.0)

    # 1. Totales Over / Under (asegurando límite de palabra para no confundir con thUNDER)
    import re
    es_over = bool(re.search(r'\bOVER\b', sel, re.IGNORECASE))
    es_under = bool(re.search(r'\bUNDER\b', sel, re.IGNORECASE))
    if "Totales" in mercado or es_over or es_under:
        total_puntos = m_local + m_visita
        if es_over:
            if total_puntos > linea:
                return "GANADA", round(cuota - 1.0, 3)
            elif total_puntos < linea:
                return "PERDIDA", -1.0
            else:
                return "PUSH", 0.0
        elif es_under:
            if total_puntos < linea:
                return "GANADA", round(cuota - 1.0, 3)
            elif total_puntos > linea:
                return "PERDIDA", -1.0
            else:
                return "PUSH", 0.0

    # 2. Moneyline (En la NBA no existen empates; si m_local == m_visita el juego sigue en OT)
    if "Moneyline" in mercado or "ML" in sel:
        if m_local == m_visita:
            return "PENDIENTE", None
        eq_local = str(fila.get("equipo_local", ""))
        eq_vis = str(fila.get("equipo_visitante", ""))
        ab_local = str(fila.get("abbr_local", ""))
        ab_vis = str(fila.get("abbr_visita", ""))
        es_local = _es_seleccion_local(sel, eq_local, eq_vis, ab_local, ab_vis)
        if es_local:
            if m_local > m_visita:
                return "GANADA", round(cuota - 1.0, 3)
            elif m_local < m_visita:
                return "PERDIDA", -1.0
            else:
                return "PENDIENTE", None
        else:
            if m_visita > m_local:
                return "GANADA", round(cuota - 1.0, 3)
            elif m_visita < m_local:
                return "PERDIDA", -1.0
            else:
                return "PENDIENTE", None

    # 3. Spread / Hándicap
    if "Spread" in mercado or "+" in sel or "-" in sel:
        import re
        eq_local = str(fila.get("equipo_local", ""))
        eq_vis = str(fila.get("equipo_visitante", ""))
        ab_local = str(fila.get("abbr_local", ""))
        ab_vis = str(fila.get("abbr_visita", ""))
        es_local = _es_seleccion_local(sel, eq_local, eq_vis, ab_local, ab_vis)
        
        match_spread = re.search(r'([+-]\d+(?:\.\d+)?)', sel)
        if match_spread:
            handicap = float(match_spread.group(1))
            if es_local:
                diff = (m_local + handicap) - m_visita
            else:
                diff = (m_visita + handicap) - m_local
        else:
            margen = m_local - m_visita
            if es_local:
                diff = margen + linea
            else:
                diff = -margen + linea

        if diff > 0:
            return "GANADA", round(cuota - 1.0, 3)
        elif diff < 0:
            return "PERDIDA", -1.0
        else:
            return "PUSH", 0.0

    return "PENDIENTE", None


def inicializar_historial_simulado() -> pd.DataFrame:
    """Carga únicamente el historial verídico de la temporada actual desde MySQL o local."""
    return cargar_historial_rendimiento()


def liquidar_partidos_pendientes_nba() -> dict[str, Any]:
    """Consulta ESPN Scoreboard y liquida todos los picks pendientes de la NBA.
    Actualiza el archivo Parquet/CSV, la base de datos MySQL y el archivo JSON de predicciones
    para que queden auditados y pasen a Rendimiento e Historial.
    Corrige también resultados guardados previamente con marcadores incompletos o en juego (0-0, cuartos parciales).
    """
    from nba.proveedor_cuotas import obtener_calendario_y_cuotas_nba

    # 1. Asegurar que las predicciones pendientes de hoy se registren
    archivo_preds = RAIZ / "data" / "nba" / "predictions" / "predicciones_nba_hoy.json"
    if archivo_preds.exists():
        try:
            with open(archivo_preds, "r", encoding="utf-8") as f:
                preds_hoy = json.load(f)
            pendientes_hoy = [
                p for p in preds_hoy
                if not es_liquidacion_valida(p)
            ]
            if pendientes_hoy:
                guardar_predicciones_nba(pendientes_hoy)
        except Exception as err_preds:
            logger.warning(f"Error cargando predicciones de hoy para registro previo: {err_preds}")

    if not RUTA_HISTORIAL_PARQUET.exists():
        cargar_historial_rendimiento()

    try:
        df = pd.read_parquet(RUTA_HISTORIAL_PARQUET)
    except Exception as err:
        return {"ok": False, "evaluados": 0, "mensaje": f"Error al abrir historial: {err}"}

    # Sincronizar desde MySQL si hay picks pendientes o por rectificar que falten en el archivo local
    try:
        conn = obtener_conexion_mysql(timeout=5)
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM nba_registro_picks;")
            todos_db = cursor.fetchall()
            cursor.close()
            conn.close()
            if todos_db:
                df_db = pd.DataFrame(todos_db)
                if "fecha" in df_db.columns:
                    df_db["fecha"] = df_db["fecha"].astype(str)
                if "actualizado_en" in df_db.columns:
                    df_db["actualizado_en"] = pd.to_datetime(df_db["actualizado_en"], errors="coerce")
                # Desempate estricto por primer snapshot (id o fecha de registro)
                sort_cols = ["fecha"]
                asc_cols = [True]
                if "id" in df_db.columns and "id" in df.columns:
                    sort_cols.append("id")
                    asc_cols.append(True)
                df = pd.concat([df, df_db], ignore_index=True).sort_values(
                    by=sort_cols, ascending=asc_cols
                ).drop_duplicates(subset=["id_juego", "mercado"], keep="first")
    except Exception as _exc:
        logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 2. Consultar marcadores de ESPN para hoy y las últimas fechas (al menos los últimos 5 días)
    hoy_dt = datetime.now(ZONA_CDMX)
    fechas = {(hoy_dt - timedelta(days=d)).strftime("%Y-%m-%d") for d in range(5)}
    
    # Revisar tanto pendientes como partidos con liquidaciones inválidas (0-0, parciales, etc.)
    candidatos_revisar = df[
        (df["resultado"] == "PENDIENTE") |
        (~df.apply(es_liquidacion_valida, axis=1))
    ]
    if not candidatos_revisar.empty:
        fechas.update(candidatos_revisar["fecha"].dropna().astype(str).tolist())

    partidos_espn = []
    for f_str in sorted(fechas):
        partidos_espn.extend(obtener_calendario_y_cuotas_nba(fecha=f_str, force_refresh=True, ttl_minutes=0))
    # Consulta por defecto sin fecha
    partidos_espn.extend(obtener_calendario_y_cuotas_nba(force_refresh=True, ttl_minutes=0))

    marcadores_por_id = {}
    marcadores_por_equipos = {}
    partidos_finales_map = {}
    for ev in partidos_espn:
        ev_id = str(ev.get("id_evento", "")).strip()
        estado = str(ev.get("estado", "")).upper()
        desc = str(ev.get("descripcion_estado", "")).upper()
        if "FINAL" in estado or "FINAL" in desc:
            sc_home = ev.get("marcador_local")
            sc_away = ev.get("marcador_visita")
            if sc_home is not None and sc_away is not None:
                try:
                    ml = int(sc_home)
                    mv = int(sc_away)
                    if ml > 0 and mv > 0 and (ml + mv) >= 100:
                        if ev_id:
                            marcadores_por_id[ev_id] = (ml, mv)
                            partidos_finales_map[ev_id] = ev
                        eq_loc = str(ev.get("equipo_local", "")).strip().upper()
                        eq_vis = str(ev.get("equipo_visita", "")).strip().upper()
                        ab_loc = str(ev.get("abbr_local", "")).strip().upper()
                        ab_vis = str(ev.get("abbr_visita", "")).strip().upper()
                        if eq_loc and eq_vis:
                            marcadores_por_equipos[(eq_loc, eq_vis)] = (ml, mv)
                        if ab_loc and ab_vis:
                            marcadores_por_equipos[(ab_loc, ab_vis)] = (ml, mv)
                except (ValueError, TypeError):
                    pass

    liquidados_count = 0
    liquidados_indices = []
    ahora_dt = pd.Timestamp.now()
    ahora_str = datetime.now(ZONA_CDMX).strftime("%Y-%m-%d %H:%M:%S")

    for idx, row in df.iterrows():
        ev_id = str(row["id_juego"]).split("_")[0].strip()
        eq_loc = str(row.get("equipo_local", "")).strip().upper()
        eq_vis = str(row.get("equipo_visitante", "")).strip().upper()

        sc = marcadores_por_id.get(ev_id)
        if not sc and (eq_loc, eq_vis) in marcadores_por_equipos:
            sc = marcadores_por_equipos[(eq_loc, eq_vis)]

        if sc:
            m_loc, m_vis = sc
            curr_ml = row.get("marcador_local")
            curr_mv = row.get("marcador_visitante")
            curr_res = row.get("resultado")

            # Actualizar si no es válido, si está pendiente, o si el marcador guardado difiere del marcador final oficial de ESPN
            df.at[idx, "marcador_local"] = m_loc
            df.at[idx, "marcador_visitante"] = m_vis
            res, u_gan = liquidar_partido(df.loc[idx])
            necesita_actualizar = (
                not es_liquidacion_valida(row)
                or curr_res == "PENDIENTE"
                or pd.isna(curr_ml)
                or pd.isna(curr_mv)
                or int(curr_ml) != m_loc
                or int(curr_mv) != m_vis
                or (res != "PENDIENTE" and curr_res != res)
            )
            if necesita_actualizar and res != "PENDIENTE":
                df.at[idx, "resultado"] = res
                df.at[idx, "unidades_ganadas"] = u_gan
                df.at[idx, "actualizado_en"] = ahora_dt
                liquidados_count += 1
                liquidados_indices.append(idx)

    if liquidados_count > 0:
        if "mercado" in df.columns:
            df["_pilar_tmp"] = df["mercado"].apply(
                lambda m: "Totales" if "Totales" in str(m) else ("Spread" if "Spread" in str(m) else ("Moneyline" if "Moneyline" in str(m) else str(m)))
            )
            cols_sub = ["fecha", "equipo_visitante", "equipo_local", "_pilar_tmp"]
            if all(c in df.columns for c in cols_sub):
                df = df.drop_duplicates(subset=cols_sub, keep="first")
            df.drop(columns=["_pilar_tmp"], inplace=True)
        df = df.drop_duplicates(subset=["id_juego", "mercado"], keep="first")
        if "fecha" in df.columns:
            df["fecha"] = df["fecha"].astype(str)
        if "actualizado_en" in df.columns:
            df["actualizado_en"] = pd.to_datetime(df["actualizado_en"], errors="coerce")
        df.to_parquet(RUTA_HISTORIAL_PARQUET, index=False)
        df.to_csv(RUTA_HISTORIAL_CSV, index=False, encoding="utf-8")

        # Sincronizar en MySQL solo los registros recién liquidados
        conn = None
        try:
            conn = obtener_conexion_mysql(timeout=5)
            if conn and liquidados_indices:
                cursor = conn.cursor()
                for i in liquidados_indices:
                    m_loc_val = int(df.at[i, "marcador_local"])
                    m_vis_val = int(df.at[i, "marcador_visitante"])
                    res_val = str(df.at[i, "resultado"])
                    u_val = float(df.at[i, "unidades_ganadas"]) if pd.notna(df.at[i, "unidades_ganadas"]) else None
                    if "id" in df.columns and pd.notna(df.at[i, "id"]):
                        cursor.execute("""
                        UPDATE nba_registro_picks
                        SET marcador_local = %s, marcador_visitante = %s, resultado = %s,
                            unidades_ganadas = %s, actualizado_en = %s
                        WHERE id = %s;
                        """, (m_loc_val, m_vis_val, res_val, u_val, ahora_str, int(df.at[i, "id"])))
                    else:
                        cursor.execute("""
                        UPDATE nba_registro_picks
                        SET marcador_local = %s, marcador_visitante = %s, resultado = %s,
                            unidades_ganadas = %s, actualizado_en = %s
                        WHERE id_juego = %s AND mercado = %s;
                        """, (m_loc_val, m_vis_val, res_val, u_val, ahora_str, str(df.at[i, "id_juego"]), str(df.at[i, "mercado"])))
                conn.commit()
                cursor.close()
                logger.info(f"✅ {len(liquidados_indices)} picks actualizados en MySQL.")
        except Exception as e:
            logger.warning(f"Error sincronizando liquidación en MySQL: {e}")
        finally:
            if conn:
                try:
                    conn.close()
                except Exception as _exc:
                    logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

        # 3. Sincronizar predicciones_nba_hoy.json para reflejar el estado liquidado y marcadores finales
        if archivo_preds.exists():
            try:
                with open(archivo_preds, "r", encoding="utf-8") as f:
                    preds_data = json.load(f)
                modificado = False
                for p in preds_data:
                    p_id = str(p.get("id_evento", "")).strip()
                    p_eq_loc = str(p.get("equipo_local", "")).strip().upper()
                    p_eq_vis = str(p.get("equipo_visita", "")).strip().upper()

                    sc = marcadores_por_id.get(p_id)
                    if not sc and (p_eq_loc, p_eq_vis) in marcadores_por_equipos:
                        sc = marcadores_por_equipos[(p_eq_loc, p_eq_vis)]

                    if sc:
                        m_loc, m_vis = sc
                        p["marcador_local"] = m_loc
                        p["marcador_visita"] = m_vis
                        p["estado"] = "STATUS_FINAL"

                        match_rows = df[(df["id_juego"].astype(str).str.startswith(p_id)) & (df["resultado"].isin(["GANADA", "PERDIDA", "PUSH"]))]
                        if not match_rows.empty:
                            p["resultado"] = str(match_rows.iloc[-1]["resultado"])
                            u_val = match_rows.iloc[-1]["unidades_ganadas"]
                            p["unidades_ganadas"] = float(u_val) if pd.notna(u_val) else None
                        modificado = True
                if modificado:
                    with open(archivo_preds, "w", encoding="utf-8") as f:
                        json.dump(preds_data, f, indent=2, ensure_ascii=False)
                    pd.DataFrame(preds_data).to_parquet(archivo_preds.with_suffix(".parquet"), index=False)
            except Exception as e_json:
                logger.warning(f"Error actualizando predicciones_nba_hoy.json: {e_json}")

        return {
            "ok": True,
            "evaluados": liquidados_count,
            "mensaje": f"Se liquidaron / sincronizaron exitosamente {liquidados_count} pick(s) con marcadores finales oficiales."
        }
    else:
        return {
            "ok": True,
            "evaluados": 0,
            "mensaje": "Los partidos de hoy aún están programados o en juego. No hay resultados finales listos para liquidar."
        }


def _preservar_columnas_clv(df_destino: pd.DataFrame, df_origen: pd.DataFrame) -> pd.DataFrame:
    """Preserva columnas de auditoría CLV (`linea_cierre`, `cuota_cierre`, `clv_pct`, `clv_linea`)
    capturadas localmente cuando se recarga el historial desde MySQL (que no almacena esas columnas).
    """
    cols_clv = ("linea_cierre", "cuota_cierre", "clv_pct", "clv_linea")
    if df_destino is None or df_destino.empty:
        return df_destino
    out = df_destino.copy()
    for c in cols_clv:
        if c not in out.columns:
            out[c] = float("nan")
    if df_origen is None or df_origen.empty:
        return out
    if not any(c in df_origen.columns for c in cols_clv):
        return out

    clv_por_id: Dict[tuple, dict] = {}
    clv_por_partido: Dict[tuple, dict] = {}
    for _, r in df_origen.iterrows():
        vals = {c: r.get(c) for c in cols_clv if c in df_origen.columns and pd.notna(r.get(c))}
        if not vals:
            continue
        k_id = (str(r.get("id_juego") or "").strip(), str(r.get("mercado") or "").strip())
        if k_id[0]:
            clv_por_id[k_id] = vals
        k_p = (
            str(r.get("fecha") or "")[:10],
            str(r.get("equipo_visitante") or "").strip().lower(),
            str(r.get("equipo_local") or "").strip().lower(),
            str(r.get("mercado") or "").strip(),
        )
        if k_p[0] and k_p[1] and k_p[2]:
            clv_por_partido[k_p] = vals

    if not clv_por_id and not clv_por_partido:
        return out

    for idx, r in out.iterrows():
        k_id = (str(r.get("id_juego") or "").strip(), str(r.get("mercado") or "").strip())
        vals = clv_por_id.get(k_id)
        if vals is None:
            k_p = (
                str(r.get("fecha") or "")[:10],
                str(r.get("equipo_visitante") or "").strip().lower(),
                str(r.get("equipo_local") or "").strip().lower(),
                str(r.get("mercado") or "").strip(),
            )
            vals = clv_por_partido.get(k_p)
        if not vals:
            continue
        for c, v in vals.items():
            if pd.isna(out.at[idx, c]):
                out.at[idx, c] = v

    for c in cols_clv:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def cargar_historial_rendimiento() -> pd.DataFrame:
    """Carga el historial verídico de picks evaluados de la NBA (solo temporada actual)."""
    # 1. Cargar local primero (donde residen los datos verificados)
    df_local = pd.DataFrame()
    if RUTA_HISTORIAL_PARQUET.exists():
        try:
            df_local = pd.read_parquet(RUTA_HISTORIAL_PARQUET)
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    # 2. Intentar cargar desde MySQL (fuente en vivo)
    try:
        conn = obtener_conexion_mysql(timeout=4)
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM nba_registro_picks ORDER BY fecha DESC, id DESC;")
            rows = cursor.fetchall()
            cursor.close()
            conn.close()
            if rows:
                df_mysql = pd.DataFrame(rows)
                if "fecha" in df_mysql.columns:
                    df_mysql["fecha"] = df_mysql["fecha"].astype(str)
                if "actualizado_en" in df_mysql.columns:
                    df_mysql["actualizado_en"] = pd.to_datetime(df_mysql["actualizado_en"], errors="coerce")

                # Auditoría rigurosa y auto-saneamiento de registros en MySQL
                indices_corregidos = []
                for i_m, r_m in df_mysql.iterrows():
                    ml_m = r_m.get("marcador_local")
                    mv_m = r_m.get("marcador_visitante")
                    if pd.notna(ml_m) and pd.notna(mv_m):
                        try:
                            ml_i = int(ml_m)
                            mv_i = int(mv_m)
                            if ml_i > 0 and mv_i > 0 and (ml_i + mv_i) >= 100:
                                r_calc, u_calc = liquidar_partido(r_m)
                                if r_calc != "PENDIENTE" and (r_calc != r_m.get("resultado") or u_calc != r_m.get("unidades_ganadas")):
                                    df_mysql.at[i_m, "resultado"] = r_calc
                                    df_mysql.at[i_m, "unidades_ganadas"] = u_calc
                                    indices_corregidos.append(i_m)
                        except Exception as _exc:
                            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

                # Actualizar en MySQL una sola vez si se corrigieron filas corruptas
                if indices_corregidos:
                    try:
                        conn_up = obtener_conexion_mysql(timeout=4)
                        if conn_up:
                            cur_up = conn_up.cursor()
                            sql_fix = """
                            UPDATE nba_registro_picks
                            SET marcador_local = %s, marcador_visitante = %s, resultado = %s,
                                unidades_ganadas = %s, actualizado_en = NOW()
                            WHERE id_juego = %s AND mercado = %s AND seleccion = %s;
                            """
                            cur_up.executemany(sql_fix, [
                                (
                                    int(df_mysql.at[i, "marcador_local"]),
                                    int(df_mysql.at[i, "marcador_visitante"]),
                                    str(df_mysql.at[i, "resultado"]),
                                    float(df_mysql.at[i, "unidades_ganadas"]) if pd.notna(df_mysql.at[i, "unidades_ganadas"]) else None,
                                    str(df_mysql.at[i, "id_juego"]),
                                    str(df_mysql.at[i, "mercado"]),
                                    str(df_mysql.at[i, "seleccion"]),
                                )
                                for i in indices_corregidos
                            ])
                            conn_up.commit()
                            cur_up.close()
                            conn_up.close()
                            logger.info(f"✅ {len(indices_corregidos)} registros saneados directamente en MySQL.")
                    except Exception as e_sql:
                        logger.warning(f"No se pudo sincronizar corrección en MySQL: {e_sql}")

                # Deduplicación rigurosa: Preservar el primer snapshot oficial (menor id)
                if "id" in df_mysql.columns and not df_mysql.empty:
                    df_mysql["_pilar_tmp"] = df_mysql["mercado"].apply(
                        lambda m: "Totales" if "Totales" in str(m) else ("Spread" if "Spread" in str(m) else ("Moneyline" if "Moneyline" in str(m) else str(m)))
                    )
                    df_mysql = df_mysql.sort_values(by=["fecha", "id"], ascending=[False, True]).drop_duplicates(
                        subset=["fecha", "equipo_visitante", "equipo_local", "_pilar_tmp"],
                        keep="first"
                    ).drop(columns=["_pilar_tmp"])

                # Auto-liquidar si existen juegos concluidos de jornadas pasadas en estado PENDIENTE
                hoy_str = datetime.now(ZONA_CDMX).strftime("%Y-%m-%d")
                hay_pendientes_pasados = any(
                    (str(r.get("resultado")).strip().upper() == "PENDIENTE") and (str(r.get("fecha", ""))[:10] < hoy_str)
                    for _, r in df_mysql.iterrows()
                )
                if hay_pendientes_pasados:
                    try:
                        liquidar_partidos_pendientes_nba()
                        if RUTA_HISTORIAL_PARQUET.exists():
                            return pd.read_parquet(RUTA_HISTORIAL_PARQUET)
                    except Exception as e_liq:
                        logger.warning(f"Error auto-liquidando partidos pendientes: {e_liq}")

                # Preservar columnas CLV capturadas localmente antes de sobreescribir el Parquet
                df_mysql = _preservar_columnas_clv(df_mysql, df_local)

                RUTA_PROCESSED.mkdir(parents=True, exist_ok=True)
                df_mysql.to_parquet(RUTA_HISTORIAL_PARQUET, index=False)
                df_mysql.to_csv(RUTA_HISTORIAL_CSV, index=False, encoding="utf-8")
                return df_mysql
    except Exception as err:
        logger.warning(f"No se pudo consultar MySQL para historial NBA: {err}")

    # Fallback local verificado
    if not df_local.empty:
        return df_local

    return pd.DataFrame()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception as _exc:
        logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

    hist = cargar_historial_rendimiento()
    liquidados = hist[hist["resultado"].isin(["GANADA", "PERDIDA", "PUSH"])]
    ganadas = (liquidados["resultado"] == "GANADA").sum()
    perdidas = (liquidados["resultado"] == "PERDIDA").sum()
    acierto = ganadas / (ganadas + perdidas) if (ganadas + perdidas) else 0.0
    unidades = liquidados["unidades_ganadas"].sum()
    roi = (unidades / len(liquidados)) * 100 if len(liquidados) else 0.0

    print("\n📈 Resumen de Rendimiento NBA:")
    print(f"Total picks evaluados: {len(liquidados):,}")
    print(f"Acierto: {acierto * 100:.2f}% ({ganadas}G - {perdidas}P)")
    print(f"Beneficio: {unidades:+.2f} unidades")
    print(f"ROI: {roi:+.2f}%")
