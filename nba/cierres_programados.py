"""Captura de cuotas de cierre (CLV) por partido.

Deja este proceso corriendo durante la jornada:
    python -m nba.cierres_programados

Para cada partido con picks abiertos, captura UNA vez la cuota vigente cuando faltan
entre VENTANA_MIN y 0 minutos para el inicio. Así el cierre de un partido nunca se mezcla
con el de otro ni se captura después del tip-off.

SUPUESTO A VERIFICAR: la hora de inicio sale de `commence_ts` (ISO, si existe) o, si no,
de `fecha` + `hora` (hora CDMX, formatos "19:30", "7:30 PM"). Si tu `hora` tiene otro formato,
ajusta `_inicio`.
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from nba.auditoria_publica import _leer, registrar_cierres
from nba.servicio_bovada_props import extraer_props_nba

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cierres")

ZONA = ZoneInfo("America/Mexico_City")
VENTANA_MIN = 4          # empieza a capturar cuando faltan <= 4 min
CICLO_SEG = 30           # frecuencia de revisión


def _inicio(p: Dict) -> Optional[datetime]:
    if p.get("commence_ts"):
        try:
            return pd.to_datetime(p["commence_ts"], utc=True).to_pydatetime()
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)
    fecha, hora = str(p.get("fecha", ""))[:10], str(p.get("hora") or "").strip()
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p"):
        try:
            t = datetime.strptime(hora.upper(), fmt).time()
            return datetime.combine(datetime.strptime(fecha, "%Y-%m-%d").date(), t, tzinfo=ZONA).astimezone(timezone.utc)
        except ValueError:
            continue
    if fecha and len(fecha) == 10:
        try:
            t = datetime.strptime("18:30", "%H:%M").time()
            return datetime.combine(datetime.strptime(fecha, "%Y-%m-%d").date(), t, tzinfo=ZONA).astimezone(timezone.utc)
        except Exception as _exc:
            logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)
    return None


def ciclo(capturados: set, avisados: set, ventana_min: float = VENTANA_MIN) -> int:
    ev = _leer()
    liquidados = {e["pick_id"] for e in ev if e["tipo"] == "LIQUIDACION"}
    cerrados = {e["pick_id"] for e in ev if e["tipo"] == "CIERRE"}
    ahora = datetime.now(timezone.utc)

    grupos: Dict[tuple, list] = {}
    for e in ev:
        if e["tipo"] != "PICK" or e["pick_id"] in liquidados:
            continue
        p = e["payload"]
        ini = _inicio(p)
        if ini is None:
            if e["pick_id"] not in avisados:
                avisados.add(e["pick_id"])
                log.warning(f"Sin hora de inicio parseable para {p.get('player_name')} ({p.get('hora')!r})")
            continue
        grupos.setdefault((p.get("game"), p.get("fecha"), ini), []).append(e["pick_id"])

    por_capturar = []
    for (game, fecha, ini), pids in grupos.items():
        if (game, fecha) in capturados:
            continue
        faltan = (ini - ahora).total_seconds() / 60.0
        if 0 <= faltan <= ventana_min:
            por_capturar.append(((game, fecha), pids))
        elif faltan < 0 and not any(p in cerrados for p in pids) and (game, fecha) not in avisados:
            avisados.add((game, fecha))
            log.warning(f"⚠️ {game} {fecha}: empezó sin cierre capturado (sin CLV para esos picks)")

    if not por_capturar:
        return 0
    df_b = extraer_props_nba(usar_cache=False, permitir_odds_api=False)  # una consulta fresca por ciclo
    total_cierres = 0
    for clave, pids in por_capturar:
        n = registrar_cierres(df_b, solo_pick_ids=set(pids))
        capturados.add(clave)
        total_cierres += n
        log.info(f"Cierre {clave[0]}: {n}/{len(pids)} picks con cuota comparable")
    return total_cierres


def _parsear_linea_float(val: object) -> Optional[float]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().replace("+", "")
    if not s or s.upper() in ("N/D", "NONE", "NAN", "EVEN", "PK", "PICK"):
        return 0.0 if s.upper() in ("PK", "PICK") else None
    try:
        return float(s)
    except ValueError:
        return None


def _seleccion_es_local(seleccion: str, equipo_local: str, equipo_visita: str) -> Optional[bool]:
    sel = str(seleccion or "").strip().lower()
    loc = str(equipo_local or "").strip().lower()
    vis = str(equipo_visita or "").strip().lower()
    if loc and loc in sel:
        return True
    if vis and vis in sel:
        return False
    # Fallback por última palabra del nombre del equipo (ej. "Nets", "Celtics")
    loc_last = loc.split()[-1] if loc else ""
    vis_last = vis.split()[-1] if vis else ""
    if loc_last and loc_last in sel and not (vis_last and vis_last in sel):
        return True
    if vis_last and vis_last in sel and not (loc_last and loc_last in sel):
        return False
    return None


def capturar_cierres_partidos_nba(
    fechas: Optional[list[str]] = None,
    ventana_min: float = 45.0,
    incluir_recientes_dias: int = 3,
    ruta_parquet: Optional[Path] = None,
    ruta_csv: Optional[Path] = None,
    proveedor_fn=None,
) -> Dict[str, int]:
    """Captura cuotas y líneas de cierre reales desde ESPN/DraftKings (0 créditos) para NBA Partidos.

    Actualiza `linea_cierre`, `cuota_cierre`, `clv_pct` y `clv_linea` en `historial_picks_nba.parquet`
    para Moneyline, Totales (OVER/UNDER) y Spread.
    """
    from core.clv import calcular_clv_cuota, calcular_clv_linea
    from core.calibracion_probabilidades import parsear_cuota_decimal
    from nba.proveedor_cuotas import obtener_calendario_y_cuotas_nba
    from nba.registro import RUTA_HISTORIAL_CSV, RUTA_HISTORIAL_PARQUET

    p_parq = ruta_parquet or RUTA_HISTORIAL_PARQUET
    p_csv = ruta_csv or RUTA_HISTORIAL_CSV
    if not p_parq.exists():
        return {"actualizados": 0, "fechas_consultadas": 0}

    df = pd.read_parquet(p_parq)
    if df.empty:
        return {"actualizados": 0, "fechas_consultadas": 0}

    for col in ("linea_cierre", "cuota_cierre", "clv_pct", "clv_linea"):
        if col not in df.columns:
            df[col] = float("nan")

    df["_fecha_norm"] = df["fecha"].astype(str).str[:10]
    sin_cierre = df["cuota_cierre"].isna()

    if fechas is not None:
        fechas_obj = sorted({str(f)[:10] for f in fechas})
    else:
        hoy_cdmx = datetime.now(ZONA).date()
        fechas_recientes = {
            (hoy_cdmx - timedelta(days=d)).strftime("%Y-%m-%d")
            for d in range(max(1, incluir_recientes_dias + 1))
        }
        fechas_obj = sorted(set(df.loc[sin_cierre, "_fecha_norm"]) & fechas_recientes)

    if not fechas_obj:
        df.drop(columns=["_fecha_norm"], inplace=True, errors="ignore")
        return {"actualizados": 0, "fechas_consultadas": 0}

    fetch_fn = proveedor_fn or (lambda f: obtener_calendario_y_cuotas_nba(fecha=f, force_refresh=True))
    ahora_utc = datetime.now(timezone.utc)
    actualizados = 0

    for f_str in fechas_obj:
        juegos = fetch_fn(f_str) or []
        if not juegos:
            continue

        by_id: Dict[str, dict] = {}
        by_teams: Dict[tuple, dict] = {}
        for j in juegos:
            ev_id = str(j.get("id_evento") or "").strip()
            if ev_id:
                by_id[ev_id] = j
            k_teams = (
                str(j.get("equipo_visita") or "").strip().lower(),
                str(j.get("equipo_local") or "").strip().lower(),
            )
            by_teams[k_teams] = j

        idxs = df.index[(df["_fecha_norm"] == f_str) & df["cuota_cierre"].isna()]
        for idx in idxs:
            row = df.loc[idx]
            id_raw = str(row.get("id_juego") or "")
            id_base = id_raw.split("_")[0]
            juego = by_id.get(id_base)
            if juego is None:
                k_row = (
                    str(row.get("equipo_visitante") or "").strip().lower(),
                    str(row.get("equipo_local") or "").strip().lower(),
                )
                juego = by_teams.get(k_row)
            if juego is None:
                continue

            # Capturar solo cuando falta <= ventana_min, está en vivo o ya finalizó
            estado_j = str(juego.get("estado") or "").upper()
            ya_iniciado_o_fin = any(k in estado_j for k in ("FINAL", "PROGRESS", "LIVE", "HALFTIME"))
            if not ya_iniciado_o_fin:
                fecha_utc_str = juego.get("fecha_utc")
                if fecha_utc_str:
                    try:
                        dt_ini = datetime.fromisoformat(str(fecha_utc_str).replace("Z", "+00:00"))
                        faltan_min = (dt_ini - ahora_utc).total_seconds() / 60.0
                        if faltan_min > ventana_min:
                            continue
                    except Exception as _exc:
                        logging.getLogger(__name__).debug("Excepción ignorada: %s", _exc)

            mercado = str(row.get("mercado") or "")
            seleccion = str(row.get("seleccion") or "")
            cuota_tomada = parsear_cuota_decimal(row.get("cuota"))
            linea_tomada = _parsear_linea_float(row.get("linea"))

            cuota_cierre_dec: Optional[float] = None
            linea_cierre_val: Optional[float] = None
            clv_linea_val: Optional[float] = None

            if "Moneyline" in mercado:
                es_loc = _seleccion_es_local(seleccion, row.get("equipo_local", ""), row.get("equipo_visitante", ""))
                if es_loc is True:
                    cuota_cierre_dec = parsear_cuota_decimal(juego.get("moneyline_local_dec") or juego.get("moneyline_local"))
                elif es_loc is False:
                    cuota_cierre_dec = parsear_cuota_decimal(juego.get("moneyline_visita_dec") or juego.get("moneyline_visita"))
                if cuota_cierre_dec is None:
                    continue
                linea_cierre_val = 0.0
            elif "Totales" in mercado:
                linea_cierre_val = _parsear_linea_float(juego.get("total_linea"))
                if linea_cierre_val is None:
                    continue  # ESPN ya removió odds tras finalizar; no registrar fallback -110 falso
                sel_up = seleccion.upper()
                if "OVER" in sel_up or "OVER" in mercado.upper():
                    cuota_cierre_dec = parsear_cuota_decimal(juego.get("over_momio"))
                elif "UNDER" in sel_up or "UNDER" in mercado.upper():
                    cuota_cierre_dec = parsear_cuota_decimal(juego.get("under_momio"))
                clv_linea_val = calcular_clv_linea(linea_tomada, linea_cierre_val, seleccion or mercado)
            elif "Spread" in mercado:
                es_loc = _seleccion_es_local(seleccion, row.get("equipo_local", ""), row.get("equipo_visitante", ""))
                if es_loc is True:
                    linea_cierre_val = _parsear_linea_float(juego.get("spread_local_linea"))
                    raw_sp_momio = juego.get("spread_local_momio")
                elif es_loc is False:
                    linea_cierre_val = _parsear_linea_float(juego.get("spread_visita_linea"))
                    raw_sp_momio = juego.get("spread_visita_momio")
                else:
                    raw_sp_momio = None
                if linea_cierre_val is None:
                    continue  # Sin línea real de cierre publicada en ESPN
                cuota_cierre_dec = parsear_cuota_decimal(raw_sp_momio or "-110")
                if linea_tomada is not None:
                    # En spread, una línea más alta es mejor (+5.5 > +4.5; -3.5 > -4.5)
                    clv_linea_val = round(float(linea_tomada) - float(linea_cierre_val), 2)

            if cuota_cierre_dec is None or cuota_cierre_dec <= 1.0:
                continue

            # En mercados con línea (Spread/Totales), si la línea se movió no mezclamos cuotas de líneas distintas
            linea_movida = (clv_linea_val is not None) and (abs(float(clv_linea_val)) > 1e-6)
            clv_c = None if linea_movida else calcular_clv_cuota(cuota_tomada, cuota_cierre_dec)
            df.at[idx, "linea_cierre"] = linea_cierre_val
            df.at[idx, "cuota_cierre"] = round(float(cuota_cierre_dec), 4)
            df.at[idx, "clv_pct"] = round(clv_c * 100.0, 2) if clv_c is not None else None
            df.at[idx, "clv_linea"] = clv_linea_val
            actualizados += 1

    df.drop(columns=["_fecha_norm"], inplace=True, errors="ignore")
    if actualizados > 0:
        for col in ("linea_cierre", "cuota_cierre", "clv_pct", "clv_linea"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.to_parquet(p_parq, index=False)
        if p_csv is not None:
            df.to_csv(p_csv, index=False)
        log.info(f"🔒 CLV Partidos NBA capturado: {actualizados} picks actualizados en {len(fechas_obj)} fecha(s).")

    return {"actualizados": actualizados, "fechas_consultadas": len(fechas_obj)}


def sincronizar_cierres_a_historial_props(
    ruta_ledger: Optional[Path] = None,
    ruta_parquet: Optional[Path] = None,
    ruta_csv: Optional[Path] = None,
) -> int:
    """Propaga eventos CIERRE del ledger criptográfico hacia `historial_props_nba.parquet`."""
    import json
    from core.clv import calcular_clv_cuota, calcular_clv_linea
    from nba.auditoria_publica import LEDGER
    from nba.evaluar_props import RUTA_HISTORIAL_PROPS_CSV, RUTA_HISTORIAL_PROPS_PARQUET
    from nba.servicio_bovada_props import _limpiar_nombre_jugador

    p_led = ruta_ledger or LEDGER
    p_parq = ruta_parquet or RUTA_HISTORIAL_PROPS_PARQUET
    p_csv = ruta_csv or RUTA_HISTORIAL_PROPS_CSV
    if not p_led.exists() or not p_parq.exists():
        return 0

    picks_map: Dict[str, dict] = {}
    cierres_map: Dict[str, dict] = {}
    for linea in p_led.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        try:
            ev = json.loads(linea)
        except Exception:
            continue
        if ev.get("tipo") == "PICK":
            picks_map[ev["pick_id"]] = ev.get("payload", {})
        elif ev.get("tipo") == "CIERRE":
            cierres_map[ev["pick_id"]] = ev.get("payload", {})

    if not cierres_map:
        return 0

    by_key: Dict[tuple, dict] = {}
    for pid, c_pay in cierres_map.items():
        p_pay = picks_map.get(pid)
        if not p_pay:
            continue
        k = (
            str(p_pay.get("fecha", ""))[:10],
            _limpiar_nombre_jugador(str(p_pay.get("player_name") or "")).lower(),
            str(p_pay.get("market") or "").strip(),
        )
        by_key[k] = {**c_pay, "pick_type": p_pay.get("pick_type", "")}

    df = pd.read_parquet(p_parq)
    if df.empty:
        return 0

    for col in ("linea_cierre", "cuota_cierre", "clv_pct", "clv_linea"):
        if col not in df.columns:
            df[col] = float("nan")

    actualizados = 0
    for idx, row in df.iterrows():
        if pd.notna(row.get("cuota_cierre")) and float(row.get("clv_pct") or 0.0) != 0.0:
            continue
        k = (
            str(row.get("fecha", ""))[:10],
            _limpiar_nombre_jugador(str(row.get("jugador") or "")).lower(),
            str(row.get("mercado") or "").strip(),
        )
        info = by_key.get(k)
        if not info:
            continue
        c_cierre = info.get("cuota_cierre")
        l_cierre = info.get("linea_cierre")
        if c_cierre is None:
            continue
        cuota_tom = row.get("cuota_apertura") if pd.notna(row.get("cuota_apertura")) else row.get("cuota")
        linea_tom = row.get("linea_apertura") if pd.notna(row.get("linea_apertura")) else row.get("linea")
        clv_l = info.get("clv_linea")
        if clv_l is None:
            clv_l = calcular_clv_linea(linea_tom, l_cierre, str(row.get("seleccion") or info.get("pick_type", "")))
        linea_movida = (clv_l is not None) and (abs(float(clv_l)) > 1e-6)
        if linea_movida:
            clv_c = None
        else:
            clv_c = info.get("clv_pct")
            if clv_c is None:
                c_calc = calcular_clv_cuota(cuota_tom, c_cierre)
                clv_c = round(c_calc * 100.0, 2) if c_calc is not None else None
        df.at[idx, "linea_cierre"] = l_cierre
        df.at[idx, "cuota_cierre"] = c_cierre
        df.at[idx, "clv_pct"] = clv_c
        df.at[idx, "clv_linea"] = clv_l
        actualizados += 1

    if actualizados > 0:
        for col in ("linea_cierre", "cuota_cierre", "clv_pct", "clv_linea"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.to_parquet(p_parq, index=False)
        if p_csv is not None:
            df.to_csv(p_csv, index=False)
        log.info(f"🔄 Sincronizados {actualizados} cierres CLV del ledger hacia historial_props_nba.")
    return actualizados


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Captura de cierres NBA (Props + Partidos)")
    parser.add_argument("--una-vez", action="store_true", help="Ejecuta una sola revisión y sale")
    parser.add_argument("--ventana-min", type=float, default=VENTANA_MIN, help="Minutos antes del juego para capturar")
    args = parser.parse_args()

    cap, avi = set(), set()
    if args.una_vez:
        log.info(f"Modo ejecución única (ventana: {args.ventana_min} min)")
        ciclo(cap, avi, ventana_min=args.ventana_min)
        sincronizar_cierres_a_historial_props()
        capturar_cierres_partidos_nba(ventana_min=args.ventana_min)
        sys.exit(0)

    log.info("Capturador de cierres continuo activo (Ctrl+C para salir)")
    while True:
        try:
            ciclo(cap, avi, ventana_min=args.ventana_min)
            sincronizar_cierres_a_historial_props()
            capturar_cierres_partidos_nba(ventana_min=args.ventana_min)
        except Exception as exc:
            log.error(f"Error en ciclo: {exc}")
        time.sleep(CICLO_SEG)
