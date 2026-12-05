"""Pruebas unitarias para el filtro automático Top 5 de máxima confianza y +EV."""
from __future__ import annotations

import pandas as pd

from core.filtro_top5 import (
    TOP_N_PICKS,
    etiqueta_top,
    filtrar_historial_top5,
    filtrar_top5_dataframe,
    filtrar_top5_picks_dict,
)
from nba.predecir_props import seleccionar_top_props_diarios


def test_filtrar_top5_picks_dict_excluye_neutrales_y_limita_a_5():
    """Debe excluir NEUTRAL/LONGSHOT/SIN VALOR/ev<=0/prob baja y devolver máximo 5 ordenados."""
    items = [
        {"id": f"G{i}", "conf": "ALTA", "prob": 0.55 + i * 0.005, "ev": 4.0 + i}
        for i in range(8)
    ]
    items.extend([
        {"id": "NEUT", "conf": "NEUTRAL", "prob": 0.70, "ev": 15.0},
        {"id": "PASS1", "conf": "PASS", "prob": 0.65, "ev": 12.0},
        {"id": "LONG", "conf": "LONGSHOT", "prob": 0.35, "ev": 25.0},
        {"id": "NEG", "conf": "ALTA", "prob": 0.62, "ev": -1.5},
        {"id": "LOWP", "conf": "MEDIA", "prob": 0.49, "ev": 5.0},
        {"id": "MED1", "conf": "MEDIA", "prob": 0.68, "ev": 20.0},
    ])

    top = filtrar_top5_picks_dict(
        items,
        get_conf=lambda x: x["conf"],
        get_prob=lambda x: x["prob"],
        get_ev=lambda x: x["ev"],
        get_id_unico=lambda x: x["id"],
    )

    assert len(top) == TOP_N_PICKS == 5
    ids = {x["id"] for x in top}
    assert ids.isdisjoint({"NEUT", "PASS1", "LONG", "NEG", "LOWP", "MED1"})
    # Todos ALTA y ordenados descendentemente por probabilidad
    assert all(x["conf"] == "ALTA" for x in top)
    probs = [x["prob"] for x in top]
    assert probs == sorted(probs, reverse=True)


def test_filtrar_top5_dataframe_deduplica_jugador_y_recorta():
    """Debe conservar 1 fila por jugador (la más segura/EV), excluir <=0 y cortar en 5."""
    rows = []
    for i in range(10):
        rows.append({
            "player_name": f"Player_{i % 7}",
            "model_prob": 0.55 + (i % 4) * 0.02,
            "ev_pct": 3.0 + i * 0.5,
            "stars": "⭐⭐⭐",
        })
    rows.append({"player_name": "Neutral_Guy", "model_prob": 0.72, "ev_pct": 12.0, "stars": "⚪"})
    rows.append({"player_name": "Negative_EV", "model_prob": 0.68, "ev_pct": -0.5, "stars": "⭐⭐"})

    df = pd.DataFrame(rows)
    res = filtrar_top5_dataframe(
        df,
        prob_col="model_prob",
        ev_col="ev_pct",
        valid_mask=(df["stars"] != "⚪"),
        dedupe_col="player_name",
        limite=5,
        min_prob=0.54,
        min_ev=0.0,
    )

    assert len(res) == 5
    assert "Neutral_Guy" not in set(res["player_name"])
    assert "Negative_EV" not in set(res["player_name"])
    assert res["player_name"].nunique() == 5
    assert (res["ev_pct"] > 0).all()
    assert (res["model_prob"] >= 0.54).all()


def test_etiqueta_top_sin_estrellas():
    """Las insignias Top no deben contener estrellas ruidosas."""
    for pos in range(1, 6):
        lbl = etiqueta_top(pos)
        assert f"#{pos}" in lbl
        assert "⭐" not in lbl
        assert "⚪" not in lbl


def test_seleccionar_top_props_diarios_top5_y_1_por_jugador():
    """seleccionar_top_props_diarios debe respetar límite 5 por defecto y 1 prop por jugador."""
    rows = []
    for i in range(12):
        rows.append({
            "player_name": f"Jugador_{i // 2}",
            "game": f"A{i % 3} @ B{i % 3}",
            "market": "Total Points" if i % 2 == 0 else "Total Rebounds",
            "pick_type": "UNDER",
            "model_prob": 0.56 + (i % 5) * 0.015,
            "ev_pct": 4.0 + i * 0.4,
            "stars": "⭐⭐⭐",
            "games_played": 15,
            "hit_rate_l5": 0.2,
            "hit_rate_season": 0.3,
            "es_candado": i == 11,
        })
    rows.append({
        "player_name": "Neutro",
        "game": "X @ Y",
        "market": "Total Points",
        "pick_type": "OVER",
        "model_prob": 0.70,
        "ev_pct": 10.0,
        "stars": "⚪",
        "games_played": 20,
        "hit_rate_l5": 0.8,
        "hit_rate_season": 0.8,
        "es_candado": False,
    })

    df_top = seleccionar_top_props_diarios(pd.DataFrame(rows))
    assert len(df_top) == 5
    assert df_top["player_name"].nunique() == 5
    assert "Neutro" not in set(df_top["player_name"])
    assert (df_top["ev_pct"] > 0).all()
    assert (df_top["model_prob"] >= 0.54).all()


def test_seleccionar_top_props_diarios_excluye_asistencias():
    """Total Assists debe quedar excluido del Top 5 oficial automático aunque tenga prob alta."""
    rows = [
        {
            "player_name": "Asistidor Estrella",
            "game": "A @ B",
            "market": "Total Assists",
            "pick_type": "UNDER",
            "model_prob": 0.72,
            "ev_pct": 9.0,
            "stars": "⭐⭐⭐",
            "games_played": 20,
            "hit_rate_l5": 0.0,
            "hit_rate_season": 0.1,
            "es_candado": True,
        }
    ]
    for i in range(6):
        rows.append({
            "player_name": f"Anotador_{i}",
            "game": f"G{i % 3} @ H{i % 3}",
            "market": "Total Points" if i % 2 == 0 else "Total Rebounds",
            "pick_type": "UNDER",
            "model_prob": 0.56 + i * 0.01,
            "ev_pct": 3.0 + i * 0.5,
            "stars": "⭐⭐",
            "games_played": 15,
            "hit_rate_l5": 0.2,
            "hit_rate_season": 0.3,
            "es_candado": False,
        })

    df_top = seleccionar_top_props_diarios(pd.DataFrame(rows))
    assert len(df_top) == 5
    assert "Total Assists" not in set(df_top["market"])
    assert "Asistidor Estrella" not in set(df_top["player_name"])


def test_filtrar_historial_top5_por_mercado_y_global():
    """Verifica el filtro Top 5 en historial consolidado por pilar y global diario."""
    rows = []
    for pilar, mercado in [
        ("Moneyline", "Moneyline"),
        ("Totales", "Totales (OVER)"),
        ("Spread", "Spread"),
    ]:
        for i in range(8):
            rows.append({
                "fecha_str": "2026-11-27",
                "pilar": pilar,
                "mercado": mercado,
                "seleccion": f"{pilar}_{i}",
                "jugador": None,
                "cuota": 1.91,
                "probabilidad": 0.54 + i * 0.01,
                "ev_pct": round((0.54 + i * 0.01) * 1.91 * 100 - 100, 1),
                "confianza": "ALTA" if i >= 5 else "MEDIA",
                "stars": "⭐⭐⭐",
                "resultado": "GANADA" if i % 2 == 0 else "PERDIDA",
            })

    # Neutral en partidos no debe entrar
    rows.append({
        "fecha_str": "2026-11-27",
        "pilar": "Moneyline",
        "mercado": "Moneyline",
        "seleccion": "NEUTRAL_ML",
        "jugador": None,
        "cuota": 1.91,
        "probabilidad": 0.70,
        "ev_pct": 12.0,
        "confianza": "NEUTRAL",
        "stars": "⚪",
        "resultado": "GANADA",
    })

    # Props: 7 validos + 1 Total Assists que debe quedar fuera + 1 jugador duplicado
    for i in range(7):
        rows.append({
            "fecha_str": "2026-11-27",
            "pilar": "Props de Jugadores",
            "mercado": "Total Points" if i < 6 else "Total Rebounds",
            "seleccion": f"Jugador_{i % 6} OVER 10.5",
            "jugador": f"Jugador_{i % 6}",
            "cuota": 1.95,
            "probabilidad": 0.55 + i * 0.01,
            "ev_pct": 4.0 + i * 0.5,
            "confianza": "ALTA",
            "stars": "⭐⭐⭐",
            "resultado": "GANADA",
        })
    rows.append({
        "fecha_str": "2026-11-27",
        "pilar": "Props de Jugadores",
        "mercado": "Total Assists",
        "seleccion": "Asistidor UNDER 1.5",
        "jugador": "Asistidor",
        "cuota": 1.75,
        "probabilidad": 0.68,
        "ev_pct": 8.0,
        "confianza": "ALTA",
        "stars": "⭐⭐⭐",
        "resultado": "PERDIDA",
    })

    df_hist = pd.DataFrame(rows)

    df_merc = filtrar_historial_top5(df_hist, modo="top5_mercado", limite=5)
    assert len(df_merc) == 20  # 5 x 4 pilares
    assert df_merc.groupby("pilar").size().to_dict() == {
        "Moneyline": 5,
        "Props de Jugadores": 5,
        "Spread": 5,
        "Totales": 5,
    }
    assert "Total Assists" not in set(df_merc["mercado"])
    assert "NEUTRAL_ML" not in set(df_merc["seleccion"])
    assert df_merc[df_merc["pilar"] == "Props de Jugadores"]["jugador"].nunique() == 5
    assert set(df_merc["ranking_top"]).issubset({etiqueta_top(i) for i in range(1, 6)})

    df_glob = filtrar_historial_top5(df_hist, modo="top5_global", limite=5)
    assert len(df_glob) == 5
    assert list(df_glob["ranking_top"]) == [etiqueta_top(i) for i in range(1, 6)]


def test_filtrar_historial_top5_respeta_ranking_top_oficial_props():
    """En modo top5_mercado, Props debe respetar el orden oficial (#1..#5) aunque difiera de prob pura."""
    rows = [
        {
            "fecha_str": "2026-12-02",
            "pilar": "Props de Jugadores",
            "mercado": "Total Points",
            "seleccion": "Jugador_Oficial_1 OVER 15.5",
            "jugador": "Jugador_Oficial_1",
            "cuota": 1.95,
            "probabilidad": 0.549,
            "ev_pct": 8.5,
            "confianza": "ALTA",
            "stars": "⭐⭐⭐",
            "resultado": "PENDIENTE",
            "ranking_top_oficial": 1,
        },
        {
            "fecha_str": "2026-12-02",
            "pilar": "Props de Jugadores",
            "mercado": "Total Rebounds",
            "seleccion": "Jugador_Oficial_2 OVER 5.5",
            "jugador": "Jugador_Oficial_2",
            "cuota": 1.91,
            "probabilidad": 0.555,
            "ev_pct": 7.0,
            "confianza": "ALTA",
            "stars": "⭐⭐⭐",
            "resultado": "PENDIENTE",
            "ranking_top_oficial": 2,
        },
        {
            "fecha_str": "2026-12-02",
            "pilar": "Props de Jugadores",
            "mercado": "Total PR",
            "seleccion": "Jugador_Sin_Rank OVER 12.5",
            "jugador": "Jugador_Sin_Rank",
            "cuota": 1.91,
            "probabilidad": 0.620,
            "ev_pct": 9.5,
            "confianza": "ALTA",
            "stars": "⭐⭐⭐",
            "resultado": "PENDIENTE",
            "ranking_top_oficial": None,
        },
    ]
    res = filtrar_historial_top5(pd.DataFrame(rows), modo="top5_mercado", limite=2)
    assert list(res["jugador"]) == ["Jugador_Oficial_1", "Jugador_Oficial_2"]
    assert list(res["ranking_top"]) == [etiqueta_top(1), etiqueta_top(2)]


def test_fusionar_historial_props_sincroniza_pendientes_y_protege_liquidados():
    """Actualiza el Top 5 PENDIENTE de hoy sin duplicar corridas y jamás toca días liquidados."""
    from nba.evaluar_props import _fusionar_historial_props_con_nuevas

    df_ex = pd.DataFrame([
        # Día liquidado (inmutable)
        {
            "fecha_str": "2026-12-01", "jugador": "Ayer_1", "mercado": "Total Points",
            "linea_apertura": 10.5, "cuota_apertura": 1.91, "resultado": "GANADA",
            "registrado_en": "2026-12-01T04:30:00-06:00", "actualizado_en": "2026-12-01T23:00:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 1,
        },
        # Hoy (4:30 AM, PENDIENTE): Hoy_Comun sigue en la tarde, Hoy_Viejo sale del Top 5
        {
            "fecha_str": "2026-12-02", "jugador": "Hoy_Comun", "mercado": "Total Rebounds",
            "linea_apertura": 4.5, "cuota_apertura": 1.95, "resultado": "PENDIENTE",
            "registrado_en": "2026-12-02T04:30:00-06:00", "actualizado_en": "2026-12-02T04:30:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 1,
        },
        {
            "fecha_str": "2026-12-02", "jugador": "Hoy_Viejo", "mercado": "Total Points",
            "linea_apertura": 18.5, "cuota_apertura": 1.90, "resultado": "PENDIENTE",
            "registrado_en": "2026-12-02T04:30:00-06:00", "actualizado_en": "2026-12-02T04:30:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 2,
        },
    ])

    df_nv = pd.DataFrame([
        {
            "fecha_str": "2026-12-02", "jugador": "Hoy_Nuevo", "mercado": "Total PR",
            "linea_apertura": 20.5, "cuota_apertura": 1.92, "resultado": "PENDIENTE",
            "registrado_en": "2026-12-02T18:00:00-06:00", "actualizado_en": "2026-12-02T18:00:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 1,
        },
        {
            "fecha_str": "2026-12-02", "jugador": "Hoy_Comun", "mercado": "Total Rebounds",
            "linea_apertura": 5.5, "cuota_apertura": 1.85, "resultado": "PENDIENTE",
            "registrado_en": "2026-12-02T18:00:00-06:00", "actualizado_en": "2026-12-02T18:00:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 2,
        },
    ])

    res = _fusionar_historial_props_con_nuevas(df_ex, df_nv)
    hoy = res[res["fecha_str"] == "2026-12-02"]
    ayer = res[res["fecha_str"] == "2026-12-01"]

    assert len(ayer) == 1 and ayer.iloc[0]["jugador"] == "Ayer_1"
    assert set(hoy["jugador"]) == {"Hoy_Nuevo", "Hoy_Comun"}
    assert "Hoy_Viejo" not in set(hoy["jugador"])
    # Preserva línea de apertura original (4.5) y actualiza ranking oficial a 2
    fila_comun = hoy[hoy["jugador"] == "Hoy_Comun"].iloc[0]
    assert fila_comun["linea_apertura"] == 4.5
    assert int(fila_comun["ranking_top_oficial"]) == 2

    # Caso jornada ya liquidada (ej. corrida nocturna con juegos tardíos/en vivo):
    # NO debe inyectar nuevos props en una fecha que ya tiene resultados liquidados.
    df_tardio = pd.DataFrame([
        {
            "fecha_str": "2026-12-01", "jugador": "Intruso_En_Vivo", "mercado": "Total Points",
            "linea_apertura": 27.5, "cuota_apertura": 2.00, "resultado": "PENDIENTE",
            "registrado_en": "2026-12-01T21:30:00-06:00", "actualizado_en": "2026-12-01T21:30:00-06:00",
            "es_top5_oficial": True, "ranking_top_oficial": 1,
        },
    ])
    res_protegido = _fusionar_historial_props_con_nuevas(res, df_tardio)
    ayer_post = res_protegido[res_protegido["fecha_str"] == "2026-12-01"]
    assert "Intruso_En_Vivo" not in set(ayer_post["jugador"])
    assert list(ayer_post["jugador"]) == ["Ayer_1"]
