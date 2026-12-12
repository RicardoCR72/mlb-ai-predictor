"""Entrada del dashboard principal — Obsidian Quant Terminal."""
import pandas as pd
import streamlit as st
from core import ui_resumen as summary
from core.ui_resumen import count, timestamp, partial_count


def render_home():
    from core.ui_movil import apply_mobile_layout
    from core.ui_controles import state_message

    apply_mobile_layout()
    data = summary.snapshot()

    # Barra de estado y actualización
    r_col1, r_col2 = st.columns([3.4, 1])
    with r_col1:
        st.markdown(
            f'<div style="font-size:0.82rem; color:#9AA4B2; padding-top:0.45rem; font-family:var(--font-mono);">'
            f'📅 <b style="color:#F3F5F9;">{data["today"]}</b> · CDMX &nbsp;|&nbsp; '
            f'Sync: <b style="color:#CBD5E1;">{timestamp(data["at"])}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with r_col2:
        if st.button(
            "🔄 Actualizar",
            key="home_refresh",
            use_container_width=True,
            help="Vuelve a leer los datos guardados. No genera predicciones.",
        ):
            summary.load_snapshot.clear()
            st.cache_data.clear()
            st.rerun()

    # KPI Strip principal
    services = data["services"]
    sports = [services[k] for k in ("mlb", "mlb_total", "nfl_totales", "nfl_props", "liga_mx", "nba") if k in services]
    cols = st.columns(3)
    cols[0].metric("Picks disponibles hoy", partial_count(sports, "picks_today"))
    cols[1].metric("Pendientes de liquidar", partial_count(sports, "pending"))
    cols[2].metric(
        "Partidos hoy",
        partial_count([services[k] for k in ("mlb", "nfl_totales", "liga_mx", "nba") if k in services], "games_today"),
    )

    # 1. Top Picks Candado (+EV)
    from core.ui_top_picks import render_top_picks_section
    render_top_picks_section()

    # 2. Tus Deportes (acceso directo prioritario)
    st.markdown(
        '<div class="oq-section-head">'
        '<span class="oq-section-title">🎯 Centros por Deporte</span>'
        '<span class="oq-section-sub">Acceso directo a modelos, props y auditoría</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    all_groups = [
        ("NBA", "🏀", "nba", ["nba"], "pages/4_🏀_NBA.py", True, "TEMPORADA 2026-27", "#F97316"),
        ("NFL", "🏈", "nfl_totales", ["nfl_totales", "nfl_props"], "pages/2_🏈_NFL.py", True, "TEMPORADA ACTIVA", "#84CC16"),
        ("Fútbol", "⚽", "liga_mx", ["liga_mx"], "pages/3_⚽_Futbol.py", True, "8 LIGAS MUNDIALES", "#10B981"),
        ("MLB", "⚾", "mlb", ["mlb", "mlb_total"], "pages/1_⚾_MLB.py", False, "OFFSEASON 2026", "#687385"),
    ]
    groups = [g for g in all_groups if g[2] in services]
    with st.container(key="home_sports"):
        for col, (name, icon, calendar_key, keys, page, activo, badge_temporada, accent) in zip(
            st.columns(len(groups) or 1), groups
        ):
            with col, st.container(border=True, height="stretch", key="home_sport_" + calendar_key):
                if activo:
                    st.markdown(
                        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">'
                        f'<span style="font-size:1.05rem; font-weight:800; color:#F3F5F9;">{icon} {name}</span>'
                        f'<span style="background:rgba(16,185,129,0.12); color:{accent}; border:1px solid {accent}44; '
                        f'padding:0.14rem 0.48rem; border-radius:999px; font-weight:750; font-size:0.64rem; letter-spacing:0.05em;">{badge_temporada}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.metric("Partidos hoy", count(services[calendar_key]["games_today"]))
                    for key in keys:
                        item = services[key]
                        label = item["label"].split(" · ")[-1]
                        p_today = count(item["picks_today"])
                        t_last = timestamp(item["last_data"], key == "mlb", key in ("mlb_total", "liga_mx", "nba"))
                        st.markdown(
                            f'<div class="sport-market-chip">'
                            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                            f'<b style="color:#F3F5F9; font-size:0.8rem;">{label}</b>'
                            f'<span class="sport-chip-badge">{p_today} picks</span>'
                            f'</div>'
                            f'<div style="font-size:0.68rem; color:#687385; margin-top:0.2rem; font-family:var(--font-mono);">Sync · {t_last}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    if any(services[key]["errors"] for key in keys):
                        st.caption("Información parcial · actualiza este deporte.")
                    st.page_link(page, label=f"Abrir {name} →", use_container_width=True)
                else:
                    st.markdown(
                        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">'
                        f'<span style="font-size:1.05rem; font-weight:800; color:#9AA4B2;">{icon} {name}</span>'
                        f'<span style="background:rgba(104,115,133,0.15); color:#9AA4B2; border:1px solid rgba(104,115,133,0.3); '
                        f'padding:0.14rem 0.48rem; border-radius:999px; font-weight:750; font-size:0.64rem;">{badge_temporada}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.metric("Estado", "Concluida")
                    st.markdown(
                        '<div class="sport-market-chip">'
                        '<div style="color:#CBD5E1; font-size:0.76rem; font-weight:700;">Temporada 2026 Auditada</div>'
                        '<div style="color:#22C55E; font-size:0.84rem; font-weight:800; margin-top:0.15rem; font-family:var(--font-mono);">+7.53u · 57.8% WR</div>'
                        '<div style="font-size:0.68rem; color:#687385; margin-top:0.2rem;">Regreso Spring Training 2027</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    st.page_link(page, label="Auditoría MLB →", use_container_width=True)

    # 3. Agenda Deportiva
    st.markdown(
        '<div class="oq-section-head">'
        '<span class="oq-section-title">🗓️ Agenda · Hoy primero</span>'
        '<span class="oq-section-sub">Próximos encuentros ordenados por prioridad</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    games = []
    for source, sport in [("nba", "NBA"), ("nfl_totales", "NFL"), ("liga_mx", "Fútbol"), ("mlb", "MLB")]:
        if source in services:
            games.extend(dict(Deporte=sport, **g) for g in services[source].get("games", []))
    if games:
        calendar = pd.DataFrame(games)
        sport_prio = {"NBA": 0, "NFL": 1, "Fútbol": 2, "Liga MX": 2, "MLB": 3}
        calendar["prio"] = calendar["Deporte"].map(lambda s: sport_prio.get(s, 99))
        calendar = calendar.sort_values(["Fecha", "prio", "Partido"]).drop(columns=["prio"])
        dates = pd.to_datetime(calendar.Fecha, errors="coerce").dt.date
        n_today = int(dates.eq(pd.Timestamp(data["today"]).date()).sum())
        st.caption(f"{n_today} partidos pendientes hoy · {len(calendar)} en agenda disponible.")
        from core.ui_agenda import render_agenda
        render_agenda(calendar)
    else:
        state_message("No hay próximos partidos disponibles en los calendarios consultados.")

    # 4. Tarjeta de Rendimiento Global
    with st.container(key="home_tools"):
        with st.container(border=True, key="home_performance_card"):
            c_p1, c_p2 = st.columns([3, 1])
            with c_p1:
                st.markdown(
                    '<div>'
                    '<span class="perf-tag-badge">AUDITORÍA Y VALIDACIÓN</span>'
                    '<h3 style="margin:0.4rem 0 0.15rem; font-size:1.15rem; font-weight:800; color:#F3F5F9;">📊 Rendimiento Global OVERDOG AI</h3>'
                    '<p style="margin:0; font-size:0.83rem; color:#9AA4B2;">Curva de bankroll, ROI verificado, CLV y comparación estadística de todos los modelos.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            with c_p2:
                st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
                st.page_link("pages/5_📊_Rendimiento.py", label="Abrir Rendimiento →", use_container_width=True)
