"""Análisis de modelos guardados, separado de las vistas operativas por deporte."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from core.db import get_db_connection
from core.infrastructure.queries import rows
from core.ui_controles import state_message,roi_sample
from core.ui_rendimiento_diseno import performance_filters,safe_select
from core.ui_graficas_claras import render_visual_performance,render_weekly_roi
from core.modelos_legibles import model_names,label_models
from core.ui_comparador import load_comparison,render_comparison
from core.comparador import comparison

ROOT=Path(__file__).resolve().parents[1]


def weekly_summary(frame):
    """Semanas NFL oficiales cuando existen; semanas ISO para otros deportes."""
    f=frame[frame.resultado.isin(['GANADA','PERDIDA','PUSH'])].copy()
    if f.empty:return pd.DataFrame()
    date=pd.to_datetime(f.fecha,errors='coerce')
    iso=date.dt.isocalendar()
    default=iso.year.astype('string')+' · ISO '+iso.week.astype('string').str.zfill(2)
    f['Semana']=f.get('semana_nfl',pd.Series(index=f.index,dtype='object')).fillna(default)
    f['Ganadas']=f.resultado.eq('GANADA').astype(int)
    f['Perdidas']=f.resultado.eq('PERDIDA').astype(int)
    f['Push']=f.resultado.eq('PUSH').astype(int)
    groups=['deporte','mercado','modelo_visible','procedencia','Semana']
    out=f.groupby(groups,dropna=False).agg(Picks=('resultado','size'),Ganadas=('Ganadas','sum'),
        Perdidas=('Perdidas','sum'),Push=('Push','sum'),Muestra_ROI=('unidades','count'),
        Unidades=('unidades',lambda s:s.sum(min_count=1))).reset_index()
    out['Acierto (%)']=100*out.Ganadas/(out.Ganadas+out.Perdidas).replace(0,np.nan)
    out['ROI (%)']=100*out.Unidades/out.Muestra_ROI.replace(0,np.nan)
    return out


@st.cache_data(ttl=120)
def nfl_games():
    conn=None
    try:
        conn=get_db_connection()
        return rows(conn,'SELECT id_juego,temporada,semana FROM nfl_juegos')
    except Exception:return pd.DataFrame()
    finally:
        if conn is not None:conn.close()


@st.cache_data(ttl=120)
def audit_history():
    conn=None
    try:
        conn=get_db_connection()
        frame=rows(conn,'''SELECT p.*,j.temporada AS season,j.semana AS week,j.fecha AS gameday,
            j.equipo_local AS home_team,j.equipo_visitante AS away_team,ju.nombre AS player_name
            FROM nfl_proyecciones_props p JOIN nfl_juegos j ON j.id_juego=p.id_juego
            JOIN nfl_jugadores ju ON ju.id_jugador=p.id_jugador
            ORDER BY p.actualizado_en DESC,p.id_proyeccion DESC''')
        from nfl.publicaciones_props import attach_publications
        return pd.DataFrame(attach_publications(conn,frame.to_dict('records'))) if not frame.empty else frame
    except Exception:return pd.DataFrame()
    finally:
        if conn is not None:conn.close()


def render_overview():
    frame,errors=load_comparison()
    if errors:state_message('Algunas fuentes no están disponibles. Se muestran los registros que pudieron consultarse.',kind='offline')
    if frame.empty:state_message('Aún no hay picks guardados para analizar.');return
    frame=label_models(frame,model_names(frame))
    games=nfl_games()
    if not games.empty:
        mapping={str(r.id_juego):f'{r.temporada} · NFL {int(r.semana):02}' for r in games.itertuples() if pd.notna(r.semana)}
        from nfl.ui_rendimiento_total import fecha_a_semana_nfl
        frame['semana_nfl']=[
            (mapping.get(str(r.identidad).split('|')[0]) or (
                f'{r.Temporada} · NFL {fecha_a_semana_nfl(r.fecha):02}' if fecha_a_semana_nfl(r.fecha) else None
            )) if r.deporte=='NFL' else None
            for r in frame.itertuples()
        ]
    cols=st.columns(2)
    with cols[0]:
        sport_options = ['Todos'] + sorted(frame.deporte.unique())
        sport = safe_select('Deporte', sport_options, key='center_sport')
    if sport != 'Todos':
        frame = frame[frame.deporte.eq(sport)]
    with cols[1]:model=safe_select('Modelo',['Todos']+sorted(frame.modelo_visible.unique()),key='center_model')
    if model!='Todos':frame=frame[frame.modelo_visible.eq(model)]
    frame=frame[frame.resultado.isin(['GANADA','PERDIDA','PUSH'])].copy()
    comparison_history=frame.copy()
    frame=performance_filters(frame,'fecha','center',season_col='Temporada',probability_col='probabilidad',
        probability_scale=100,market_col='mercado',result_col='resultado',provenance_col='procedencia')
    if frame.empty:state_message('No hay registros para estos filtros.',kind='filters');return

    # Filtro opcional de picks calificados con Valor Esperado positivo (+EV)
    solo_ev = st.checkbox("🔥 Solo picks Calificados (+EV)", key="center_solo_ev")
    if solo_ev:
        from core.ui_boleta import parsear_cuota_decimal
        def _calc_ev_centro(row):
            p = float(row.get('probabilidad', 0.5) or 0.5)
            if p > 1.0:
                p = p / 100.0
            c = parsear_cuota_decimal(row.get('cuota'))
            return (p * c - 1.0) * 100.0 if (c > 1.0 and p > 0) else -100.0

        ev_vals = frame.apply(_calc_ev_centro, axis=1)
        frame = frame[ev_vals > 0.0].copy()
        st.caption("🔥 Mostrando únicamente picks auditados con **Valor Esperado positivo (+EV)**. Se descartan apuestas en la Zona Muerta o sin margen probabilístico.")
        if frame.empty:state_message('No hay registros con Valor Esperado positivo (+EV) para estos filtros.',kind='filters');return
    settled=frame
    decided=settled[settled.resultado.isin(['GANADA','PERDIDA'])]
    known=settled[np.isfinite(pd.to_numeric(settled.unidades,errors='coerce'))]
    profit=known.unidades.sum();n=len(known)
    metrics=st.columns(4)
    metrics[0].metric('Picks evaluados',len(settled))
    metrics[1].metric('Acierto',f'{decided.resultado.eq("GANADA").mean():.1%}' if len(decided) else 'N/D')
    metrics[2].metric('Unidades',f'{profit:+.2f} u' if n else 'N/D')
    metrics[3].metric('ROI',f'{100*profit/n:+.1f}%' if n else 'N/D')
    st.caption('Simulación de 1 u por pick. Los resultados agregados dependen de los mercados y versiones seleccionados; no son apuestas realizadas.')
    roi_sample(n)
    render_visual_performance(frame,date_col='fecha',profit_col='unidades',result_col='resultado',
        group_cols=('deporte','mercado','modelo_visible','procedencia'),key='center_visual')
    week=weekly_summary(frame)
    render_weekly_roi(week)
    from core.comparacion_periodos import render as render_period_comparison
    render_period_comparison(comparison_history)
    with st.expander('Balance y equivalencia en pesos'):
        st.write(f'✅ {int(settled.resultado.eq("GANADA").sum())} ganadas · ❌ {int(settled.resultado.eq("PERDIDA").sum())} perdidas · {int(settled.resultado.eq("PUSH").sum())} push')
        value=st.number_input('Valor ilustrativo de 1 u (MXN)',min_value=1.0,value=100.0,step=10.0,key='center_unit')
        if n:
            st.write(f'Importe simulado: ${n*value:,.2f} MXN · Beneficio simulado: ${profit*value:+,.2f} MXN')
        st.caption('Conversión local ilustrativa; no guarda movimientos ni modifica las métricas del modelo.')
    with st.expander('Análisis por mercado y semana'):
        comp_df = comparison(frame)
        comp_cfg = {
            'Deporte': st.column_config.TextColumn('Deporte', width='small'),
            'Mercado': st.column_config.TextColumn('Mercado', width='medium'),
            'Modelo': st.column_config.TextColumn('Modelo', width='medium'),
            'Procedencia': st.column_config.TextColumn('Procedencia', width='medium'),
            'Picks evaluados': st.column_config.NumberColumn('Picks', format='%d', help='Picks totales evaluados'),
            'Picks con beneficio conocido': st.column_config.NumberColumn('Con Cuota', format='%d', help='Picks con ROI medible'),
            'Acierto (%)': st.column_config.ProgressColumn('Acierto (%)', format='%.1f%%', min_value=0, max_value=100),
            'Unidades': st.column_config.NumberColumn('Unidades (u)', format='%+.2f u'),
            'ROI (%)': st.column_config.NumberColumn('ROI (%)', format='%+.1f%%'),
        }
        st.dataframe(comp_df, hide_index=True, width='stretch', column_config=comp_cfg)
        if not week.empty:
            week_cfg = {
                'Semana': st.column_config.TextColumn('Semana 📅', width='medium'),
                'Picks': st.column_config.NumberColumn('Picks', format='%d'),
                'Ganadas': st.column_config.NumberColumn('Ganadas ✅', format='%d'),
                'Perdidas': st.column_config.NumberColumn('Perdidas ❌', format='%d'),
                'Push': st.column_config.NumberColumn('Push ↔', format='%d'),
                'Acierto (%)': st.column_config.ProgressColumn('Acierto (%)', format='%.1f%%', min_value=0, max_value=100),
                'Unidades': st.column_config.NumberColumn('Unidades (u)', format='%+.2f u'),
                'ROI (%)': st.column_config.NumberColumn('ROI (%)', format='%+.1f%%'),
                'Muestra_ROI': st.column_config.NumberColumn('Con Cuota', format='%d'),
            }
            st.dataframe(week, hide_index=True, width='stretch', column_config=week_cfg)
            st.download_button('Descargar análisis semanal', week.to_csv(index=False), 'rendimiento_semanal.csv', 'text/csv')
        st.caption('NFL usa su semana oficial cuando está disponible. Para otros deportes se indica la semana ISO. Versiones y procedencias permanecen separadas.')
    with st.expander('Explorar umbrales históricos'):
        st.caption('Exploración descriptiva: elegir el umbral con mayor ROI en estos mismos datos no valida su rendimiento futuro.')
        if st.button('Calcular sensibilidad a la confianza',key='center_threshold'):
            output=[]
            for threshold in range(0,96,5):
                selected=frame[frame.probabilidad.ge(threshold/100)]
                stats=comparison(selected)
                if not stats.empty:stats['Confianza mínima (%)']=threshold;output.append(stats)
            if output:
                result=pd.concat(output,ignore_index=True)
                thresh_cfg = {
                    'Confianza mínima (%)': st.column_config.NumberColumn('Confianza Mínima', format='%d%%'),
                    'Deporte': st.column_config.TextColumn('Deporte', width='small'),
                    'Mercado': st.column_config.TextColumn('Mercado', width='medium'),
                    'Modelo': st.column_config.TextColumn('Modelo', width='medium'),
                    'Picks evaluados': st.column_config.NumberColumn('Picks', format='%d'),
                    'Picks con beneficio conocido': st.column_config.NumberColumn('Con Cuota', format='%d'),
                    'Acierto (%)': st.column_config.ProgressColumn('Acierto (%)', format='%.1f%%', min_value=0, max_value=100),
                    'Unidades': st.column_config.NumberColumn('Unidades (u)', format='%+.2f u'),
                    'ROI (%)': st.column_config.NumberColumn('ROI (%)', format='%+.1f%%'),
                }
                st.dataframe(result, hide_index=True, width='stretch', column_config=thresh_cfg)
                st.download_button('Descargar umbrales', result.to_csv(index=False), 'umbrales_historicos.csv', 'text/csv')
    with st.expander('Datos de la muestra'):
        sample_cfg = {
            'fecha': st.column_config.TextColumn('Fecha', width='small'),
            'deporte': st.column_config.TextColumn('Deporte', width='small'),
            'mercado': st.column_config.TextColumn('Mercado', width='medium'),
            'modelo_visible': st.column_config.TextColumn('Modelo', width='medium'),
            'resultado': st.column_config.TextColumn('Resultado', width='small'),
            'probabilidad': st.column_config.NumberColumn('Probabilidad', format='%.1%'),
            'cuota': st.column_config.NumberColumn('Cuota', format='%.2f'),
            'unidades': st.column_config.NumberColumn('Unidades', format='%+.2f u'),
            'semana_nfl': st.column_config.TextColumn('Semana NFL', width='small'),
        }
        st.dataframe(frame, hide_index=True, width='stretch', column_config=sample_cfg)
        st.download_button('Descargar rendimiento filtrado', frame.to_csv(index=False), 'rendimiento_filtrado.csv', 'text/csv')


def render_audit():
    history=audit_history()
    if history.empty:state_message('La auditoría NFL estará disponible cuando haya datos guardados de props.');return
    picks=history[history.estado_pick.isin(['CANDIDATO','REVISAR LESION']) & history.resultado_pick.isin(['GANADA','PERDIDA','PUSH'])].copy()
    picks=picks.drop_duplicates(['id_juego','id_jugador','tipo_prop','modelo_version'])
    version=safe_select('Versión de props',sorted(picks.modelo_version.dropna().astype(str).unique()),key='center_audit_model') if not picks.empty else None
    if version is not None:
        picks=picks[picks.modelo_version.eq(version)]
        history=history[history.modelo_version.eq(version)]
    picks=performance_filters(picks,'gameday','center_audit',season_col='season',probability_col='probabilidad_pick',probability_scale=100,
        result_col='resultado_pick',week_col='week')
    from core.auditoria_nfl import render_receiving_audit
    render_receiving_audit(picks,history)


def render_liga_validation():
    folder=ROOT/'futbol_liga_mx'
    try:report=json.loads((folder/'modelos/metricas.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):state_message('Las métricas de validación de Liga MX no están disponibles.',kind='offline');return
    st.subheader('Validación del modelo Liga MX')
    st.caption('Confirmación histórica 2024–25. Estas métricas no representan apuestas publicadas en vivo ni un ROI con cuotas reales.')
    records=[]
    for kind,label in [('calibrated','Modelo calibrado'),('baseline','Baseline')]:
        item=report.get('confirmation',{}).get(kind,{})
        if item:records.append(dict(Modelo=label,Partidos=item.get('n'),Brier=item.get('brier'),Logloss=item.get('logloss'),
                                     Probabilidad_media=item.get('prob_media'),Tasa_real_over=item.get('real_over')))
    rec_cfg = {
        'Modelo': st.column_config.TextColumn('Modelo', width='medium'),
        'Partidos': st.column_config.NumberColumn('Partidos', format='%d'),
        'Brier': st.column_config.NumberColumn('Brier Score', format='%.4f', help='Menor puntaje indica mejor calibración'),
        'Logloss': st.column_config.NumberColumn('Log-Loss', format='%.4f'),
        'Probabilidad_media': st.column_config.ProgressColumn('Prob. Media', format='%.1%', min_value=0.0, max_value=1.0),
        'Tasa_real_over': st.column_config.ProgressColumn('Tasa Real Over', format='%.1%', min_value=0.0, max_value=1.0),
    }
    st.dataframe(pd.DataFrame(records), hide_index=True, width='stretch', column_config=rec_cfg)
    with st.expander('Metodología y muestra de validación'):
        st.json(report)
    coverage=report.get('coverage',{})
    if coverage:
        table=pd.DataFrame(list(coverage.items()),columns=['Temporada','Partidos'])
        st.bar_chart(table.set_index('Temporada'),color='#10B981')
        cov_cfg = {
            'Temporada': st.column_config.TextColumn('Temporada', width='medium'),
            'Partidos': st.column_config.NumberColumn('Partidos Analizados', format='%d')
        }
        st.dataframe(table, hide_index=True, width='stretch', column_config=cov_cfg)
    try:
        from core.confianza import prepare,reliability
        from core.comparador import normalize
        raw=pd.read_csv(folder/'modelos/confirmacion.csv')
        raw['modelo']='Liga MX · confirmación 2024–25';raw['probabilidad']=raw.p_calibrada
        raw['resultado']=np.where(raw.over25.eq(1),'GANADA','PERDIDA');raw['cuota']=np.nan
        f=normalize(raw,sport='Liga MX',market='Over 2.5',identity=['fecha','local','visitante'])
        f['procedencia']='Confirmación histórica · reconstruida'
        f=performance_filters(f,'fecha','center_liga',probability_col='probabilidad',probability_scale=100,result_col='resultado')
        st.caption('La muestra siguiente corresponde al archivo de confirmación. Sin cuotas históricas no se calcula ROI ni beneficio.')
        prepared,_=prepare(f)
        rel_cfg = {
            'Decil': st.column_config.TextColumn('Rango / Decil', width='medium'),
            'Partidos': st.column_config.NumberColumn('Partidos', format='%d'),
            'Probabilidad media': st.column_config.ProgressColumn('Prob. Estimada', format='%.1%', min_value=0.0, max_value=1.0),
            'Tasa real': st.column_config.ProgressColumn('Tasa Real', format='%.1%', min_value=0.0, max_value=1.0),
        }
        st.dataframe(reliability(prepared), hide_index=True, width='stretch', column_config=rel_cfg)
        st.download_button('Descargar confirmación Liga MX',f.to_csv(index=False),'confirmacion_liga_mx.csv','text/csv')
    except (OSError,ValueError,KeyError):state_message('La muestra de confirmación no está disponible.',kind='offline')


def render_center():
    from core.ui_diseno import apply_design, render_page_header
    apply_design()
    render_page_header(
        sport_key="perf",
        title="OVERDOG",
        accent_label="RENDIMIENTO",
        subtitle="Evolución de bankroll, comparación de mercados, CLV y auditoría de modelos guardados",
    )
    if st.button('🔄 Actualizar rendimiento',key='center_refresh',type='primary'):
        load_comparison.clear();nfl_games.clear();audit_history.clear()
    view=st.radio('Análisis',['Panorama','Comparación de Mercados','Auditoría NFL'],horizontal=True,key='center_view',label_visibility='collapsed')
    if view=='Panorama':render_overview()
    elif view=='Comparación de Mercados':render_comparison(show_title=False)
    else:render_audit()
