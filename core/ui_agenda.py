"""Agenda y disponibilidad del inicio; presentación sobre datos ya consultados."""
from html import escape
import pandas as pd
import streamlit as st

CSS = ""


def header(title, note, badge):
    return ('<div class="agenda-kicker">TU AGENDA</div><div class="agenda-heading">'
            f'<strong>{escape(title)}</strong><span class="agenda-count">{escape(badge)}</span></div>'
            f'<div class="agenda-note">{escape(note)}</div>')


def agenda_html(frame, *, grouped=False):
    days=['Lunes','Martes','Miércoles','Jueves','Viernes','Sábado','Domingo']
    months=['ENE','FEB','MAR','ABR','MAY','JUN','JUL','AGO','SEP','OCT','NOV','DIC']
    parts=[];previous=None
    for row in frame.to_dict('records'):
        stamp=pd.to_datetime(row['Fecha'],errors='coerce')
        day=str(row['Fecha'])
        if grouped and day!=previous:
            label=f'{days[stamp.weekday()]} · {stamp.strftime("%d/%m/%Y")}' if pd.notna(stamp) else day
            parts.append(f'<div class="agenda-day">{escape(label)}</div>')
            previous=day
        number=stamp.strftime('%d') if pd.notna(stamp) else '—'
        month=months[stamp.month-1] if pd.notna(stamp) else ''
        sport=str(row['Deporte']);css={'NFL':'nfl','Liga MX':'liga','Fútbol':'futbol','NBA':'nba'}.get(sport,'mlb')
        parts.append(f'<article class="agenda-match {css}"><div class="agenda-date"><b>{number}</b><span>{month}</span></div>'
            f'<div><span class="agenda-sport">{escape(sport)}</span><div class="agenda-teams">{escape(str(row["Partido"]))}</div></div>'
            f'<div class="agenda-time">{escape(str(row["Horario"]))}</div></article>')
    return ''.join(parts)


def render_agenda(calendar):
    st.markdown(CSS,unsafe_allow_html=True)
    with st.container(key='home_agenda_controls'):
        st.markdown(header('Partidos a mostrar','Elige cuánto de tu agenda quieres ver.',f'{len(calendar)} encuentros'),unsafe_allow_html=True)
        # Preserve the existing key and numeric values when changing the control.
        if st.session_state.get('home_calendar_limit',5) not in (5,10,20,'Todos'):
            st.session_state.pop('home_calendar_limit',None)
        limit=st.radio('Partidos a mostrar',[5,10,20,'Todos'],horizontal=True,label_visibility='collapsed',
            format_func=lambda value:f'{value} partidos' if value!='Todos' else 'Todos',key='home_calendar_limit')
    visible=calendar if limit=='Todos' else calendar.head(int(limit))
    st.markdown(agenda_html(visible),unsafe_allow_html=True)
    st.caption(f'{len(visible)} de {len(calendar)} partidos · próximos siete días.')
    with st.container(key='home_calendar_full'):
        with st.expander('Ver calendario semanal y tabla de partidos'):
            st.markdown(header('Agenda de la semana','Encuentros organizados por día.',f'{len(calendar)} partidos'),unsafe_allow_html=True)
            st.markdown(agenda_html(calendar,grouped=True),unsafe_allow_html=True)
            st.markdown("<div style='margin-top:1rem; margin-bottom:0.4rem; font-weight:800; font-size:0.88rem; color:#cbd5e1;'>📊 Detalle tabular de partidos:</div>", unsafe_allow_html=True)
            st.dataframe(calendar,hide_index=True,use_container_width=True)



def render_availability(table):
    with st.container(key='home_availability_full'):
        with st.expander('Detalle de disponibilidad y estado de fuentes'):
            st.markdown(header('Monitor de Fuentes y Datos','Consulta los picks, pendientes y la fecha del último registro de cada deporte.',f'{len(table)} servicios'),unsafe_allow_html=True)
            cards=[]
            for row in table:
                state=row['Estado']
                css='fresh' if state=='Actualizado' else 'review' if state!='Sin datos' else ''
                label='● Actualizado' if state=='Actualizado' else '● Consulta parcial' if state=='Consulta parcial' else '● Sin datos' if state=='Sin datos' else '● Revisar fecha'
                cards.append('<div class="availability-card"><div class="availability-head">'
                    f'<span>{escape(row["Servicio"])}</span><span class="availability-state {css}">{label}</span></div>'
                    f'<div class="availability-values"><div><strong>{escape(row["Picks hoy"])}</strong><span>Picks hoy</span></div>'
                    f'<div><strong>{escape(row["Por revisar"])}</strong><span>Por revisar</span></div></div>'
                    f'<div class="agenda-note" style="border-top:1px solid rgba(255,255,255,0.06); padding-top:0.4rem; margin-top:0.3rem;">Último registro · <b style="color:#ffffff;">{escape(row["Último registro"])}</b></div></div>')
            st.markdown('<div class="availability-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)
            st.caption('Por revisar cuenta selecciones sin resultado. Una fecha antigua puede corresponder a días sin partidos.')
            with st.expander('Ver disponibilidad en tabla'):
                st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)

