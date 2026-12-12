"""Design System centralizado: Obsidian Quant Terminal.

assets/ui.css es la fuente visual única de tokens, tipografía y componentes.
"""
from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
import streamlit as st

from core.constants import ZONA_CDMX

_CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "ui.css"

SPORT_META = {
    "nba": {"accent": "#F97316", "soft": "rgba(249, 115, 22, 0.14)", "border": "rgba(249, 115, 22, 0.32)", "icon": "🏀"},
    "nfl": {"accent": "#84CC16", "soft": "rgba(132, 204, 22, 0.14)", "border": "rgba(132, 204, 22, 0.32)", "icon": "🏈"},
    "futbol": {"accent": "#10B981", "soft": "rgba(16, 185, 129, 0.14)", "border": "rgba(16, 185, 129, 0.32)", "icon": "⚽"},
    "mlb": {"accent": "#38BDF8", "soft": "rgba(56, 189, 248, 0.14)", "border": "rgba(56, 189, 248, 0.32)", "icon": "⚾"},
    "perf": {"accent": "#A78BFA", "soft": "rgba(167, 139, 250, 0.14)", "border": "rgba(167, 139, 250, 0.32)", "icon": "📊"},
    "calib": {"accent": "#A78BFA", "soft": "rgba(167, 139, 250, 0.14)", "border": "rgba(167, 139, 250, 0.32)", "icon": "📐"},
    "ai": {"accent": "#10B981", "soft": "rgba(16, 185, 129, 0.14)", "border": "rgba(16, 185, 129, 0.32)", "icon": "🤖"},
}


def get_css() -> str:
    return "<style>" + _CSS_PATH.read_text(encoding="utf-8", errors="replace") + "</style>"


CSS = get_css()


def apply_design() -> None:
    """Inyecta el Design System Obsidian Quant Terminal en la página actual."""
    st.markdown(get_css(), unsafe_allow_html=True)


def render_page_header(
    sport_key: str,
    title: str,
    accent_label: str,
    subtitle: str,
    status_badge: str | None = None,
    icon: str | None = None,
) -> None:
    """Renderiza el encabezado unificado Obsidian Quant para cualquier página."""
    meta = SPORT_META.get(sport_key, SPORT_META["ai"])
    ico = icon or meta["icon"]
    hora = datetime.now(ZONA_CDMX).strftime("%H:%M")
    badge_txt = status_badge or f"🕒 {hora} CDMX"

    st.markdown(
        f"""<header class="oq-shell oq-shell-{escape(sport_key)}" style="--sport-accent:{meta['accent']}; --sport-soft:{meta['soft']}; --sport-border:{meta['border']};">
          <div class="oq-shell-brand">
            <span class="oq-shell-icon">{escape(ico)}</span>
            <div class="oq-shell-titles">
              <div class="oq-shell-title">{escape(title)} <span class="oq-shell-accent">{escape(accent_label)}</span></div>
              <div class="oq-shell-sub">{escape(subtitle)}</div>
            </div>
          </div>
          <div class="oq-shell-meta">
            <span class="oq-clock-pill">{escape(badge_txt)}</span>
          </div>
        </header>""",
        unsafe_allow_html=True,
    )


def render_sport_header(name: str, icon: str, description: str) -> None:
    """Compatibilidad con páginas legadas: delega al encabezado Obsidian Quant."""
    key = "perf"
    low = str(name).lower()
    if "nba" in low:
        key = "nba"
    elif "nfl" in low:
        key = "nfl"
    elif "fútbol" in low or "futbol" in low:
        key = "futbol"
    elif "mlb" in low:
        key = "mlb"
    elif "calibr" in low:
        key = "calib"
    render_page_header(key, "OVERDOG", name, description, icon=icon)
