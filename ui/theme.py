"""Shared visual tokens, status badges, and card helpers for the SaaS UI."""

import html
from pathlib import Path
import streamlit as st

COLORS = {
    "bg_canvas": "#F8FAFC",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "border": "#E5E7EB",
    "grid": "#F1F5F9",
    "text_primary": "#0F172A",
    "text_secondary": "#334155",
    "text_muted": "#64748B",
    "text_caption": "#94A3B8",
    "accent": "#5B5CE6",
    "accent_light": "#818CF8",
    "accent_soft": "rgba(91, 92, 230, 0.14)",
    "accent_rose": "#C0267E",
    "green": "#16A34A",
    "green_soft": "#DCFCE7",
    "amber": "#D97706",
    "amber_soft": "#FEF3C7",
    "red": "#DC2626",
    "red_soft": "#FEE2E2",
}

BADGE_CLASSES = {
    "normal": "pm-badge-normal",
    "healthy": "pm-badge-normal",
    "within_range": "pm-badge-normal",
    "online": "pm-badge-normal",
    "warning": "pm-badge-warning",
    "moderate": "pm-badge-warning",
    "at_risk": "pm-badge-warning",
    "critical": "pm-badge-critical",
    "high": "pm-badge-critical",
    "urgent": "pm-badge-critical",
    "offline": "pm-badge-critical",
    "info": "pm-badge-info",
    "neutral": "pm-badge-neutral",
}


def load_css() -> None:
    """Inject the application stylesheet into the Streamlit document."""
    css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if css_path.is_file():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def status_badge(label: str, tone: str = "neutral", with_dot: bool = False) -> str:
    """Return an HTML status pill badge matching the SaaS design system."""
    css_class = BADGE_CLASSES.get(tone.lower(), "pm-badge-neutral")
    safe_label = html.escape(str(label))
    dot_html = '<span class="pm-dot"></span>' if with_dot else ""
    return f'<span class="pm-badge {css_class}">{dot_html}{safe_label}</span>'


def render_card_header(title: str, badge_label: str | None = None, badge_tone: str = "neutral") -> None:
    """Render a clean card header row with title on the left and optional status badge on the right."""
    safe_title = html.escape(title)
    badge_html = status_badge(badge_label, badge_tone) if badge_label else ""
    st.markdown(
        f'<div class="pm-card-head">'
        f'<span class="pm-card-title">{safe_title}</span>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_card_kpi(value: str, subtitle: str = "") -> None:
    """Render the centered metric readout below a card visualization."""
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(subtitle))
    sub_html = f'<div class="pm-card-kpi-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f'<div class="pm-card-kpi-wrap">'
        f'<div class="pm-card-kpi-value">{safe_value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_page_topbar(title: str, subtitle: str, api_online: bool) -> None:
    """Render the compact top header bar with page title and live API status badge."""
    badge = status_badge(
        "API Online" if api_online else "API Offline",
        tone="online" if api_online else "offline",
        with_dot=True,
    )
    st.markdown(
        f'<div class="pm-topbar">'
        f'  <div>'
        f'    <div class="pm-page-title">{html.escape(title)}</div>'
        f'    <div class="pm-page-subtitle">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'  <div>{badge}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render a subtle, clean section heading."""
    st.markdown(f'<div class="pm-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="pm-section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)
