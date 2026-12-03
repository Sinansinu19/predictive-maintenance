"""Clean two-section SaaS sidebar navigation with vector icons and compact collapse."""

from urllib.parse import quote
import streamlit as st

INDUSTRIAL_PAGES = [
    ("Overview", "Fleet & system health summary"),
    ("Live Predictions", "Real-time FastAPI inference stream"),
    ("Machine Monitoring", "AI4I industrial sensor telemetry"),
    ("Machine Analysis", "Single-machine diagnostic workspace"),
    ("SHAP Explainability", "Local feature contribution drivers"),
    ("NASA RUL Monitoring", "C-MAPSS FD001 remaining useful life"),
    ("Project Status", "Models, datasets, and API readiness"),
]

VEHICLE_PAGES = [
    ("Vehicle Health", "Automotive 8-feature risk & SHAP"),
]

# Crisp 16x16 Lucide-style stroke SVG paths
ICON_SVGS = {
    "Overview": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/></svg>',
    "Live Predictions": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12h4l3-9 6 18 3-9h4"/></svg>',
    "Machine Monitoring": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>',
    "Machine Analysis": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20a8 8 0 1 0 0-16 8 8 0 0 0 0 16Z"/><path d="M12 14a2 2 0 1 0 0-4 2 2 0 0 0 0 4Z"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>',
    "SHAP Explainability": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/></svg>',
    "NASA RUL Monitoring": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "Project Status": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="m9 14 2 2 4-4"/></svg>',
    "Vehicle Health": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/></svg>',
}

_SLUG_MAP = {
    "Overview": "overview",
    "Live Predictions": "live",
    "Machine Monitoring": "monitoring",
    "Machine Analysis": "analysis",
    "SHAP Explainability": "shap",
    "NASA RUL Monitoring": "rul",
    "Project Status": "status",
    "Vehicle Health": "vehicle",
}


def _sidebar_icon_css(compact: bool) -> str:
    """Generate CSS rules binding each nav button's ::before icon and optional compact rail."""
    rules = [
        "div.element-container:has(.pm-nav-anchor) { display: none !important; margin: 0 !important; padding: 0 !important; }",
        "div.element-container:has(.pm-nav-anchor) + div.element-container button::before {"
        "  content: ''; width: 16px; height: 16px; flex-shrink: 0;"
        "  background-color: currentColor;"
        "  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;"
        "  -webkit-mask-position: center; mask-position: center;"
        "  -webkit-mask-size: contain; mask-size: contain;"
        "}",
    ]
    for page_name, slug in _SLUG_MAP.items():
        svg = ICON_SVGS[page_name]
        uri = f"data:image/svg+xml;utf8,{quote(svg)}"
        rules.append(
            f"div.element-container:has(.pm-nav-{slug}) + div.element-container button::before {{"
            f"  -webkit-mask-image: url(\"{uri}\"); mask-image: url(\"{uri}\");"
            f"}}"
        )
        if compact:
            rules.append(
                f"div.element-container:has(.pm-nav-{slug}) + div.element-container button:hover::after {{"
                f"  content: '{page_name}';"
                f"  position: fixed; left: 74px; z-index: 9999;"
                f"  background: #0F172A; color: #FFFFFF;"
                f"  padding: 4px 9px; border-radius: 6px; font-size: 11.5px; font-weight: 500;"
                f"  white-space: nowrap; pointer-events: none;"
                f"  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.16);"
                f"}}"
            )

    if compact:
        rules.append(
            """
            section[data-testid="stSidebar"] {
                min-width: 72px !important;
                max-width: 72px !important;
                width: 72px !important;
            }
            section[data-testid="stSidebar"] .block-container {
                padding: 0.75rem 0.55rem !important;
            }
            section[data-testid="stSidebar"] .pm-brand {
                justify-content: center;
                padding: 4px 0 12px 0;
            }
            section[data-testid="stSidebar"] .pm-brand-text,
            section[data-testid="stSidebar"] .pm-nav-section,
            section[data-testid="stSidebar"] .pm-sidebar-footer {
                display: none !important;
            }
            div.element-container:has(.pm-nav-anchor) + div.element-container button {
                justify-content: center !important;
                padding: 0 !important;
                width: 44px !important;
                height: 40px !important;
                margin: 0 auto !important;
            }
            div.element-container:has(.pm-nav-anchor) + div.element-container button p {
                display: none !important;
            }
            section[data-testid="stSidebar"] .stButton > button {
                justify-content: center !important;
                padding: 0 6px !important;
            }
            """
        )
    return "<style>" + "\n".join(rules) + "</style>"


def _render_nav_button(page_name: str, selected_page: str) -> None:
    slug = _SLUG_MAP[page_name]
    st.markdown(f'<span class="pm-nav-anchor pm-nav-{slug}"></span>', unsafe_allow_html=True)
    is_active = selected_page == page_name
    if st.button(
        page_name,
        key=f"nav_{slug}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state.selected_page = page_name
        st.rerun()


def render_sidebar(api_online: bool = False) -> str:
    """Render the clean two-section SaaS sidebar and return the selected page name."""
    if "selected_page" not in st.session_state:
        st.session_state.selected_page = "Overview"
    if "sidebar_compact" not in st.session_state:
        st.session_state.sidebar_compact = False

    compact = bool(st.session_state.sidebar_compact)

    with st.sidebar:
        st.markdown(_sidebar_icon_css(compact), unsafe_allow_html=True)

        # Brand Header
        st.markdown(
            """
            <div class="pm-brand">
                <div class="pm-brand-logo" title="Predictive Maintenance AI">
                    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 2L2 7l10 5 10-5-10-5z"/>
                        <path d="M2 17l10 5 10-5"/>
                        <path d="M2 12l10 5 10-5"/>
                    </svg>
                </div>
                <div class="pm-brand-text">
                    <div class="pm-brand-name">Predictive AI</div>
                    <div class="pm-brand-sub">Condition Monitoring</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Industrial Monitoring Section
        st.markdown('<div class="pm-nav-section">Industrial Monitoring</div>', unsafe_allow_html=True)
        for page_name, _desc in INDUSTRIAL_PAGES:
            _render_nav_button(page_name, st.session_state.selected_page)

        st.markdown('<div style="height: 6px; border-bottom: 1px solid #EEF2F6; margin: 8px 6px 2px 6px;"></div>', unsafe_allow_html=True)

        # Vehicle Health Section
        st.markdown('<div class="pm-nav-section">Vehicle Health</div>', unsafe_allow_html=True)
        for page_name, _desc in VEHICLE_PAGES:
            _render_nav_button(page_name, st.session_state.selected_page)

        st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

        # Compact / Expand sidebar rail toggle
        toggle_label = "»" if compact else "« Compact Rail"
        if st.button(
            toggle_label,
            key="sidebar_compact_toggle",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state.sidebar_compact = not compact
            st.rerun()

        api_dot = "#16A34A" if api_online else "#DC2626"
        api_text = "FastAPI Connected" if api_online else "FastAPI Offline"
        st.markdown(
            f"""
            <div class="pm-sidebar-footer">
                <div style="display:flex;align-items:center;gap:6px;font-weight:600;color:#0F172A;margin-bottom:4px;">
                    <span style="width:7px;height:7px;border-radius:50%;background:{api_dot};display:inline-block;"></span>
                    {api_text}
                </div>
                <div>AI4I 2020 • NASA FD001<br/>SHAP • Vehicle Health</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.selected_page
