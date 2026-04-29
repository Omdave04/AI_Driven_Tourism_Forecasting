"""
user_pages/utils.py  –  Shared helpers for user dashboard
"""

import os
import streamlit as st
import pandas as pd

# ── Theme ─────────────────────────────────────────────────────
PLOT_BG  = 'rgba(0,0,0,0)'
PAPER_BG = 'rgba(0,0,0,0)'
FONT_COL = '#9aabcc'
GRID_COL = 'rgba(255,255,255,0.06)'
BLUE     = '#64c4ff'
GOLD     = '#fcd97d'
GREEN    = '#4cd97b'
RED      = '#e05c5c'

CSV_CANDIDATES = [
    "travel_data_final.csv",
    # os.path.join(os.path.dirname(__file__), "..", "..", "travel_data_final.csv"),
]

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    for path in CSV_CANDIDATES:
        if os.path.exists(path):
            df = pd.read_csv(path, low_memory=False)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            return df
    st.error("⚠️ Dataset not found.")
    st.stop()

# ── ML Cache shortcut ─────────────────────────────────────────
def get_cache():
    """Shortcut to get the central ML cache from any user page."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from dashboards.ml_cache import get_ml_cache
    return get_ml_cache()

# ── Plotly helpers ─────────────────────────────────────────────
def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(color='#e2e6f0', size=14), x=0),
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COL, family='DM Sans, sans-serif', size=11),
        margin=dict(l=10, r=10, t=40, b=10),
    )

def apply_axes(fig, tickangle=0, reversed_y=False, y_title="", x_title=""):
    fig.update_xaxes(gridcolor=GRID_COL, zerolinecolor=GRID_COL,
                     color=FONT_COL, tickangle=tickangle,
                     title_text=x_title if x_title else None)
    fig.update_yaxes(gridcolor=GRID_COL, zerolinecolor=GRID_COL,
                     color=FONT_COL,
                     autorange='reversed' if reversed_y else True,
                     title_text=y_title)
    fig.update_layout(legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=FONT_COL)))

# ── KPI helpers ────────────────────────────────────────────────
def kpi_css():
    st.markdown("""
    <style>
    .kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px;}
    .kpi-card{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:14px;padding:20px 18px;
        transition:transform .2s,border-color .2s,box-shadow .2s;cursor:default;}
    .kpi-card:hover{transform:translateY(-3px);border-color:rgba(100,196,255,0.3);
        box-shadow:0 8px 28px rgba(100,196,255,0.08);}
    .kpi-icon{font-size:1.5rem;margin-bottom:10px;}
    .kpi-value{font-size:1.7rem;font-weight:900;color:#e2e6f0;line-height:1;}
    .kpi-label{font-size:0.76rem;color:#5a6a8a;margin-top:5px;font-weight:500;}
    .kpi-delta{font-size:0.76rem;margin-top:6px;font-weight:700;}
    .kpi-up{color:#4cd97b;} .kpi-down{color:#e05c5c;} .kpi-neu{color:#64c4ff;}
    .section-hd{font-size:1rem;font-weight:700;color:#e2e6f0;margin:24px 0 12px 0;}
    .dest-card{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:12px;padding:14px 18px;margin-bottom:10px;
        display:flex;justify-content:space-between;align-items:center;
        transition:border-color .2s,transform .2s;}
    .dest-card:hover{border-color:rgba(100,196,255,0.2);transform:translateX(4px);}
    .dest-name{font-size:0.92rem;font-weight:700;color:#e2e6f0;}
    .dest-meta{font-size:0.76rem;color:#5a6a8a;margin-top:3px;}
    .crowd-pill{font-size:0.72rem;font-weight:700;padding:4px 10px;border-radius:20px;}
    .c-low{background:rgba(76,217,123,0.12);color:#4cd97b;}
    .c-med{background:rgba(252,217,125,0.12);color:#fcd97d;}
    .c-high{background:rgba(224,92,92,0.12);color:#e05c5c;}
    .page-title{font-size:1.6rem;font-weight:900;color:#e2e6f0;margin-bottom:4px;}
    .page-sub{font-size:0.85rem;color:#5a6a8a;margin-bottom:20px;}
    div[data-testid="stButton"] > button{text-decoration:none !important;}
    div[data-testid="stButton"] > button:hover{text-decoration:none !important;}
    </style>""", unsafe_allow_html=True)

def kpi_html(kpis: list) -> str:
    html = '<div class="kpi-grid">'
    for icon, val, label, delta, cls in kpis:
        html += (f'<div class="kpi-card">'
                 f'<div class="kpi-icon">{icon}</div>'
                 f'<div class="kpi-value">{val}</div>'
                 f'<div class="kpi-label">{label}</div>'
                 f'<div class="kpi-delta {cls}">{delta}</div>'
                 f'</div>')
    html += '</div>'
    return html
