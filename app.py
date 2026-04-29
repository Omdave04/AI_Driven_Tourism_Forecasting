import streamlit as st
import pyrebase
import datetime

from config import FIREBASE_CONFIG, APP_TITLE
from auth.auth_utils import init_session, restore_session_from_params
from auth.login import show_login
from auth.signup import show_signup
from dashboards.admin_dashboard import show_admin_dashboard
from dashboards.user_dashboard import show_user_dashboard

firebase = pyrebase.initialize_app(FIREBASE_CONFIG)
auth_fb  = firebase.auth()
db_fb    = firebase.database()

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get Help": None, "Report a bug": None, "About": None}
)

init_session()
restore_session_from_params(db_fb)
if "auth_screen"    not in st.session_state: st.session_state.auth_screen    = "login"
if "login_attempts" not in st.session_state: st.session_state.login_attempts = 0

st.markdown("""
<style>
/* ── hide streamlit chrome ───────────────────────────────────── */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"],
header { display: none !important; }

/* ── dark background ─────────────────────────────────────────── */
body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0a1628 !important;
    color: #e2e6f0 !important;
}

/* ── FIXED SIDEBAR — cannot be closed ───────────────────────── */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] { display: none !important; }

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div:first-child {
    min-width: 280px !important;
    max-width: 280px !important;
    background-color: #0d1f3c !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}

/* ── main content area ───────────────────────────────────────── */
.block-container {
    padding-top:   1rem  !important;
    padding-left:  2rem  !important;
    padding-right: 2rem  !important;
    max-width:     100%  !important;
}

/* ── text inputs ─────────────────────────────────────────────── */
[data-testid="stTextInput"] > div {
    background: #1a2d45 !important;
    border: 1.5px solid #2e4668 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
[data-testid="stTextInput"] > div * {
    background: #1a2d45 !important;
    background-color: #1a2d45 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}
[data-testid="stTextInput"] input {
    background: #1a2d45 !important;
    border: none !important;
    color: #e2e6f0 !important;
    font-size: 0.9rem !important;
    padding: 10px 14px !important;
}
[data-testid="stTextInput"] input::placeholder { color: #6a85a8 !important; }
[data-testid="stTextInput"] > div:focus-within {
    border-color: #64c4ff !important;
    box-shadow: 0 0 0 3px rgba(100,196,255,0.12) !important;
}
[data-testid="stTextInput"] label {
    color: #ffffff !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
}
[data-testid="stTextInput"] button svg,
[data-testid="stTextInput"] button svg path {
    color: #a0c4e0 !important;
    fill:  #a0c4e0 !important;
    stroke:#a0c4e0 !important;
}

/* ── selectbox ───────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    background: #1a2d45 !important;
    border: 1.5px solid #2e4668 !important;
    border-radius: 10px !important;
    color: #e2e6f0 !important;
    transition: border-color 0.2s !important;
}
[data-testid="stSelectbox"] > div > div:hover {
    border-color: #64c4ff !important;
}
[data-testid="stSelectbox"] label {
    color: #ffffff !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
}

/* ── date input ──────────────────────────────────────────────── */
[data-testid="stDateInput"] > div,
[data-testid="stDateInput"] > div > div {
    background: #1a2d45 !important;
    border: 1.5px solid #2e4668 !important;
    border-radius: 10px !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
[data-testid="stDateInput"] input {
    background: #1a2d45 !important;
    border: none !important;
    color: #e2e6f0 !important;
}
[data-testid="stDateInput"] > div:focus-within {
    border-color: #64c4ff !important;
    box-shadow: 0 0 0 3px rgba(100,196,255,0.12) !important;
}
[data-testid="stDateInput"] label {
    color: #ffffff !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
}

/* ── form submit button (Sign In / Create Account) ───────────── */
[data-testid="stFormSubmitButton"] > button {
    width: 100% !important;
    background: linear-gradient(135deg, #64c4ff, #3aa0e8) !important;
    color: #0a1020 !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 0.93rem !important;
    font-weight: 700 !important;
    padding: 11px 20px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, box-shadow 0.2s, transform 0.15s !important;
    text-decoration: none !important;
}
[data-testid="stFormSubmitButton"] > button:hover {
    opacity: 0.88 !important;
    box-shadow: 0 5px 18px rgba(100,196,255,0.35) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(0px) !important;
    opacity: 1 !important;
}

/* ── regular full-width buttons ──────────────────────────────── */
[data-testid="stButton"] > button {
    width: 100% !important;
    background: linear-gradient(135deg, #64c4ff, #3aa0e8) !important;
    color: #0a1020 !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 0.93rem !important;
    font-weight: 700 !important;
    padding: 11px 20px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, box-shadow 0.2s, transform 0.15s !important;
    box-shadow: none !important;
}
[data-testid="stButton"] > button:hover {
    opacity: 0.88 !important;
    box-shadow: 0 5px 18px rgba(100,196,255,0.35) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stButton"] > button:active {
    transform: translateY(0px) !important;
}

/* ── switch link buttons (Don't have an account / Sign In) ───── */
[data-testid="stButton"]:last-of-type > button {
    background: transparent !important;
    color: #6b7a99 !important;
    border: none !important;
    font-weight: 400 !important;
    font-size: 0.9rem !important;
    padding: 4px 0 !important;
    box-shadow: none !important;
    width: auto !important;
    transform: none !important;
    opacity: 1 !important;
}
[data-testid="stButton"]:last-of-type > button:hover {
    background: transparent !important;
    color: #64c4ff !important;
    box-shadow: none !important;
    transform: none !important;
    text-decoration: none !important;
    opacity: 1 !important;
}

/* ── remove form border ──────────────────────────────────────── */
[data-testid="stForm"],
[data-testid="stForm"] > div {
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ── dashboard metric cards ──────────────────────────────────── */
.metric-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 20px 16px;
    text-align: center;
    transition: border-color 0.25s, box-shadow 0.25s, transform 0.2s;
    cursor: default;
}
.metric-card:hover {
    border-color: rgba(100,196,255,0.25) !important;
    box-shadow: 0 6px 24px rgba(100,196,255,0.1) !important;
    transform: translateY(-2px);
}
.metric-icon  { font-size: 1.6rem; margin-bottom: 8px; }
.metric-value { font-size: 1.55rem; font-weight: 800; color: #e2e6f0; }
.metric-label { font-size: 0.78rem; margin-top: 4px; color: #5a6a8a; }

/* ── sidebar welcome card ────────────────────────────────────── */
.sb-welcome {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
    transition: border-color 0.2s;
}
.sb-welcome:hover {
    border-color: rgba(100,196,255,0.15);
}
.sb-name  { font-size: 0.97rem; font-weight: 700; color: #e2e6f0; }
.sb-email { font-size: 0.78rem; margin-top: 2px; color: #5a6a8a; }

/* ── role badges ─────────────────────────────────────────────── */
.role-badge {
    display: inline-block;
    margin-top: 8px;
    font-size: 0.72rem;
    font-weight: 700;
    border-radius: 20px;
    padding: 3px 10px;
    letter-spacing: 0.04em;
}
.badge-agency { background: rgba(252,217,125,0.12); color: #fcd97d; }
.badge-user   { background: rgba(100,196,255,0.12); color: #64c4ff; }

/* ── page titles ─────────────────────────────────────────────── */
.page-title { font-size: 1.45rem; font-weight: 800; margin-bottom: 4px;  color: #e2e6f0; }
.page-sub   { font-size: 0.86rem; margin-bottom: 24px; color: #5a6a8a; }

/* ── alerts / info boxes ─────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    border-left-width: 4px !important;
}

/* ── spinner ─────────────────────────────────────────────────── */
[data-testid="stSpinner"] > div {
    border-top-color: #64c4ff !important;
}

/* ── scrollbar ───────────────────────────────────────────────── */
::-webkit-scrollbar       { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0a1628; }
::-webkit-scrollbar-thumb { background: #2e4668; border-radius: 8px; }
::-webkit-scrollbar-thumb:hover { background: #64c4ff; }
</style>
""", unsafe_allow_html=True)

# ── auth pages — hide sidebar + centre content ────────────────────
if not st.session_state.logged_in:
    st.markdown("""
    <style>
        section[data-testid="stSidebar"] { display: none !important; }
        .block-container {
            max-width:    520px !important;
            margin-left:  auto  !important;
            margin-right: auto  !important;
            padding-top:  0     !important;
        }
    </style>
    """, unsafe_allow_html=True)

    subtitle = ("Welcome back! Sign in to continue"
        if st.session_state.auth_screen == "login"
        else "Create your account to get started")

    st.markdown(f"""
    <div style="text-align:center; padding:10px 0 20px 0;">
        <div style="display:inline-block;
                    background:linear-gradient(135deg,#64c4ff,#3aa0e8);
                    border-radius:18px; padding:14px 18px; font-size:2rem;
                    box-shadow:0 4px 16px rgba(100,196,255,0.25);
                    margin-bottom:16px; transition:transform 0.2s;"
             onmouseover="this.style.transform='scale(1.05)'"
             onmouseout="this.style.transform='scale(1)'">✈️</div>
        <div style="font-size:1.9rem; font-weight:900; color:#e2e6f0; margin-bottom:6px;
                    letter-spacing:-0.02em;">
            AI Tourism Forecasting System
        </div>
        <div style="font-size:0.95rem; font-weight:600; color:#8a9ab8;">{subtitle}</div>
    </div>""", unsafe_allow_html=True)

    if st.session_state.auth_screen == "login":
        show_login(auth_fb, db_fb)
    else:
        show_signup(auth_fb, db_fb)

    year = datetime.datetime.now().year
    st.markdown(
        f'<div style="text-align:center; color:#6b7a99; font-size:0.78rem; margin-top:16px;">'
        f'© {year} AI Tourism System · All rights reserved</div>',
        unsafe_allow_html=True)

# ── dashboard ─────────────────────────────────────────────────────
else:
    # ── Pre-warm ML cache on first login (runs once, then instant) ──
    if not st.session_state.get("cache_warmed", False):
        try:
            import sys as sys_module, os as os_module
            sys_module.path.insert(0, os_module.path.dirname(__file__))
            from dashboards.ml_cache import (
                get_encoded_df, get_all_visitor_predictions,
                get_all_revenue_predictions, get_all_crowd_predictions,
                get_enriched_df, get_kpis, get_place_predictions,
                get_anomaly_data, get_kmeans_data
            )
            with st.spinner("🤖 Loading AI models — this takes ~10s on first visit, then instant..."):
                get_encoded_df()
                get_all_visitor_predictions()
                get_all_revenue_predictions()
                get_all_crowd_predictions()
                get_enriched_df()
                get_kpis()
                get_place_predictions()
                get_anomaly_data()
                get_kmeans_data()
            st.session_state["cache_warmed"] = True
        except Exception:
            st.session_state["cache_warmed"] = True  # continue even if models not trained

    if st.session_state.user_role == "agency_owner":
        show_admin_dashboard(db_fb)
    else:
        show_user_dashboard(db_fb)