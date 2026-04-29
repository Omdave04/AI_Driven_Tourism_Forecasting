import streamlit as st
from streamlit_option_menu import option_menu

# page modules
from .pages import overview, bookings, forecast, crowd_map, transport, risk, dataset_explorer, alerts, about

# profile / settings live in their original location; about has moved to pages/
from .profile_page import show_profile_page, show_settings_page

GOLD = '#fcd97d'


def show_admin_dashboard(db_fb):
    name        = st.session_state.user_name
    email       = st.session_state.user_email
    agency_name = st.session_state.agency_name

    pages = ["Dashboard", "Booking Analytics", "Demand Forecast", "Crowd Map",
             "Transport Analysis", "Risk Monitor", "Dataset Explorer", "Alerts",
             "Profile", "Settings", "About"]

    # Sync active page from query params on first load
    page_param = st.query_params.get("page", "Dashboard")
    if "admin_menu" not in st.session_state:
        st.session_state["admin_menu"] = page_param if page_param in pages else "Dashboard"

    # Sidebar
    with st.sidebar:
        initials = "".join(w[0].upper() for w in name.split()[:2])
        uid = st.session_state.local_id
        try:
            photo_b64 = (db_fb.child("users").child(uid).child("photo_b64").get().val() or None)
        except:
            photo_b64 = None
        avatar_html = (
            f'<img src="{photo_b64}" style="width:42px;height:42px;border-radius:50%;object-fit:cover;flex-shrink:0;border:2px solid #fcd97d;">'
            if photo_b64 else
            f'<div style="min-width:42px;height:42px;border-radius:50%;background:linear-gradient(135deg,#fcd97d,#f97316);display:flex;align-items:center;justify-content:center;font-size:1.05rem;font-weight:900;color:#0a1020;flex-shrink:0;">{initials}</div>'
        )
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:12px;padding:14px 4px;margin-bottom:8px;">
            {avatar_html}
            <div style="overflow:hidden;">
                <div style="font-size:0.97rem;font-weight:800;color:#e2e6f0;
                    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>
                <div style="font-size:0.76rem;color:#fcd97d;margin-top:2px;font-weight:600;">Agency Owner</div>
            </div>
        </div>""", unsafe_allow_html=True)

        selected = option_menu(
            "Agency Panel",
            pages,
            icons=["house-fill", "bar-chart-fill", "graph-up-arrow", "map-fill",
                   "train-front-fill", "exclamation-triangle-fill", "table",
                   "bell-fill", "person-circle", "gear-fill", "info-circle-fill"],
            menu_icon="buildings-fill",
            default_index=pages.index(st.session_state["admin_menu"]),
            key="admin_menu",
            styles={
                "container":         {"background-color": "transparent", "padding": "0 !important"},
                "menu-title":        {"font-size": "1.05rem", "font-weight": "800", "color": "#e2e6f0", "padding": "4px 0 8px 0"},
                "icon":              {"color": GOLD, "font-size": "1rem"},
                "nav-link":          {"font-size": "0.92rem", "font-weight": "500", "color": "#7a8aaa",
                                      "padding": "10px 14px", "border-radius": "8px", "margin": "2px 0",
                                      "--hover-color": "rgba(252,217,125,0.08)"},
                "nav-link-selected": {"background": "rgba(252,217,125,0.12)", "color": GOLD,
                                      "font-weight": "700", "border-radius": "8px"},
            })

    # Keep URL in sync with selected page
    st.query_params["page"] = st.session_state["admin_menu"]

    # Route
    PAGE_MAP = {
        "Dashboard":          overview.show,
        "Booking Analytics":  bookings.show,
        "Demand Forecast":    forecast.show,
        "Crowd Map":          crowd_map.show,
        "Transport Analysis": transport.show,
        "Risk Monitor":       risk.show,
        "Dataset Explorer":   dataset_explorer.show,
        "Alerts":             alerts.show,
        "Profile":            lambda: show_profile_page(db_fb),
        "Settings":           show_settings_page,
        "About":              about.show,
    }

    PAGE_MAP[st.session_state["admin_menu"]]()