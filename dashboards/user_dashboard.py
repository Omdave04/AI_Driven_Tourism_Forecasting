import streamlit as st
from streamlit_option_menu import option_menu

from .user_pages import (home, search, travel_map,
                          chatbot, my_alerts, about)
from .user_pages import trip_planner, weather_risk, data_assistant
from .profile_page import show_profile_page, show_settings_page

BLUE = '#64c4ff'

def show_user_dashboard(db_fb):
    name = st.session_state.user_name

    pages = ["Home","Search Packages","Travel Map",
             "Trip Planner","AI Chatbot","Weather & Risk",
             "My Alerts","Profile","Settings","Data Assistant","About"]

    page_param = st.query_params.get("page","Home")
    if "user_menu" not in st.session_state:
        st.session_state["user_menu"] = page_param if page_param in pages else "Home"

    with st.sidebar:
        initials  = "".join(w[0].upper() for w in name.split()[:2])
        uid       = st.session_state.local_id
        try:
            photo_b64 = (db_fb.child("users").child(uid).child("photo_b64").get().val() or None)
        except:
            photo_b64 = None
        avatar_html = (
            f'<img src="{photo_b64}" style="width:42px;height:42px;border-radius:50%;object-fit:cover;flex-shrink:0;border:2px solid #64c4ff;">'
            if photo_b64 else
            f'<div style="min-width:42px;height:42px;border-radius:50%;background:linear-gradient(135deg,#64c4ff,#3aa0e8);display:flex;align-items:center;justify-content:center;font-size:1.05rem;font-weight:900;color:#0a1020;flex-shrink:0;">{initials}</div>'
        )
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:12px;padding:14px 4px;margin-bottom:8px;">
            {avatar_html}
            <div style="overflow:hidden;">
                <div style="font-size:0.97rem;font-weight:800;color:#e2e6f0;
                    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{name}</div>
                <div style="font-size:0.76rem;color:#64c4ff;margin-top:2px;font-weight:600;">Tourist</div>
            </div>
        </div>""", unsafe_allow_html=True)

        selected = option_menu(
            "My Travel", pages,
            icons=["house-fill","search","map-fill",
                   "calendar-check","robot","cloud-sun",
                   "bell-fill","person-circle","gear-fill","question-circle","info-circle-fill"],
            menu_icon="airplane-fill",
            default_index=pages.index(st.session_state["user_menu"]),
            key="user_menu",
            styles={
                "container":         {"background-color":"transparent","padding":"0 !important"},
                "menu-title":        {"font-size":"1.05rem","font-weight":"800","color":"#e2e6f0","padding":"4px 0 8px 0"},
                "icon":              {"color":BLUE,"font-size":"1rem"},
                "nav-link":          {"font-size":"0.92rem","font-weight":"500","color":"#7a8aaa",
                                      "padding":"10px 14px","border-radius":"8px","margin":"2px 0",
                                      "--hover-color":"rgba(100,196,255,0.08)"},
                "nav-link-selected": {"background":"rgba(100,196,255,0.12)","color":BLUE,
                                      "font-weight":"700","border-radius":"8px"},
            })

    st.query_params["page"] = st.session_state["user_menu"]

    PAGE_MAP = {
        "Home":            home.show,
        "Search Packages": search.show,
        "Travel Map":      travel_map.show,
        "Trip Planner":    trip_planner.show,
        "AI Chatbot":      chatbot.show,
        "Weather & Risk":  weather_risk.show,
        "My Alerts":       my_alerts.show,
        "Profile":         lambda: show_profile_page(db_fb),
        "Settings":        show_settings_page,
        "Data Assistant":  data_assistant.show,
        "About":           about.show,
    }

    PAGE_MAP[st.session_state["user_menu"]]()