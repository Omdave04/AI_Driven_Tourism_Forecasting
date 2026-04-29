import streamlit as st
import requests
from .utils import load_data, kpi_css

OWM_API_KEY = "5e45ff7ff47de25dd4f42da2023d4d26"
try:
    from config import OWM_API_KEY as api_key
    if api_key and len(api_key) > 10:
        OWM_API_KEY = api_key
except Exception:
    pass


@st.cache_data(ttl=300, show_spinner=False)
def check_apis() -> dict:
    """Quick health-check for connected APIs."""
    results = {}
    # OpenWeatherMap
    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": "Delhi,IN", "appid": OWM_API_KEY, "units": "metric"},
            timeout=5)
        results["OpenWeatherMap"] = ("✅ Online", "#4cd97b") if r.status_code == 200 else ("⚠️ Error", "#fcd97d")
    except Exception:
        results["OpenWeatherMap"] = ("❌ Offline", "#e05c5c")
    # Nominatim
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": "Delhi, India", "format": "json", "limit": 1},
            headers={"User-Agent": "AI-Turium/1.0"},
            timeout=5)
        results["Nominatim (OSM)"] = ("✅ Online", "#4cd97b") if r.status_code == 200 else ("⚠️ Error", "#fcd97d")
    except Exception:
        results["Nominatim (OSM)"] = ("❌ Offline", "#e05c5c")
    # Firebase (just check public reach)
    try:
        r = requests.get("https://firebase.google.com", timeout=4)
        results["Firebase"] = ("✅ Reachable", "#4cd97b") if r.status_code == 200 else ("⚠️ Check", "#fcd97d")
    except Exception:
        results["Firebase"] = ("❌ Offline", "#e05c5c")
    return results


def show():
    df = load_data()
    kpi_css()

    # ── Live dataset stats ────────────────────────────────────
    total_records = len(df)
    total_places  = df["Place_Name"].nunique()    if "Place_Name"      in df.columns else 321
    total_cities  = df["Location_City"].nunique() if "Location_City"   in df.columns else 250
    total_states  = df["Location_State"].nunique()if "Location_State"  in df.columns else 33
    year_min      = int(df["Year"].min()) if "Year" in df.columns else 2023
    year_max      = int(df["Year"].max()) if "Year" in df.columns else 2025

    domestic_pct = round(len(df[df["Tourist_Type"]=="Domestic"]) / total_records * 100)  if "Tourist_Type"        in df.columns else 84
    intl_pct     = 100 - domestic_pct
    easy_pct     = round(len(df[df["Accessibility"]=="Easy"])    / total_records * 100)   if "Accessibility"       in df.columns else 56
    railway_pct  = round(len(df[df["Railway_Available"]=="Yes"]) / total_records * 100)   if "Railway_Available"   in df.columns else 76
    airport_pct  = round(len(df[df["Airport_Within_50km"]=="Yes"])/ total_records * 100)  if "Airport_Within_50km" in df.columns else 67
    dslr_pct     = round(len(df[df["DSLR_Allowed"]=="Yes"])      / total_records * 100)   if "DSLR_Allowed"        in df.columns else 71

    accent = "#fcd97d" if st.session_state.get("user_role") == "agency_owner" else "#64c4ff"

    st.markdown(f"""
    <style>
    .about-hero{{background:linear-gradient(135deg,rgba(100,196,255,0.08),rgba(252,217,125,0.05));
        border:1px solid rgba(100,196,255,0.15);border-radius:16px;padding:28px 32px;margin-bottom:24px;}}
    .about-section{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:14px;padding:24px 28px;margin-bottom:16px;}}
    .about-section-title{{font-size:1rem;font-weight:800;color:#e2e6f0;margin-bottom:14px;
        display:flex;align-items:center;gap:8px;}}
    .stat-box{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:12px;padding:18px;text-align:center;transition:transform .2s,border-color .2s;}}
    .stat-box:hover{{transform:translateY(-2px);border-color:rgba(100,196,255,0.2);}}
    .stat-num{{font-size:1.6rem;font-weight:900;color:{accent};}}
    .stat-desc{{font-size:0.76rem;color:#5a6a8a;margin-top:4px;font-weight:500;}}
    .tech-badge{{display:inline-block;margin:4px;padding:5px 13px;border-radius:20px;
        font-size:0.78rem;font-weight:600;background:rgba(100,196,255,0.08);color:#64c4ff;
        border:1px solid rgba(100,196,255,0.15);transition:background .2s,color .2s;}}
    .tech-badge:hover{{background:rgba(100,196,255,0.18);color:#a0deff;}}
    .model-row{{display:flex;align-items:center;gap:14px;padding:12px 16px;
        border-radius:10px;margin-bottom:8px;background:rgba(255,255,255,0.025);
        border:1px solid rgba(255,255,255,0.06);transition:border-color .2s,transform .2s;}}
    .model-row:hover{{border-color:rgba(100,196,255,0.2);transform:translateX(3px);}}
    .phase-row{{display:flex;align-items:flex-start;gap:14px;padding:12px 0;
        border-bottom:1px solid rgba(255,255,255,0.05);}}
    .phase-row:last-child{{border-bottom:none;}}
    .phase-num{{min-width:36px;height:36px;border-radius:50%;display:flex;
        align-items:center;justify-content:center;font-size:0.78rem;font-weight:800;
        background:rgba(100,196,255,0.1);color:#64c4ff;}}
    .kpi-pct-card{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:12px;padding:16px 18px;transition:transform .2s,border-color .2s;}}
    .kpi-pct-card:hover{{transform:translateY(-2px);border-color:rgba(100,196,255,0.2);}}
    .kpi-pct-label{{font-size:0.8rem;color:#7a8aaa;font-weight:500;margin-bottom:6px;}}
    .kpi-pct-val{{font-size:1.25rem;font-weight:800;color:#e2e6f0;margin-bottom:8px;}}
    .pct-bar-bg{{height:6px;background:rgba(255,255,255,0.07);border-radius:3px;}}
    .pct-bar{{height:6px;border-radius:3px;}}
    .api-badge{{display:inline-flex;align-items:center;gap:8px;padding:8px 14px;
        border-radius:10px;margin:4px;font-size:0.82rem;font-weight:600;}}
    </style>
    """, unsafe_allow_html=True)

    # ── Hero ──────────────────────────────────────────────────
    st.markdown(f"""
    <div class="about-hero">
        <div style="display:flex;align-items:center;gap:16px;margin-bottom:12px;">
            <div style="font-size:2.4rem;">✈️</div>
            <div>
                <div style="font-size:1.5rem;font-weight:900;color:#e2e6f0;">AI Tourism Forecasting System</div>
                <div style="font-size:0.88rem;color:#5a6a8a;margin-top:2px;">
                    Intelligent travel intelligence platform · Version 2.0 · India
                </div>
            </div>
        </div>
        <div style="font-size:0.9rem;color:#7a8aaa;line-height:1.8;">
            An AI-powered platform for <strong style="color:#e2e6f0;">tourists</strong> and
            <strong style="color:#e2e6f0;">travel agencies</strong> — combining 6 trained ML models,
            real-time weather data, and historical tourism records to predict crowd levels,
            forecast demand, detect anomalies, and deliver personalised travel recommendations across
            <strong style="color:#64c4ff;">{total_places} destinations</strong> in
            <strong style="color:#64c4ff;">{total_cities} cities</strong> across India.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Dataset Stats ─────────────────────────────────────────
    st.markdown('<div style="font-size:1rem;font-weight:700;color:#e2e6f0;margin-bottom:12px;">Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (num, desc) in zip([c1, c2, c3, c4, c5], [
        (f"{total_records:,}", "Total Records"),
        (str(total_places),   "Tourist Places"),
        (str(total_cities),   "Cities Covered"),
        (str(total_states),   "States & UTs"),
        (f"{year_min}–{year_max}", "Data Range"),
    ]):
        col.markdown(
            f'<div class="stat-box"><div class="stat-num">{num}</div>'
            f'<div class="stat-desc">{desc}</div></div>',
            unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Key Insights
    st.markdown('<div style="font-size:1rem;font-weight:700;color:#e2e6f0;margin-bottom:12px;">Key Data Insights</div>', unsafe_allow_html=True)
    kpis = [
        ("Domestic Tourists",      f"{domestic_pct}%", domestic_pct, "#64c4ff"),
        ("International Tourists", f"{intl_pct}%",     intl_pct,     "#fcd97d"),
        ("Easy Access Places",     f"{easy_pct}%",     easy_pct,     "#4cd97b"),
        ("Railway Connected",      f"{railway_pct}%",  railway_pct,  "#a855f7"),
        ("Airport Within 50km",    f"{airport_pct}%",  airport_pct,  "#f97316"),
        ("DSLR Photography Allowed", f"{dslr_pct}%",   dslr_pct,     "#06b6d4"),
    ]
    cols = st.columns(3)
    for i, (label, val, pct, color) in enumerate(kpis):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="kpi-pct-card">
                <div class="kpi-pct-label">{label}</div>
                <div class="kpi-pct-val">{val}</div>
                <div class="pct-bar-bg">
                    <div class="pct-bar" style="width:{pct}%;background:{color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Live API Status
    st.markdown('<div class="about-section"><div class="about-section-title">Live API Status</div>', unsafe_allow_html=True)
    with st.spinner("Checking API health…"):
        api_status = check_apis()
    api_cols = st.columns(len(api_status))
    for i, (api_name, (status_text, color)) in enumerate(api_status.items()):
        with api_cols[i]:
            st.markdown(f"""
            <div style="background:{color}12;border:1.5px solid {color}44;border-radius:10px;
                padding:12px 14px;text-align:center;">
                <div style="font-size:0.8rem;color:#7a8aaa;font-weight:600;margin-bottom:4px;">{api_name}</div>
                <div style="font-size:0.9rem;font-weight:800;color:{color};">{status_text}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)



    # Crowd Thresholds
    st.markdown("""
    <div class="about-section">
        <div class="about-section-title">Crowd Level Thresholds Of RF Classifier</div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;">
            <div style="text-align:center;padding:14px;border-radius:10px;background:rgba(76,217,123,0.07);border:1px solid rgba(76,217,123,0.15);">
                <div style="font-size:1.2rem;font-weight:900;color:#4cd97b;">Low</div>
                <div style="font-size:0.8rem;color:#5a6a8a;margin-top:4px;">&lt; 138 visitors</div>
            </div>
            <div style="text-align:center;padding:14px;border-radius:10px;background:rgba(252,217,125,0.07);border:1px solid rgba(252,217,125,0.15);">
                <div style="font-size:1.2rem;font-weight:900;color:#fcd97d;">Medium</div>
                <div style="font-size:0.8rem;color:#5a6a8a;margin-top:4px;">138 – 309</div>
            </div>
            <div style="text-align:center;padding:14px;border-radius:10px;background:rgba(224,92,92,0.07);border:1px solid rgba(224,92,92,0.15);">
                <div style="font-size:1.2rem;font-weight:900;color:#e05c5c;">High</div>
                <div style="font-size:0.8rem;color:#5a6a8a;margin-top:4px;">309 – 814</div>
            </div>
            <div style="text-align:center;padding:14px;border-radius:10px;background:rgba(168,85,247,0.07);border:1px solid rgba(168,85,247,0.15);">
                <div style="font-size:1.2rem;font-weight:900;color:#a855f7;">Extreme</div>
                <div style="font-size:0.8rem;color:#5a6a8a;margin-top:4px;">&gt; 814 visitors</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

