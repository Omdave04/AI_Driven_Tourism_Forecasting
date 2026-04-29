import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import requests, datetime, os, sys
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from dashboards.ml_cache import get_ml_cache as get_cache
from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED

# API key
OWM_API_KEY = "5e45ff7ff47de25dd4f42da2023d4d26"
try:
    from config import OWM_API_KEY as api_key
    if api_key and len(api_key) > 10:
        OWM_API_KEY = api_key
except Exception:
    pass

CROWD_COLORS = {"Low":"#4cd97b","Medium":"#fcd97d","High":"#e05c5c","Extreme":"#a855f7"}
CLF_FEAT     = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
                "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]


@st.cache_data(ttl=86400, show_spinner=False)
def geocode(city: str, df_raw: pd.DataFrame) -> tuple:
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{city}, India", "format": "json", "limit": 1},
            headers={"User-Agent": "AI-Turium/1.0"},
            timeout=6)
        if r.status_code == 200:
            d = r.json()
            if d:
                return float(d[0]["lat"]), float(d[0]["lon"])
    except Exception:
        pass
    rows = df_raw[df_raw["Location_City"] == city].dropna(subset=["Latitude","Longitude"])
    if len(rows):
        return float(rows["Latitude"].mean()), float(rows["Longitude"].mean())
    return 22.5, 82.5


# OWM current weather
@st.cache_data(ttl=600, show_spinner=False)
def get_current_weather(city: str, api_key: str) -> dict:
    for q in [f"{city},IN", city]:
        try:
            r = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": q, "appid": api_key, "units": "metric"},
                timeout=6)
            if r.status_code == 200:
                d = r.json()
                return {
                    "temp":      round(d["main"]["temp"], 1),
                    "humidity":  d["main"]["humidity"],
                    "feels":     round(d["main"].get("feels_like", d["main"]["temp"]), 1),
                    "desc":      d["weather"][0]["description"].title(),
                    "wind":      round(d.get("wind", {}).get("speed", 0), 1),
                    "city":      d.get("name", city),
                }
        except Exception:
            continue
    return None


# OWM 7-day forecast
@st.cache_data(ttl=1800, show_spinner=False)
def get_forecast_weather(city: str, api_key: str) -> list:
    for q in [f"{city},IN", city]:
        try:
            r = requests.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={"q": q, "appid": api_key, "units": "metric", "cnt": 40},
                timeout=6)
            if r.status_code == 200:
                seen, days = set(), []
                for item in r.json().get("list", []):
                    d = item["dt_txt"][:10]
                    if d not in seen:
                        seen.add(d)
                        days.append({
                            "date":     d,
                            "temp":     round(item["main"]["temp"], 1),
                            "desc":     item["weather"][0]["description"].title(),
                            "humidity": item["main"].get("humidity", "—"),
                        })
                    if len(days) == 7:
                        break
                return days
        except Exception:
            continue
    return []


def show():
    df_raw = load_data()
    kpi_css()
    cache_data = get_cache()

    st.markdown('<div class="page-title">Weather & Risk</div>', unsafe_allow_html=True)

    # Selectors
    cities = sorted(df_raw["Location_City"].dropna().unique().tolist()) if "Location_City" in df_raw.columns else []
    c1, c2 = st.columns([2, 1])
    with c1:
        sel_city = st.selectbox("Select City", cities, key="wr_city")
    with c2:
        check_btn = st.button("Check Weather & Risk", use_container_width=True, key="wr_btn")

    # Live weather
    live, fcast = None, []
    if OWM_API_KEY and len(OWM_API_KEY) > 10:
        with st.spinner("Fetching live weather…"):
            live  = get_current_weather(sel_city, OWM_API_KEY)
            fcast = get_forecast_weather(sel_city, OWM_API_KEY)

    city_rows = df_raw[df_raw["Location_City"] == sel_city] if sel_city else df_raw
    avg_aqi   = float(city_rows["Avg_AQI"].mean())   if "Avg_AQI"     in city_rows.columns and len(city_rows) else 120.0
    aqi_bucket= city_rows["AQI_Bucket"].mode()[0]    if "AQI_Bucket"  in city_rows.columns and len(city_rows) else "Moderate"
    best_time = city_rows["Best_Time_to_Visit"].mode()[0] if "Best_Time_to_Visit" in city_rows.columns and len(city_rows) else "October to March"

    crowd = "Medium"
    try:
        df_enc   = cache_data.df
        city_enc = df_enc[df_enc["Location_City"] == sel_city].head(20) if sel_city else df_enc.head(20)
        if "RF_Crowd" in city_enc.columns and len(city_enc):
            from collections import Counter
            crowd = Counter(city_enc["RF_Crowd"].tolist()).most_common(1)[0][0]
    except Exception:
        pass

    risk_label = "Normal"
    try:
        from ml_models.isolation_forest import check_anomaly
        res = check_anomaly({
            "Visitors_Count":  float(city_rows["Visitors_Count"].mean() if len(city_rows) else 200),
            "Revenue":         0.0,
            "Ticket_Price":    0.0,
            "Avg_AQI":         avg_aqi,
            "Avg_Rainfall_mm": float(city_rows["Avg_Rainfall_mm"].mean() if "Avg_Rainfall_mm" in city_rows.columns and len(city_rows) else 50),
            "Avg_Temperature": live["temp"] if live else float(city_rows["Avg_Temperature"].mean() if "Avg_Temperature" in city_rows.columns and len(city_rows) else 28),
            "Google_Rating":   4.3,
        })
        risk_label = res["label"]
    except Exception:
        pass

    temp_val = f"{live['temp']:.1f}°C" if live else f"~{city_rows['Avg_Temperature'].mean():.1f}°C (CSV avg)" if len(city_rows) and "Avg_Temperature" in city_rows.columns else "—"
    hum_val  = f"{live['humidity']}%" if live else "— (add OWM key)"
    cc       = CROWD_COLORS.get(crowd, BLUE)
    crowd_kpi_cls = {"Low":"kpi-up","Medium":"kpi-neu","High":"kpi-down","Extreme":"kpi-down"}

    st.markdown(kpi_html([
        ("", temp_val,         "Live Temperature",           "● OpenWeatherMap",             "kpi-neu"),
        ("", hum_val,           "Live Humidity",              "● OpenWeatherMap",             "kpi-neu"),
        ("", f"{avg_aqi:.0f}", "Predicted AQI (CSV + IF)",  f"● {aqi_bucket}",              "kpi-down" if avg_aqi > 150 else "kpi-up"),
        ("", crowd,             "RF Crowd Prediction (Today)","● RF Classifier",              crowd_kpi_cls.get(crowd,"kpi-neu")),
    ]), unsafe_allow_html=True)

    # Risk assessment badge
    good_time   = crowd in ["Low","Medium"] and avg_aqi < 150
    badge_color = GREEN if good_time else RED
    badge_text  = "Good time to visit!" if good_time else "Consider off-peak hours or wait for better conditions"
    st.markdown(f"""
    <div style="background:{badge_color}22;border:2px solid {badge_color};border-radius:12px;
        padding:16px 20px;text-align:center;margin:12px 0;">
        <div style="font-size:1.2rem;font-weight:800;color:{badge_color};">{badge_text}</div>
        <div style="font-size:0.85rem;color:#9aabcc;margin-top:6px;">
            RF Crowd: <b style="color:{cc};">{crowd}</b> &nbsp;|&nbsp;
            AQI: <b>{avg_aqi:.0f}</b> ({aqi_bucket}) &nbsp;|&nbsp;
            {risk_label} &nbsp;|&nbsp;
            Best time to visit: {best_time}
        </div>
    </div>""", unsafe_allow_html=True)

    #  Chart  7-day forecast bar
    if fcast:
        st.markdown('<div class="section-hd">7 Day Weather Forecast</div>',
                    unsafe_allow_html=True)
        dates = [e["date"] for e in fcast]
        temps = [e["temp"] for e in fcast]
        descs = [e["desc"] for e in fcast]
        fig   = go.Figure(go.Bar(
            x=dates, y=temps,
            marker=dict(color=temps, colorscale=[[0,BLUE],[0.5,GOLD],[1,RED]], showscale=False),
            text=[f"{t:.1f}°C<br><span style='font-size:9px;'>{d}</span>" for t,d in zip(temps,descs)],
            textposition="outside", textfont=dict(color="#e2e6f0", size=9)))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, y_title="Temperature (°C)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("ℹ️ OWM_API_KEY is configured in config.py — 7 day forecast will appear here when running the app.")

    #  Charts 2 & 3
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-hd">AQI Distribution (City CSV Data)</div>',
                    unsafe_allow_html=True)
        if "AQI_Bucket" in city_rows.columns and len(city_rows):
            ac   = city_rows["AQI_Bucket"].value_counts()
            apal = {"Good":GREEN,"Satisfactory":BLUE,"Moderate":GOLD,
                    "Poor":"#f97316","Very Poor":RED,"Severe":"#a855f7"}
            fig  = go.Figure(go.Bar(
                x=ac.index.tolist(), y=ac.values.tolist(),
                marker_color=[apal.get(a,BLUE) for a in ac.index],
                text=ac.values.tolist(), textposition="outside",
                textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown('<div class="section-hd">Risk Components Breakdown</div>',
                    unsafe_allow_html=True)
        crowd_risk  = {"Low":1,"Medium":2,"High":3,"Extreme":4}.get(crowd, 2)
        aqi_risk    = min(avg_aqi / 100, 4)
        w_risk      = 1 if good_time else 3
        fig = go.Figure(go.Pie(
            labels=["Crowd Risk","AQI Risk","Weather Risk"],
            values=[crowd_risk, aqi_risk, w_risk],
            hole=0.5,
            marker=dict(colors=[cc, RED if avg_aqi > 150 else GOLD, GREEN if good_time else GOLD]),
            textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""))
        st.plotly_chart(fig, use_container_width=True)

    # Summary table
    st.markdown('<div class="section-hd">Weather & Risk Summary</div>', unsafe_allow_html=True)
    summary = {
        "City":              sel_city,
        "Live Temperature":  f"{live['temp']:.1f}°C" if live else temp_val,
        "Feels Like":        f"{live['feels']:.1f}°C" if live else "—",
        "Live Humidity":     f"{live['humidity']}%"  if live else "—",
        "Wind Speed":        f"{live['wind']} m/s"   if live else "—",
        "Live Conditions":   live["desc"]             if live else "—",
        "Predicted AQI":     f"{avg_aqi:.0f}",
        "AQI Category":      aqi_bucket,
        "RF Crowd Level":    crowd,
        "Isolation Forest":  risk_label,
        "Good Time to Visit?":"Yes" if good_time else "⚠️ Check conditions",
        "Best Time to Visit":best_time,
    }
    st.dataframe(
        pd.DataFrame(list(summary.items()), columns=["Field","Value"]),
        use_container_width=True, hide_index=True)
