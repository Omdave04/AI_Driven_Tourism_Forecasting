import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import requests
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, GOLD, BLUE, GREEN, RED
from dashboards.ml_cache import get_ml_cache as get_cache

from config import OWM_API_KEY

# High-value cities to check for live weather alerts
ALERT_CITIES = [
    "Mumbai", "Delhi", "Jaipur", "Goa", "Shimla", "Manali",
    "Darjeeling", "Kochi", "Hyderabad", "Bangalore"
]


@st.cache_data(ttl=600, show_spinner=False)
def get_weather_alerts() -> list:
    """Fetch live weather for key tourism cities and generate alerts."""
    alerts_out = []
    for city in ALERT_CITIES[:6]:  # limit to 6 to avoid rate limit
        try:
            r = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": f"{city},IN", "appid": OWM_API_KEY, "units": "metric"},
                timeout=5)
            if r.status_code != 200:
                continue
            d = r.json()
            temp    = round(d["main"]["temp"], 1)
            humidity= d["main"]["humidity"]
            wind    = round(d.get("wind", {}).get("speed", 0), 1)
            desc    = d["weather"][0]["description"].title()
            wid     = d["weather"][0]["id"]

            # Severity logic
            severity, color, icon = "🟢 Normal", GREEN, "✅"
            reasons = []
            if temp > 40:
                severity, color, icon = "🔴 High", RED, "🌡️"
                reasons.append(f"Extreme heat: {temp}°C")
            elif temp < 5:
                severity, color, icon = "🟠 Medium", GOLD, "❄️"
                reasons.append(f"Cold: {temp}°C")
            if wind > 15:
                severity, color, icon = "🔴 High", RED, "💨"
                reasons.append(f"Strong winds: {wind} m/s")
            if 200 <= wid < 300:
                severity, color, icon = "🔴 High", RED, "⛈️"
                reasons.append("Thunderstorm active")
            elif 500 <= wid < 600 and d.get("rain", {}).get("1h", 0) > 20:
                severity, color, icon = "🟠 Medium", GOLD, "🌧️"
                reasons.append("Heavy rainfall")
            if humidity > 90:
                reasons.append(f"Very high humidity: {humidity}%")

            alerts_out.append({
                "city":     city,
                "temp":     temp,
                "humidity": humidity,
                "wind":     wind,
                "desc":     desc,
                "severity": severity,
                "color":    color,
                "icon":     icon,
                "reason":   " · ".join(reasons) if reasons else "Conditions normal",
            })
        except Exception:
            continue
    return alerts_out


def show():
    df = load_data()
    kpi_css()
    st.markdown('<div class="page-title">Alerts</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">'
        'Isolation Forest ML anomaly alerts + Live OpenWeatherMap weather alerts across top tourism cities.'
        '</div>', unsafe_allow_html=True)

    # Load Isolation Forest
    try:
        from ml_models.isolation_forest import get_anomaly_summary, get_anomaly_df
        summary = get_anomaly_summary()
        anom_df = get_anomaly_df()
        IF_OK   = True
    except Exception:
        summary = {"n_anomalies": 0, "anomaly_pct": 0, "n_normal": 0, "top_states": []}
        anom_df = pd.DataFrame()
        IF_OK   = False

    #  Live weather alerts
    with st.spinner("Fetching live weather alerts…"):
        wx_alerts = get_weather_alerts()
    live_high = sum(1 for a in wx_alerts if "High" in a.get("severity", ""))

    # KPIs
    n_anom      = summary["n_anomalies"]
    anom_pct    = summary["anomaly_pct"]
    extreme_wx  = len(df[df["Weather_Type"].isin(["Stormy", "Extreme Heat"])]) if "Weather_Type" in df.columns else 0
    poor_aqi    = len(df[df["AQI_Bucket"].isin(["Poor", "Very Poor", "Severe"])]) if "AQI_Bucket" in df.columns else 0

    st.markdown(kpi_html([
        ("", f"{n_anom:,}",     "Isolation Forest Active Alerts", f"● {anom_pct}% of records",  "kpi-down"),
        ("", f"{live_high}",   "Live High-Severity Weather",     "● OWM real-time scan",        "kpi-down" if live_high > 0 else "kpi-up"),
        ("", f"{poor_aqi:,}", "Poor AQI Zones",                  "● Poor/Very Poor/Severe",      "kpi-down"),
        ("", f"{extreme_wx:,}","Extreme Weather Destinations",   "● Stormy + Extreme Heat",      "kpi-down"),
    ]), unsafe_allow_html=True)

    # Live Weather Alert Cards
    st.markdown('<div class="section-hd">Live Weather Alerts Of Top Tourism Cities (OpenWeatherMap)</div>', unsafe_allow_html=True)
    if wx_alerts:
        cols = st.columns(min(3, len(wx_alerts)))
        for i, a in enumerate(wx_alerts):
            with cols[i % 3]:
                st.markdown(f"""
                <div style="background:{a['color']}18;border:1.5px solid {a['color']}55;
                    border-radius:12px;padding:14px 16px;margin-bottom:12px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                        <span style="font-size:0.95rem;font-weight:800;color:#e2e6f0;">{a['icon']} {a['city']}</span>
                        <span style="font-size:0.72rem;font-weight:700;color:{a['color']};
                            background:{a['color']}22;padding:2px 8px;border-radius:10px;">{a['severity']}</span>
                    </div>
                    <div style="font-size:0.82rem;color:#9aabcc;">{a['desc']}</div>
                    <div style="display:flex;gap:12px;margin-top:8px;font-size:0.8rem;">
                        <span>🌡️ <b style="color:#fcd97d;">{a['temp']}°C</b></span>
                        <span>💧 <b style="color:#64c4ff;">{a['humidity']}%</b></span>
                        <span>💨 <b style="color:#e2e6f0;">{a['wind']} m/s</b></span>
                    </div>
                    <div style="font-size:0.75rem;color:{a['color']};margin-top:6px;">{a['reason']}</div>
                </div>""", unsafe_allow_html=True)
    else:
        st.info("Live weather alerts unavailable just check OWM_API_KEY in config.py")

    # ML Anomaly Alert Cards
    st.markdown('<div class="section-hd">ML Anomaly Alerts — Isolation Forest</div>', unsafe_allow_html=True)
    alerts = []
    if IF_OK:
        level = "High" if anom_pct > 3 else "🟢 Info"
        color = RED if anom_pct > 3 else GREEN
        top_st = ", ".join(summary["top_states"][:3]) if summary["top_states"] else "—"
        alerts.append({
            "level": level, "color": color,
            "title": f"ML Anomaly Alert — {n_anom:,} Records Flagged ({anom_pct}%)",
            "msg":   f"Isolation Forest detected {n_anom:,} anomalous destinations. "
                     f"Top states: {top_st}. Review Risk Monitor for full details.",
        })

    if "Weather_Type" in df.columns:
        extreme_df = df[df["Weather_Type"].isin(["Stormy", "Extreme Heat"])]
        if len(extreme_df):
            top_extreme = extreme_df["Location_State"].value_counts().head(3).index.tolist()
            alerts.append({
                "level": "Medium", "color": GOLD,
                "title": f"Extreme Weather — {len(extreme_df):,} Destinations",
                "msg":   f"Destinations with Stormy/Extreme Heat weather type. "
                         f"States: {', '.join(top_extreme)}. Plan visitor advisories.",
            })

    if "AQI_Bucket" in df.columns:
        poor_df = df[df["AQI_Bucket"].isin(["Poor", "Very Poor", "Severe"])]
        if len(poor_df):
            top_aqi = poor_df["Location_State"].value_counts().head(3).index.tolist()
            alerts.append({
                "level": "High", "color": RED,
                "title": f"Air Quality Alert — {len(poor_df):,} Poor AQI Zones",
                "msg":   f"Zones with Poor/Very Poor/Severe AQI. States: {', '.join(top_aqi)}. "
                         f"Issue visitor health advisory.",
            })

    for a in alerts:
        st.markdown(f"""
        <div style="background:{a['color']}12;border-left:4px solid {a['color']};
            border-radius:0 12px 12px 0;padding:14px 18px;margin-bottom:12px;">
            <div style="font-size:0.88rem;font-weight:800;color:{a['color']};margin-bottom:4px;">
                {a['level']} — {a['title']}</div>
            <div style="font-size:0.82rem;color:#9aabcc;">{a['msg']}</div>
            <div style="font-size:0.72rem;color:#5a6a8a;margin-top:6px;">
                Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}</div>
        </div>""", unsafe_allow_html=True)

    # Charts
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-hd">Anomaly Count by State (Top 10)</div>', unsafe_allow_html=True)
        if IF_OK and len(anom_df) and "Location_State" in anom_df.columns:
            try:
                state_counts = anom_df[anom_df["Is_Anomaly"]]["Location_State"].value_counts().head(10)
                fig = go.Figure(go.Bar(
                    x=state_counts.values.tolist(), y=state_counts.index.tolist(),
                    orientation="h",
                    marker=dict(color=state_counts.values.tolist(),
                                colorscale=[[0, "#3a1515"], [1, RED]], showscale=False),
                    text=state_counts.values.tolist(), textposition="outside",
                    textfont=dict(color="#e2e6f0")))
                fig.update_layout(**base_layout(""), height=380)
                apply_axes(fig, reversed_y=True)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Chart: {e}")

    with c2:
        st.markdown('<div class="section-hd">Alert Category Split</div>', unsafe_allow_html=True)
        labels = ["ML Anomalies", "Extreme Weather", "Poor AQI", "Live Weather High"]
        values = [n_anom, extreme_wx, poor_aqi, live_high * 100]  # scale live
        colors = [RED, GOLD, "#a855f7", BLUE]
        fig = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.5,
            marker=dict(colors=colors), textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""))
        apply_axes(fig)
        st.plotly_chart(fig, use_container_width=True)

    # Weather alert bar
    if wx_alerts:
        st.markdown('<div class="section-hd"> Live Temperature by City</div>', unsafe_allow_html=True)
        cities_wx  = [a["city"] for a in wx_alerts]
        temps_wx   = [a["temp"] for a in wx_alerts]
        colors_wx  = [a["color"] for a in wx_alerts]
        fig = go.Figure(go.Bar(
            x=cities_wx, y=temps_wx,
            marker_color=colors_wx, opacity=0.85,
            text=[f"{t}°C" for t in temps_wx],
            textposition="outside", textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, y_title="Temperature (°C)")
        st.plotly_chart(fig, use_container_width=True)

    # Top anomaly table
    st.markdown('<div class="section-hd">Top 20 Anomaly Destinations</div>', unsafe_allow_html=True)
    if IF_OK and len(anom_df):
        anom_only = anom_df[anom_df["Is_Anomaly"]].copy()
        cols = [c for c in ["Place_Name", "Location_State", "Place_Type",
                             "Visitors_Count", "Revenue", "Avg_AQI", "Anomaly_Score"]
                if c in anom_only.columns]
        tbl = anom_only.nsmallest(20, "Anomaly_Score")[cols].reset_index(drop=True)
        tbl.index += 1
        fmt = {}
        if "Visitors_Count" in tbl.columns: fmt["Visitors_Count"] = "{:,}"
        if "Revenue"        in tbl.columns: fmt["Revenue"]        = "₹{:,.0f}"
        if "Avg_AQI"        in tbl.columns: fmt["Avg_AQI"]        = "{:.0f}"
        if "Anomaly_Score"  in tbl.columns: fmt["Anomaly_Score"]  = "{:.4f}"
        st.dataframe(tbl.style.format(fmt), use_container_width=True)
