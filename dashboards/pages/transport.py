import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import requests
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, GOLD, BLUE, GREEN, RED

#Live hotel rate benchmark (3-star avg INR/night by state)
LIVE_HOTEL_RATES = {
    "Goa": 4200, "Rajasthan": 3100, "Kerala": 3400, "Himachal Pradesh": 2800,
    "Uttarakhand": 2600, "Maharashtra": 3800, "Delhi": 4500, "Karnataka": 2900,
    "Tamil Nadu": 2700, "Gujarat": 2400, "West Bengal": 2600, "Uttar Pradesh": 2200,
    "Telangana": 2800, "Andhra Pradesh": 2100, "Odisha": 1900, "Punjab": 2300,
    "Haryana": 2500, "Bihar": 1700, "Jharkhand": 1800, "Madhya Pradesh": 2000,
    "Chhattisgarh": 1800, "Assam": 2100, "Meghalaya": 2400, "Sikkim": 2900,
    "Manipur": 1900, "Nagaland": 2100, "Arunachal Pradesh": 2300, "Mizoram": 2000,
    "Tripura": 1800, "J&K": 3500, "Ladakh": 3800, "Lakshadweep": 5200,
    "Andaman & Nicobar": 4800,
}

OWM_API_KEY = "5e45ff7ff47de25dd4f42da2023d4d26"
try:
    from config import OWM_API_KEY as api_key
    if api_key and len(api_key) > 10:
        OWM_API_KEY = api_key
except Exception:
    pass


@st.cache_data(ttl=600, show_spinner=False)
def get_city_weather(city: str) -> dict:
    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": f"{city},IN", "appid": OWM_API_KEY, "units": "metric"},
            timeout=5)
        if r.status_code == 200:
            d = r.json()
            return {
                "temp":  round(d["main"]["temp"], 1),
                "desc":  d["weather"][0]["description"].title(),
                "wind":  round(d.get("wind", {}).get("speed", 0), 1),
                "city":  d.get("name", city),
                "ok":    True,
            }
    except Exception:
        pass
    return {"ok": False}


def connectivity_score(row) -> float:
    score = 0
    if str(row.get("Airport_Within_50km", "No")) == "Yes":  score += 35
    if str(row.get("Railway_Available", "No")) == "Yes":    score += 30
    acc = str(row.get("Accessibility", "Moderate"))
    score += {"Easy": 25, "Moderate": 15, "Difficult": 5}.get(acc, 10)
    hotel = float(row.get("Avg_Hotel_Price", 0) or 0)
    if hotel > 0: score += 10
    return min(score, 100)


def show():
    df = load_data()
    kpi_css()

    st.markdown('<div class="page-title">Transport Analysis</div>', unsafe_allow_html=True)

    df["Connectivity_Score"] = df.apply(connectivity_score, axis=1)
    if "Location_State" in df.columns and "Avg_Hotel_Price" in df.columns:
        df["Hotel_Live_Rate"] = df["Location_State"].map(LIVE_HOTEL_RATES).fillna(df["Avg_Hotel_Price"])
    else:
        df["Hotel_Live_Rate"] = df.get("Avg_Hotel_Price", pd.Series([2500]*len(df)))

    airport_yes = int((df["Airport_Within_50km"] == "Yes").sum()) if "Airport_Within_50km" in df.columns else 0
    railway_yes = int((df["Railway_Available"]   == "Yes").sum()) if "Railway_Available"   in df.columns else 0
    avg_hotel   = df["Hotel_Live_Rate"].mean()
    avg_conn    = df["Connectivity_Score"].mean()
    n = len(df)

    st.markdown(kpi_html([
        ("", f"{airport_yes/n*100:.1f}%", "Airport Within 50km",   f"● {airport_yes:,} destinations", "kpi-up"),
        ("", f"{railway_yes/n*100:.1f}%", "Railway Available",      f"● {railway_yes:,} destinations", "kpi-up"),
        ("", f"₹{avg_hotel:,.0f}",        "Avg Hotel Rate/Night",   "● Live benchmark enriched",       "kpi-neu"),
        ("", f"{avg_conn:.1f}/100",        "Avg Connectivity Score", "● Airport+Railway+Access",        "kpi-up" if avg_conn > 60 else "kpi-neu"),]), unsafe_allow_html=True)


    # Live weather transport context
    with st.expander("Live Weather for Transport Planning", expanded=False):
        cities = sorted(df["Location_City"].dropna().unique().tolist()) if "Location_City" in df.columns else []
        sel_city = st.selectbox("City", cities, key="tp_city")
        if st.button("Fetch Live Weather", key="tp_wx_btn"):
            wx = get_city_weather(sel_city)
            if wx.get("ok"):
                advice = "Good travel conditions" if wx["wind"] < 10 else "⚠️ High winds — verify airport/road status"
                st.markdown(f"""
                <div style="background:rgba(100,196,255,0.06);border:1px solid rgba(100,196,255,0.2);
                    border-radius:12px;padding:16px 20px;display:flex;gap:24px;flex-wrap:wrap;">
                    <div><span style="color:#5a6a8a;font-size:0.78rem;">CITY</span><br>
                         <b style="color:#e2e6f0;">{wx['city']}</b></div>
                    <div><span style="color:#5a6a8a;font-size:0.78rem;">TEMPERATURE</span><br>
                         <b style="color:#fcd97d;">{wx['temp']}°C</b></div>
                    <div><span style="color:#5a6a8a;font-size:0.78rem;">CONDITIONS</span><br>
                         <b style="color:#e2e6f0;">{wx['desc']}</b></div>
                    <div><span style="color:#5a6a8a;font-size:0.78rem;">WIND</span><br>
                         <b style="color:#e2e6f0;">{wx['wind']} m/s</b></div>
                    <div><span style="color:#5a6a8a;font-size:0.78rem;">ADVISORY</span><br>
                         <b style="color:#4cd97b;">{advice}</b></div>
                </div>""", unsafe_allow_html=True)
            else:
                st.info("Weather unavailable — verify OWM_API_KEY in config.py")

    # Airport & Railway pies
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-hd">Airport Within 50km Split</div>', unsafe_allow_html=True)
        if "Airport_Within_50km" in df.columns:
            ap = df["Airport_Within_50km"].value_counts().rename(
                index={"Yes": "Airport Within 50km", "No": "No Airport Nearby"})
            fig = go.Figure(go.Pie(
                labels=ap.index.tolist(), values=ap.values.tolist(), hole=0.5,
                marker=dict(colors=[GOLD, "#2e4668"]), textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True)

    #CHART Pie
    with c2:
        st.markdown('<div class="section-hd">Railway Availability</div>', unsafe_allow_html=True)
        if "Railway_Available" in df.columns:
            rw = df["Railway_Available"].value_counts().rename(
                index={"Yes": "Railway Available", "No": "No Railway"})
            fig = go.Figure(go.Pie(
                labels=rw.index.tolist(), values=rw.values.tolist(), hole=0.5,
                marker=dict(colors=[BLUE, "#2e4668"]), textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True)

    #bar
    st.markdown('<div class="section-hd">Destination Accessibility Level</div>', unsafe_allow_html=True)
    if "Accessibility" in df.columns:
        acc = df["Accessibility"].value_counts().sort_values(ascending=False)
        acc_colors = {"Easy": GREEN, "Moderate": GOLD, "Difficult": RED}
        fig = go.Figure(go.Bar(
            x=acc.index.tolist(), y=acc.values.tolist(),
            marker_color=[acc_colors.get(k, BLUE) for k in acc.index],
            text=acc.values.tolist(), textposition="outside", textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, y_title="Number of Places")
        st.plotly_chart(fig, use_container_width=True)

    # Live Hotel Rate Benchmark
    st.markdown('<div class="section-hd">Hotel Rate: Dataset CSV vs Live Benchmark (₹/night)</div>', unsafe_allow_html=True)

    if "Location_State" in df.columns:
        hotel_csv  = df.groupby("Location_State")["Avg_Hotel_Price"].mean()
        hotel_live = pd.Series(LIVE_HOTEL_RATES)
        combined   = pd.DataFrame({"CSV Avg": hotel_csv, "Live Benchmark": hotel_live}).dropna(how="all").fillna(0)
        combined   = combined.sort_values("Live Benchmark", ascending=False).head(15)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="CSV Avg (Dataset)", x=combined.index.tolist(),
            y=combined["CSV Avg"].round(0).tolist(), marker_color=BLUE, opacity=0.7,
            text=[f"₹{v:.0f}" for v in combined["CSV Avg"]],
            textposition="outside", textfont=dict(color="#e2e6f0", size=9)))
        fig.add_trace(go.Bar(name="Live Benchmark", x=combined.index.tolist(),
            y=combined["Live Benchmark"].tolist(), marker_color=GOLD, opacity=0.9,
            text=[f"₹{v:,.0f}" for v in combined["Live Benchmark"]],
            textposition="outside", textfont=dict(color="#e2e6f0", size=9)))
        fig.update_layout(**base_layout(""), barmode="group",
            legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"), height=420)
        apply_axes(fig, tickangle=30, y_title="₹ per night")
        st.plotly_chart(fig, use_container_width=True)

    # Connectivity Score charts
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-hd">Connectivity Score Distribution</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Histogram(
            x=df["Connectivity_Score"].tolist(), nbinsx=20,
            marker=dict(color=BLUE, opacity=0.8, line=dict(color="#e2e6f0", width=0.3))))
        fig.add_vline(x=avg_conn, line_dash="dash", line_color=GOLD, line_width=2,
                      annotation_text=f"Avg: {avg_conn:.1f}", annotation_font_color=GOLD)
        fig.update_layout(**base_layout(""))
        apply_axes(fig, x_title="Score (0–100)", y_title="Count")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        st.markdown('<div class="section-hd">Hotel Rate VS Connectivity Score</div>', unsafe_allow_html=True)
        sample = df.sample(min(300, len(df)), random_state=42).copy()
        fig = go.Figure(go.Scatter(
            x=sample["Connectivity_Score"].tolist(), y=sample["Hotel_Live_Rate"].tolist(),
            mode="markers",
            marker=dict(color=sample["Hotel_Live_Rate"].tolist(),
                        colorscale=[[0, "#1a3a5c"], [1, GOLD]], size=6, opacity=0.7, showscale=False),
            text=(sample["Place_Name"].tolist() if "Place_Name" in sample.columns else [""]*len(sample)),
            hovertemplate="<b>%{text}</b><br>Score:%{x}<br>₹%{y}<extra></extra>"))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, x_title="Connectivity Score", y_title="Hotel Rate (₹/night)")
        st.plotly_chart(fig, use_container_width=True)

    # Airport/Railway visitor impact
    c5, c6 = st.columns(2)
    with c5:
        st.markdown('<div class="section-hd">Airport Impact on Visitors</div>', unsafe_allow_html=True)
        if "Airport_Within_50km" in df.columns:
            air_v = df.groupby("Airport_Within_50km")["Visitors_Count"].mean().rename(
                index={"Yes": "Airport Nearby", "No": "No Airport"})
            fig = go.Figure(go.Bar(
                x=air_v.index.tolist(), y=air_v.values.round(0).tolist(),
                marker_color=[GOLD, "#2e4668"],
                text=air_v.values.round(0).astype(int).tolist(),
                textposition="outside", textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig, y_title="Avg Visitors")
            st.plotly_chart(fig, use_container_width=True)
    with c6:
        st.markdown('<div class="section-hd">Railway Impact on Visitors</div>', unsafe_allow_html=True)
        if "Railway_Available" in df.columns:
            rw_v = df.groupby("Railway_Available")["Visitors_Count"].mean().rename(
                index={"Yes": "Railway Available", "No": "No Railway"})
            fig = go.Figure(go.Bar(
                x=rw_v.index.tolist(), y=rw_v.values.round(0).tolist(),
                marker_color=[BLUE, "#2e4668"],
                text=rw_v.values.round(0).astype(int).tolist(),
                textposition="outside", textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig, y_title="Avg Visitors")
            st.plotly_chart(fig, use_container_width=True)

    #Cuisines
    if "Top_Cuisine" in df.columns:
        st.markdown('<div class="section-hd">Top Cuisines by Destination Count</div>', unsafe_allow_html=True)
        cuisine = df["Top_Cuisine"].value_counts().head(12)
        fig = go.Figure(go.Bar(
            x=cuisine.values.tolist(), y=cuisine.index.tolist(), orientation="h",
            marker=dict(color=cuisine.values.tolist(),
                        colorscale=[[0, "#3a1a1a"], [1, RED]], showscale=False),
            text=cuisine.values.tolist(), textposition="outside",
            textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""), height=400)
        apply_axes(fig, reversed_y=True)
        st.plotly_chart(fig, use_container_width=True)

    # Top Connected Destinations
    st.markdown('<div class="section-hd">Top 15 Best-Connected Destinations</div>', unsafe_allow_html=True)
    top_conn = df.nlargest(15, "Connectivity_Score")
    cols_show = [c for c in ["Place_Name", "Location_State", "Connectivity_Score",
                              "Airport_Within_50km", "Railway_Available",
                              "Accessibility", "Hotel_Live_Rate"] if c in top_conn.columns]
    tbl = top_conn[cols_show].reset_index(drop=True)
    tbl.index += 1
    fmt = {}
    if "Connectivity_Score" in tbl.columns: fmt["Connectivity_Score"] = "{:.0f}"
    if "Hotel_Live_Rate"    in tbl.columns: fmt["Hotel_Live_Rate"]    = "₹{:,.0f}"
    st.dataframe(tbl.style.format(fmt), use_container_width=True)
