import streamlit as st
import requests

OWM_API_KEY = "5e45ff7ff47de25dd4f42da2023d4d26"
try:
    from config import OWM_API_KEY as api_key
    if api_key and len(api_key) > 10:
        OWM_API_KEY = api_key
except Exception:
    pass

TOP_CITIES = ["Mumbai", "Delhi", "Jaipur", "Goa", "Shimla", "Kochi"]

@st.cache_data(ttl=900, show_spinner=False)
def get_live_weather_strip() -> list:
    results = []
    for city in TOP_CITIES:
        try:
            r = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": f"{city},IN", "appid": OWM_API_KEY, "units": "metric"},
                timeout=4)
            if r.status_code == 200:
                d = r.json()
                results.append({
                    "city": city,
                    "temp": round(d["main"]["temp"], 1),
                    "desc": d["weather"][0]["description"].title(),
                    "humidity": d["main"]["humidity"],
                })
        except Exception:
            pass
    return results


def render_weather_strip():
    wx = get_live_weather_strip()
    if not wx:
        return
    st.markdown('<div class="section-hd">Live Weather Of Top Tourism Cities</div>', unsafe_allow_html=True)
    cols = st.columns(len(wx))
    for i, w in enumerate(wx):
        with cols[i]:
            color = "#e05c5c" if w["temp"] > 38 else "#fcd97d" if w["temp"] > 30 else "#64c4ff"
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
                border-radius:10px;padding:12px;text-align:center;">
                <div style="font-size:0.78rem;color:#5a6a8a;font-weight:600;">{w['city']}</div>
                <div style="font-size:1.3rem;font-weight:900;color:{color};margin:4px 0;">{w['temp']}°C</div>
                <div style="font-size:0.7rem;color:#7a8aaa;">{w['desc']}</div>
                <div style="font-size:0.68rem;color:#5a6a8a;">💧 {w['humidity']}%</div>
            </div>""", unsafe_allow_html=True)
