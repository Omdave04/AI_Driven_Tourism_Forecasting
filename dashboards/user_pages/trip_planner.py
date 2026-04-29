import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import requests
import os, sys, datetime


from dashboards.ml_cache import get_ml_cache as get_cache
from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED
from config import OWM_API_KEY

CROWD_COLORS_LOCAL = {"Low": "#4cd97b", "Medium": "#fcd97d",
                      "High": "#e05c5c", "Extreme": "#a855f7"}
LEVEL_NUM          = {"Low": 0, "Medium": 1, "High": 2, "Extreme": 3}
SLOTS              = ["Places to visit", "Place to visit"]


#  ML loader cache_resource = loaded once per process
@st.cache_resource
def load_ml_models():
    try:
        from ml_models.rf_classifier     import predict_crowd_level
        from ml_models.rf_regressor      import predict_visitors
        from ml_models.isolation_forest  import check_anomaly
        from ml_models.cosine_similarity import suggest_moderate_alternative
        return predict_crowd_level, predict_visitors, check_anomaly, \
               suggest_moderate_alternative, True
    except Exception:
        return None, None, None, None, False


# Geocode city via Nominatim  CSV fallback
@st.cache_data(ttl=86400, show_spinner=False)
def geocode(city: str, df_raw: pd.DataFrame) -> tuple:
    """Nominatim primary, CSV lat/lon average fallback."""
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{city}, India", "format": "json", "limit": 1},
            headers={"User-Agent": "AI-Demand-Tourism-Forecasting/1.0 (aidemandtourisumforecasting@gmail.com)"},
            timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            if data:
                return float(data[0]["lat"]), float(data[0]["lon"])
    except Exception:
        pass
    rows = df_raw[df_raw["Location_City"] == city].dropna(subset=["Latitude","Longitude"])
    if len(rows):
        return float(rows["Latitude"].mean()), float(rows["Longitude"].mean())
    return 22.5, 82.5


# nearby hotels/restaurants
@st.cache_data(ttl=3600, show_spinner=False)
def overpass_nearby(lat: float, lon: float, radius_m: int = 3000) -> pd.DataFrame:
    """Overpass API (OSM) — free, no key, cached 1 h per city."""
    try:
        q = f"""[out:json][timeout:12];
        (node["tourism"="hotel"](around:{radius_m},{lat},{lon});
         node["tourism"="guest_house"](around:{radius_m},{lat},{lon});
         node["amenity"="restaurant"](around:{radius_m},{lat},{lon});
         node["amenity"="cafe"](around:{radius_m},{lat},{lon});
        );out body;"""
        resp = requests.post("https://overpass-api.de/api/interpreter",
                             data={"data": q}, timeout=14)
        if resp.status_code != 200:
            return pd.DataFrame()
        rows = []
        for el in resp.json().get("elements", [])[:30]:
            tags = el.get("tags", {})
            name = tags.get("name", "")
            if not name:
                continue
            cat  = ("Hotel"      if tags.get("tourism") in ("hotel","guest_house")
                    else "Restaurant" if tags.get("amenity") == "restaurant"
                    else "Café")
            elat = el.get("lat", lat)
            elon = el.get("lon", lon)
            dist = round(((elat - lat)**2 + (elon - lon)**2)**0.5 * 111, 2)
            rows.append({"Name": name, "Category": cat,
                         "Lat": elat, "Lon": elon, "Distance_km": dist})
        df = pd.DataFrame(rows)
        return df.sort_values("Distance_km").reset_index(drop=True) if len(df) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


# OWM 7-day forecast
@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(city: str, api_key: str) -> list:
    """7-day OWM forecast, cached 30 min per city."""
    if not api_key:
        return []
    for q in [f"{city},IN", city]:
        try:
            resp = requests.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={"q": q, "appid": api_key, "units": "metric", "cnt": 40},
                timeout=6)
            if resp.status_code == 200:
                seen, days = set(), []
                for item in resp.json().get("list", []):
                    d = item["dt_txt"][:10]
                    if d not in seen:
                        seen.add(d)
                        days.append({
                            "date":     d,
                            "temp":     round(item["main"]["temp"], 1),
                            "feels":    round(item["main"].get("feels_like", item["main"]["temp"]), 1),
                            "humidity": item["main"].get("humidity", "—"),
                            "desc":     item["weather"][0]["description"].title(),
                            "wind":     round(item.get("wind",{}).get("speed", 0), 1),
                        })
                    if len(days) == 7:
                        break
                return days
        except Exception:
            continue
    return []


def weather_for_date(forecast: list, target_date) -> dict:
    t = str(target_date)
    for e in forecast:
        if e.get("date") == t:
            return e
    return forecast[0] if forecast else {"temp": "—", "desc": "—", "humidity": "—"}


# Row encoder for ML models
def encode_row(row: dict, day_idx: int = 0, month: int = 6) -> dict:
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    out = dict(row)
    out["Season_Num"]     = SEASON_MAP.get(str(row.get("Season", "")), 2)
    out["Month_Num"]      = month
    out["Day_Num"]        = day_idx % 7
    out["Is_Weekend_Num"] = 1 if (day_idx % 7) >= 5 else 0
    out["Airport_Num"]    = 1 if row.get("Airport_Within_50km") == "Yes" else 0
    out["Railway_Num"]    = 1 if row.get("Railway_Available")   == "Yes" else 0
    out["Place_Age"]      = 2025 - int(row.get("Establishment_Year", 1990) or 1990)
    for col in ["Place_Type","Zone","Weather_Type","Tourist_Type","Accessibility","Location_State"]:
        out[f"{col}_Enc"] = 0
    return out


# Smart 2-slot-per-day place scheduler
def schedule_places(places: list, num_days: int) -> list:
    n = len(places)
    if n == 0:
        return [["—", "—"]] * num_days
    if n == 1:
        return [[places[0], places[0]]] * num_days
    if n == 2:
        return [[places[0], places[1]] if i % 2 == 0 else [places[1], places[0]]
                for i in range(num_days)]
    schedule, pointer = [], 0
    for _ in range(num_days):
        schedule.append([places[pointer % n], places[(pointer + 1) % n]])
        pointer += 2
    return schedule


# Styled HTML email body
def build_email_html(dest_city, num_days, start_date, end_date,
                      trip_type, budget, itinerary,
                      hotel_total, food_total, total_ticket,
                      transport, grand_total, remaining) -> str:
    days_html = ""
    for day in itinerary:
        days_html += (
            f"<div style='margin-bottom:20px;background:#f8faff;border-radius:10px;"
            f"padding:16px 20px;border-left:4px solid #1a56db;'>"
            f"<h3 style='color:#1a56db;margin:0 0 12px 0;'>"
            f"Day {day['day']} — {day['date']}</h3>")
        for p in day["places"]:
            cc = {"Low":"#16a34a","Medium":"#d97706",
                  "High":"#dc2626","Extreme":"#7c3aed"}.get(p["crowd"],"#1a56db")
            alt_ln = (f"<br><span style='color:#666;font-size:0.85rem;'>"
                      f"Alternative: <b>{p['alt']}</b></span>") if p.get("alt") else ""
            w   = p.get("weather", {})
            w_s = (f"&nbsp;·&nbsp;🌤️ {w['desc']} {w['temp']}°C"
                   if w.get("temp") and w["temp"] != "—" else "")
            days_html += (
                f"<div style='background:#fff;border-radius:8px;padding:10px 14px;"
                f"margin-bottom:8px;border-left:3px solid {cc};'>"
                f"<b>{p['slot']}:</b> <b style='color:#1a56db;'>{p['name']}</b>"
                f"&nbsp;·&nbsp;{p['type']}"
                f"&nbsp;·&nbsp;<span style='color:{cc};font-weight:600;'>{p['crowd']}</span>"
                f"&nbsp;·&nbsp;⭐{p['rating']:.1f}&nbsp;·&nbsp;🎟️₹{p['ticket']:.0f}"
                f"&nbsp;·&nbsp;{p['risk']}{w_s}{alt_ln}</div>")
        w_d = day["weather"]
        w_line = f"🌤️ {w_d.get('desc','—')}"
        if w_d.get("temp") and w_d["temp"] != "—":
            w_line += f" | 🌡️ {w_d['temp']}°C"
        days_html += (
            f"<div style='font-size:0.82rem;color:#64748b;margin-top:8px;"
            f"padding-top:8px;border-top:1px solid #e2e8f0;'>"
            f"{w_line} | 🏨 ₹{day['hotel']:.0f}/night | 🍽️ ₹{day['food']:.0f}/day"
            f"</div></div>")

    rem_color = "#16a34a" if remaining >= 0 else "#dc2626"
    rem_label = "Within Budget ✅" if remaining >= 0 else "Over Budget ⚠️"
    d = itinerary[-1] if itinerary else {}
    return f"""
    <h1 style='color:#1a56db;font-size:1.6rem;'>🗺️ Your {num_days}-Day {dest_city} Trip Plan</h1>
    <table style='width:100%;background:#f0f7ff;border-radius:10px;padding:14px 18px;
                  margin-bottom:20px;font-size:0.9rem;color:#334155;'>
      <tr><td><b>📍 Destination:</b> {dest_city}</td><td><b>👨‍👩‍👧 Trip Type:</b> {trip_type}</td></tr>
      <tr><td><b>📆 Dates:</b> {start_date} → {end_date}</td><td><b>💰 Budget:</b> ₹{budget:,}</td></tr>
    </table>
    <h2 style='color:#1a56db;font-size:1.2rem;'>📅 Day-by-Day Itinerary</h2>
    {days_html}
    <h2 style='color:#1a56db;font-size:1.2rem;'>💰 Cost Summary</h2>
    <table style='width:100%;border-collapse:collapse;font-size:0.9rem;'>
      <tr style='background:#1a56db;color:#fff;'>
        <th style='padding:10px;text-align:left;'>Category</th>
        <th style='padding:10px;text-align:right;'>Amount</th>
        <th style='padding:10px;text-align:right;'>Detail</th></tr>
      <tr style='background:#f8faff;'><td style='padding:9px 10px;'>🏨 Hotels</td>
        <td style='padding:9px 10px;text-align:right;'>₹{hotel_total:,.0f}</td>
        <td style='padding:9px 10px;text-align:right;'>₹{d.get("hotel",0):.0f}/night × {num_days}</td></tr>
      <tr><td style='padding:9px 10px;'>🍽️ Food</td>
        <td style='padding:9px 10px;text-align:right;'>₹{food_total:,.0f}</td>
        <td style='padding:9px 10px;text-align:right;'>₹{d.get("food",0):.0f}/day × {num_days}</td></tr>
      <tr style='background:#f8faff;'><td style='padding:9px 10px;'>🎟️ Tickets</td>
        <td style='padding:9px 10px;text-align:right;'>₹{total_ticket:,.0f}</td>
        <td style='padding:9px 10px;text-align:right;'>All places combined</td></tr>
      <tr><td style='padding:9px 10px;'>🚌 Transport</td>
        <td style='padding:9px 10px;text-align:right;'>₹{transport:,.0f}</td>
        <td style='padding:9px 10px;text-align:right;'>Estimated</td></tr>
      <tr style='background:#1a56db;color:#fff;font-weight:700;'>
        <td style='padding:10px;'>TOTAL</td>
        <td style='padding:10px;text-align:right;'>₹{grand_total:,.0f}</td>
        <td style='padding:10px;text-align:right;'>—</td></tr>
      <tr style='background:{rem_color}22;font-weight:700;'>
        <td style='padding:10px;color:{rem_color};'>Remaining ({rem_label})</td>
        <td style='padding:10px;text-align:right;color:{rem_color};'>₹{remaining:,.0f}</td>
        <td style='padding:10px;text-align:right;color:{rem_color};'>—</td></tr>
    </table>
    <p style='color:#64748b;font-size:0.82rem;margin-top:20px;'>
      🤖 Crowd predictions: RF Classifier · Risk: Isolation Forest ·
      Weather: OpenWeatherMap · Nearby: Overpass OSM ·
      Generated by AI Demand Tourism Forecasting
    </p>"""


# Main page
def show():
    df_raw = load_data()
    kpi_css()

    predict_crowd_level, predict_visitors, check_anomaly, \
        suggest_moderate_alternative, ML_OK = load_ml_models()

    st.markdown('<div class="page-title">Trip Planner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Day by Day Trip Planner using ML Models Predecton and also weather, hotels and restaurants Predicted</div>',
        unsafe_allow_html=True)
    cities = sorted(df_raw["Location_City"].dropna().unique().tolist()) if "Location_City" in df_raw.columns else []
    c1, c2, c3 = st.columns(3)
    with c1: dest_city  = st.selectbox("Destination City", cities, key="tp_city")
    with c2: budget     = st.number_input("Total Budget (₹)", 1000, 500000, 15000, 500, key="tp_budget")
    with c3: trip_type  = st.selectbox("Trip Type", ["Solo","Couple","Family","Group"], key="tp_type")

    c4, c5, c6 = st.columns(3)
    with c4: start_date = st.date_input("Start Date", datetime.date.today(), key="tp_start")
    with c5: end_date   = st.date_input("End Date",
                                         datetime.date.today() + datetime.timedelta(days=3), key="tp_end")
    with c6: hotel_tier = st.selectbox(
        "Hotel Budget",
        ["Budget (₹100–₹1000)", "Medium (₹1000–₹2200)", "Premium (₹2200+)"],
        key="tp_hotel_tier")

    HOTEL_RANGES = {
        "Budget (₹100–₹1000)":  (100,  1000),
        "Medium (₹1000–₹2200)": (1000, 2200),
        "Premium (₹2200+)":     (2200, 99999),
    }
    TIER_DEFAULTS = {
        "Budget (₹100–₹1000)": 700,
        "Medium (₹1000–₹2200)": 1500,
        "Premium (₹2200+)": 3000,
    }

    if not st.button("Generate Trip Plan", use_container_width=True, key="tp_generate"):
        # Show email section from previous generation if it exists
        if "tp_itinerary" in st.session_state and st.session_state["tp_itinerary"]:
            render_email_section()
        return

    # Validate dates
    num_days = (end_date - start_date).days
    if num_days <= 0:
        st.warning("End date must be after start date.")
        return

    with st.spinner("Building your trip plan…"):
        h_min, h_max = HOTEL_RANGES[hotel_tier]

        # All city CSV places
        city_raw = df_raw[df_raw["Location_City"] == dest_city].copy() if dest_city else pd.DataFrame()
        city_df  = (city_raw.sort_values("Visitors_Count", ascending=False)
                             .drop_duplicates("Place_Name")
                             .reset_index(drop=True)
                   ) if len(city_raw) else df_raw.drop_duplicates("Place_Name").reset_index(drop=True)
        if not len(city_df):
            st.warning(f"No places found for {dest_city}.")
            return

        total_unique = len(city_df)

        # Hotel price clamped to chosen tier
        if "Avg_Hotel_Price" in city_df.columns and len(city_df):
            raw_med = float(city_df["Avg_Hotel_Price"].median())
            hotel_per_night = float(np.clip(raw_med, h_min, h_max - 1))
        else:
            hotel_per_night = TIER_DEFAULTS.get(hotel_tier, 1500)

        per_day_food = {"Solo": 600, "Couple": 1200, "Family": 2000, "Group": 3000}.get(trip_type, 800)
        city_places  = city_df["Place_Name"].drop_duplicates().tolist()
        place_index  = city_df.drop_duplicates("Place_Name").set_index("Place_Name")
        schedule     = schedule_places(city_places, num_days)

        #  Geocode + weather + overpass
        c_lat, c_lon = geocode(dest_city, df_raw)
        forecast     = get_weather(dest_city, OWM_API_KEY)
        nearby_df    = overpass_nearby(c_lat, c_lon, radius_m=3000)

        alt_cache    = {}
        itinerary    = []
        total_ticket = 0.0

        for day_idx, day_places in enumerate(schedule):
            day_date = start_date + datetime.timedelta(days=day_idx)
            day_info = {"day": day_idx + 1, "date": str(day_date), "places": []}

            for slot, pname in zip(SLOTS, day_places):
                if pname == "—" or pname not in place_index.index:
                    day_info["places"].append({
                        "slot": slot, "name": "—", "crowd": "—", "visitors": 0,
                        "risk": "—", "ticket": 0.0, "alt": "", "type": "—",
                        "rating": 0.0, "best_time": "—", "aqi": 0.0,
                        "weather": {}, "city": dest_city})
                    continue

                r_row = place_index.loc[pname]
                r     = r_row.iloc[0] if isinstance(r_row, pd.DataFrame) else r_row
                enc   = encode_row(r.to_dict(), day_idx=day_idx, month=day_date.month)

                # ML predictions
                crowd    = predict_crowd_level(enc) if ML_OK else "Medium"
                visitors = int(predict_visitors(enc)) if ML_OK else int(r.get("Visitors_Count", 200) or 200)
                risk_res = (check_anomaly({
                    "Visitors_Count":  float(r.get("Visitors_Count", 200)  or 200),
                    "Revenue":         float(r.get("Revenue",         0)   or 0),
                    "Ticket_Price":    float(r.get("Ticket_Price",    0)   or 0),
                    "Avg_AQI":         float(r.get("Avg_AQI",         100) or 100),
                    "Avg_Rainfall_mm": float(r.get("Avg_Rainfall_mm", 50)  or 50),
                    "Avg_Temperature": float(r.get("Avg_Temperature", 28)  or 28),
                    "Google_Rating":   float(r.get("Google_Rating",   4.3) or 4.3),
                }) if ML_OK else {"label": "✅ Normal"})

                ticket = float(r.get("Ticket_Price", 0) or 0)
                total_ticket += ticket

                # Cosine alternative if High/Extreme crowd
                alt = ""
                if ML_OK and crowd in ["High", "Extreme"]:
                    if pname not in alt_cache:
                        try:
                            alts = suggest_moderate_alternative(pname, top_n=1)
                            alt_cache[pname] = alts.iloc[0]["Place_Name"] if len(alts) else ""
                        except Exception:
                            alt_cache[pname] = ""
                    alt = alt_cache[pname]

                pw = weather_for_date(forecast, day_date)
                day_info["places"].append({
                    "slot": slot, "name": pname, "city": dest_city,
                    "crowd": crowd, "visitors": visitors,
                    "risk": risk_res.get("label", "✅ Normal"),
                    "ticket": ticket, "alt": alt,
                    "type":      str(r.get("Place_Type",        "—")),
                    "rating":    float(r.get("Google_Rating",   4.3) or 4.3),
                    "best_time": str(r.get("Best_Time_to_Visit","—")),
                    "aqi":       float(r.get("Avg_AQI",         0)   or 0),
                    "weather":   pw,
                })

            day_info["weather"]     = weather_for_date(forecast, day_date)
            day_info["hotel"]       = hotel_per_night
            day_info["food"]        = per_day_food
            day_info["nearby_df"]   = nearby_df   # same Overpass result for whole city
            itinerary.append(day_info)

    #  Costs
    hotel_total = hotel_per_night * num_days
    food_total  = per_day_food    * num_days
    transport   = min(budget * 0.1, 2000.0)
    grand_total = hotel_total + food_total + total_ticket + transport
    remaining   = budget - grand_total

    # Save to session_state for email section persists after rerun
    st.session_state.update({
        "tp_itinerary":     itinerary,
        "tp_r_dest_city":   dest_city,
        "tp_r_num_days":    num_days,
        "tp_r_start_date":  start_date,
        "tp_r_end_date":    end_date,
        "tp_r_trip_type":   trip_type,
        "tp_r_budget":      budget,
        "tp_r_hotel_total": hotel_total,
        "tp_r_food_total":  food_total,
        "tp_r_ticket_total":total_ticket,
        "tp_r_transport":   transport,
        "tp_r_grand_total": grand_total,
        "tp_r_remaining":   remaining,
        "tp_r_unique":      total_unique,
        "tp_r_city_df":     city_df,
    })

    # KPIs
    crowd_levels = [p["crowd"] for d in itinerary for p in d["places"] if p["crowd"] != "—"]
    avg_crowd_n  = np.mean([LEVEL_NUM.get(c, 1) for c in crowd_levels]) if crowd_levels else 1
    avg_crowd    = ["Low", "Medium", "High", "Extreme"][int(round(avg_crowd_n))]
    st.markdown(kpi_html([
        ("", f"₹{grand_total:,.0f}", "Total Estimated Cost",
         "● Hotels+Food+Tickets+Transport", "kpi-neu"),
        ("", f"₹{remaining:,.0f}",   "Budget Remaining",
         "▲ Within budget" if remaining >= 0 else "▼ Over budget",
         "kpi-up" if remaining >= 0 else "kpi-down"),
        ("", f"{total_unique}",       "Unique Places in City",
         f"● {num_days * 2} slots across {num_days} days", "kpi-neu"),
        ("", avg_crowd,               "Avg RF Crowd Level",
         "● RF Classifier prediction",
         "kpi-down" if avg_crowd in ["High","Extreme"] else "kpi-up"),
    ]), unsafe_allow_html=True)

    # Day-by-Day Itinerary
    st.markdown('<div class="section-hd">Day by Day Trip Plan</div>', unsafe_allow_html=True)
    for day in itinerary:
        with st.expander(f"Day {day['day']} — {day['date']}", expanded=(day["day"] == 1)):
            for p in day["places"]:
                if p["name"] == "—":
                    continue
                cc      = CROWD_COLORS_LOCAL.get(p["crowd"], BLUE)
                alt_str = (f"<br><b>Cosine Alternative:</b> {p['alt']}"
                           if p.get("alt") else "")
                pw      = p.get("weather", {})
                w_tag   = ""
                if pw.get("temp") and pw["temp"] != "—":
                    w_tag = (f"&nbsp;·&nbsp;<span style='color:#5a6a8a;font-size:0.78rem;'>"
                             f"🌤️ {pw.get('desc','—')} {pw['temp']}°C "
                             f"💧{pw.get('humidity','—')}%</span>")
                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.03);border-left:3px solid {cc};
                    border-radius:8px;padding:10px 14px;margin-bottom:8px;">
                    <b style="color:#e2e6f0;">{p['slot']}:</b>
                    <span style="color:{cc};font-weight:700;"> {p['name']}</span>
                    &nbsp;·&nbsp;<span style="color:#5a6a8a;">{p['type']}</span>
                    &nbsp;·&nbsp;<span style="background:{cc}22;color:{cc};padding:2px 7px;
                        border-radius:12px;font-size:0.78rem;">{p['crowd']}</span>
                    &nbsp;·&nbsp;<span style="color:#5a6a8a;">⭐ {p['rating']:.1f}</span>
                    &nbsp;·&nbsp;<span style="color:#5a6a8a;">₹{p['ticket']:.0f}</span>
                    &nbsp;·&nbsp;<span style="color:#5a6a8a;">{p['risk']}</span>
                    {w_tag}{alt_str}
                </div>""", unsafe_allow_html=True)

            w = day["weather"]
            w_line = f"🌤️ {w.get('desc','—')}"
            if w.get("temp") and w["temp"] != "—":
                w_line += f" | 🌡️ {w['temp']}°C"
            else:
                w_line += " (add OWM_API_KEY in config.py for live weather)"
            st.markdown(f"""
            <div style="font-size:0.82rem;color:#5a6a8a;padding:6px 4px;
                border-top:1px solid rgba(255,255,255,0.05);margin-top:4px;">
                {w_line}
                &nbsp;|&nbsp; Hotel: ₹{day['hotel']:.0f}/night
                &nbsp;|&nbsp; Food: ₹{day['food']:.0f}/day
            </div>""", unsafe_allow_html=True)

            # Show Overpass nearby if available
            nb = day.get("nearby_df", pd.DataFrame())
            if len(nb):
                with st.expander("Nearby Hotels & Restaurants", expanded=False):
                    st.dataframe(nb[["Name","Category","Distance_km"]].head(10),
                                 use_container_width=True, hide_index=True)

    # Charts
    cats = ["Hotels", "Food", "Tickets", "Transport"]
    vals = [hotel_total, food_total, total_ticket, transport]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(x=cats, y=vals,
            marker_color=[GOLD, GREEN, BLUE, RED],
            text=[f"₹{v:,.0f}" for v in vals],
            textposition="outside", textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout("Budget Breakdown"))
        apply_axes(fig, y_title="Amount (₹)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure(go.Pie(labels=cats, values=vals, hole=0.5,
            marker=dict(colors=[GOLD, GREEN, BLUE, RED]),
            textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout("Budget Allocation %"))
        st.plotly_chart(fig, use_container_width=True)

    # Line: crowd per day
    day_labels = [f"Day {d['day']}" for d in itinerary]
    day_crowds = []
    for d in itinerary:
        cs = [LEVEL_NUM.get(p["crowd"], 1) for p in d["places"] if p["crowd"] != "—"]
        day_crowds.append(round(np.mean(cs), 2) if cs else 1)
    fig = go.Figure(go.Scatter(
        x=day_labels, y=day_crowds,
        mode="lines+markers+text",
        line=dict(color=GOLD, width=2.5),
        marker=dict(size=8, color=[GREEN if v < 1 else GOLD if v < 2 else RED for v in day_crowds]),
        text=[["Low","Medium","High","Extreme"][int(round(v))] for v in day_crowds],
        textposition="top center", textfont=dict(color="#e2e6f0")))
    fig.update_layout(**base_layout("Crowd Level per Day"))
    apply_axes(fig, y_title="Crowd (0=Low · 3=Extreme)")
    st.plotly_chart(fig, use_container_width=True)

    # Cost Breakdown Table
    st.markdown('<div class="section-hd">Cost Breakdown</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        {"Category":"Hotels",   "Cost":f"₹{hotel_total:,.0f}",  "Detail":f"₹{hotel_per_night:.0f}/night × {num_days} nights"},
        {"Category":"Food",     "Cost":f"₹{food_total:,.0f}",   "Detail":f"₹{per_day_food:.0f}/day × {num_days} days"},
        {"Category":"Tickets",  "Cost":f"₹{total_ticket:,.0f}", "Detail":"All places combined"},
        {"Category":"Transport","Cost":f"₹{transport:,.0f}",    "Detail":"Estimated (10% of budget)"},
        {"Category":"TOTAL",    "Cost":f"₹{grand_total:,.0f}",  "Detail":"—"},
        {"Category":"Remaining","Cost":f"₹{remaining:,.0f}",    "Detail":"Within budget" if remaining >= 0 else "⚠️ Over budget"},
    ]), use_container_width=True, hide_index=True)

    # All city places
    st.markdown('<div class="section-hd">All Places in This City</div>', unsafe_allow_html=True)
    show_cols = [c for c in ["Place_Name","Place_Type","Google_Rating","Ticket_Price",
                              "Avg_Hotel_Price","Best_Time_to_Visit","Accessibility","Avg_AQI"]
                 if c in city_df.columns]
    st.dataframe(city_df[show_cols].reset_index(drop=True),
                 use_container_width=True, hide_index=True)

    render_email_section()


def render_email_section():
    """Renders the email section. Lives outside generate block so it persists after rerun."""
    if "tp_itinerary" not in st.session_state or not st.session_state["tp_itinerary"]:
        return

    st.markdown('<div class="section-hd">Email Your Trip Plan</div>', unsafe_allow_html=True)
    user_email = st.session_state.get("user_email", "")
    col_e, col_b = st.columns([3, 1])
    with col_e:
        send_to = st.text_input("Send to email", value=user_email, key="tp_email_addr")
    with col_b:
        st.markdown("<br>", unsafe_allow_html=True)
        send_btn = st.button("Send Trip Plan", use_container_width=True, key="tp_email_send")

    if not send_btn:
        return

    if not send_to or "@" not in send_to:
        st.warning("Please enter a valid email address.")
        return

    itin       = st.session_state["tp_itinerary"]
    city       = st.session_state["tp_r_dest_city"]
    ndays      = st.session_state["tp_r_num_days"]
    start      = st.session_state["tp_r_start_date"]
    end        = st.session_state["tp_r_end_date"]
    ttype      = st.session_state["tp_r_trip_type"]
    budg       = st.session_state["tp_r_budget"]
    htotal     = st.session_state["tp_r_hotel_total"]
    ftotal     = st.session_state["tp_r_food_total"]
    ttotal     = st.session_state["tp_r_ticket_total"]
    trans      = st.session_state["tp_r_transport"]
    grand      = st.session_state["tp_r_grand_total"]
    rem        = st.session_state["tp_r_remaining"]

    with st.spinner("Sending email…"):
        try:
            from auth.smtp_utils import send_email, build_email_template, APP_NAME
            body    = build_email_html(city, ndays, start, end, ttype, budg, itin,
                                         htotal, ftotal, ttotal, trans, grand, rem)
            subject = f"Your {ndays}-Day {city} Trip Plan — {APP_NAME}"
            ok, msg = send_email(send_to, subject, build_email_template(body))
            if ok:
                st.success(f"Trip Plan sent to **{send_to}**!")

            else:
                st.error(f" Email failed: {msg}")
                st.info("Check SMTP_APP_PASSWORD in auth/smtp_utils.py")
        except Exception as e:
            st.error(f" {e}")
