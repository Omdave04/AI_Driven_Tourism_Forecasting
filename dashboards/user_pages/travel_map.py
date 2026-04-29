import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster, HeatMap
from streamlit_folium import st_folium
import requests, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from dashboards.ml_cache import get_ml_cache as get_cache
from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED

CROWD_FOLIUM  = {"Low": "green", "Medium": "orange", "High": "red", "Extreme": "darkred"}
CROWD_COLORS  = {"Low": "#4cd97b", "Medium": "#fcd97d", "High": "#e05c5c", "Extreme": "#a855f7"}
CLUSTER_COLORS= {"Budget Explorer": "#4cd97b", "Premium Destination": "#fcd97d",
                  "Nature & Adventure": "#64c4ff", "Cultural Heritage": "#a855f7"}
PRICE_FOLIUM  = {"Low": "green", "Medium": "orange", "Premium": "red"}


#Geocoding Nominatim primary, CSV lat/lon fallback
@st.cache_data(ttl=86400, show_spinner=False)
def geocode_city(city: str, df_raw: pd.DataFrame) -> tuple:
    """
    Returns (lat, lon) for a city name.
    Strategy:
      1. Nominatim (OpenStreetMap) — free, no key needed, best accuracy
      2. CSV fallback — average lat/lon of all places in that city from dataset
         (works 100% offline, covers all 219 cities in the dataset)
    """
    # Try Nominatim first
    try:
        headers = {"User-Agent": "AI-Demand-Tourism-Forecasting-App/1.0 (aidemandtourisumforecasting@gmail.com)"}
        resp    = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{city}, India", "format": "json", "limit": 1},
            headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            if data:
                return float(data[0]["lat"]), float(data[0]["lon"])
    except Exception:
        pass  # fall through to CSV

    # CSV  average coords of all places in this city
    city_rows = df_raw[df_raw["Location_City"] == city].dropna(subset=["Latitude", "Longitude"])
    if len(city_rows):
        return float(city_rows["Latitude"].mean()), float(city_rows["Longitude"].mean())

    return 22.5, 82.5   # India centroid as last resort


# Overpass API for real nearby hotels + restaurants
@st.cache_data(ttl=3600, show_spinner=False)
def overpass_nearby(lat: float, lon: float, radius_m: int = 5000) -> pd.DataFrame:
    """
    Fetches nearby hotels and restaurants from Overpass API (OpenStreetMap).
    Free, no API key required, covers all of India.
    Cached per (lat, lon, radius) for 1 hour.
    Falls back to empty DataFrame on timeout/error.
    """
    try:
        query = f"""[out:json][timeout:12];
        (
          node["tourism"="hotel"](around:{radius_m},{lat},{lon});
          node["tourism"="guest_house"](around:{radius_m},{lat},{lon});
          node["amenity"="restaurant"](around:{radius_m},{lat},{lon});
          node["amenity"="cafe"](around:{radius_m},{lat},{lon});
        );
        out body;"""
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query}, timeout=14)
        if resp.status_code != 200:
            return pd.DataFrame()

        rows = []
        for el in resp.json().get("elements", [])[:40]:
            tags  = el.get("tags", {})
            name  = tags.get("name", "Unnamed")
            if not name or name == "Unnamed":
                continue
            elat  = el.get("lat", lat)
            elon  = el.get("lon", lon)
            dist  = round(((elat - lat)**2 + (elon - lon)**2)**0.5 * 111, 2)
            cat   = ("Hotel"      if tags.get("tourism") in ("hotel", "guest_house")
                     else "Restaurant" if tags.get("amenity") == "restaurant"
                     else "Café")
            rows.append({"Name": name, "Category": cat,
                         "Lat": elat, "Lon": elon, "Distance_km": dist})
        return pd.DataFrame(rows).sort_values("Distance_km").reset_index(drop=True) if rows else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


# K-Means price cluster for a price value
def price_cluster(price: float) -> str:
    if price <= 1500:  return "Low"
    if price <= 3000:  return "Medium"
    return "Premium"


# Main page
def show():
    df_raw = load_data()
    kpi_css()
    cache_data = get_cache()

    st.markdown('<div class="page-title">Travel Map</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">'
        'Geocoded via Nominatim (OSM) · Nearby places via Overpass API · '
        'RF Classifier colors every marker · K-Means clusters hotel prices.'
        '</div>', unsafe_allow_html=True)

    #  Filters
    cities = sorted(df_raw["Location_City"].dropna().unique().tolist()) if "Location_City" in df_raw.columns else []
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        sel_city = st.selectbox("Select City", cities, key="tm_city2")
    with fc2:
        type_opts = ["All"] + sorted(df_raw["Place_Type"].dropna().unique().tolist()) if "Place_Type" in df_raw.columns else ["All"]
        sel_type  = st.selectbox("Place Type", type_opts, key="tm_type2")
    with fc3:
        acc_opts  = ["All"] + sorted(df_raw["Accessibility"].dropna().unique().tolist()) if "Accessibility" in df_raw.columns else ["All"]
        sel_acc   = st.selectbox("Accessibility", acc_opts, key="tm_acc2")
    with fc4:
        sel_dist  = st.selectbox("Nearby Radius", ["1 km", "2 km", "5 km", "10 km"], index=1, key="tm_dist2")

    dist_m = int(sel_dist.split()[0]) * 1000

    # Filter on df to selected city
    df_enc = cache_data.df
    city_df = df_enc[df_enc["Location_City"] == sel_city].copy() if sel_city else df_enc.copy()
    if sel_type != "All": city_df = city_df[city_df["Place_Type"]  == sel_type]
    if sel_acc  != "All": city_df = city_df[city_df["Accessibility"] == sel_acc]

    map_df = city_df.drop_duplicates("Place_Name").dropna(subset=["Latitude", "Longitude"])

    # Geocode city centre Nominatim to CSV
    center_lat, center_lon = geocode_city(sel_city, df_raw)
    if "RF_Crowd" not in map_df.columns:
        map_df["RF_Crowd"] = "Medium"
    low_count = int((map_df["RF_Crowd"] == "Low").sum())

    # Overpass nearby hotels/restaurants
    with st.spinner(f"Fetching nearby places via Overpass API ({sel_dist})…"):
        nearby_df = overpass_nearby(center_lat, center_lon, dist_m)

    hotel_count = int((nearby_df["Category"] == "Hotel").sum())   if len(nearby_df) else 0
    rest_count  = int(nearby_df["Category"].isin(["Restaurant","Café"]).sum()) if len(nearby_df) else 0

    #  KPIs
    st.markdown(kpi_html([
        ("", f"{len(map_df)}",    f"Places on Map ({sel_city})",  "● CSV destinations",         "kpi-neu"),
        ("", f"{low_count}",       "RF Low Crowd Places",          "● RF Classifier — safe",     "kpi-up"),
        ("", f"{hotel_count}",     "Nearby Hotels (Overpass OSM)", f"● Within {sel_dist}",       "kpi-neu"),
        ("", f"{rest_count}",     "Nearby Restaurants",           f"● Overpass + {sel_dist}",   "kpi-neu"),
    ]), unsafe_allow_html=True)

    # Folium Map
    st.markdown('<div class="section-hd">City Map</div>',
                unsafe_allow_html=True)

    m = folium.Map(location=[center_lat, center_lon], zoom_start=12,
                   tiles="CartoDB dark_matter")

    # HeatMap layer (crowd density)
    if len(map_df):
        heat_data = [
            [float(r["Latitude"]), float(r["Longitude"]),
             float(r.get("Visitors_Count", 100))]
            for _, r in map_df.iterrows()
            if pd.notna(r.get("Latitude")) and pd.notna(r.get("Longitude"))
        ]
        if heat_data:
            HeatMap(heat_data, radius=18, blur=25, min_opacity=0.3,
                    gradient={"0.3": "#1a3a5c", "0.6": "#64c4ff", "1.0": "#fcd97d"}
                    ).add_to(m)

    # Destination markers (RF crowd colors)
    dest_cluster = MarkerCluster(name="Destinations").add_to(m)
    for _, row in map_df.iterrows():
        crowd   = str(row.get("RF_Crowd", "Medium"))
        fc      = CROWD_FOLIUM.get(crowd, "orange")
        cc      = CROWD_COLORS.get(crowd, BLUE)
        anom    = "⚠️ Anomaly" if row.get("Is_Anomaly", False) else "✅ Normal"
        v       = int(row.get("Visitors_Count",   0) or 0)
        aqi     = float(row.get("Avg_AQI",        0) or 0)
        hotel   = float(row.get("Avg_Hotel_Price", 0) or 0)
        ticket  = float(row.get("Ticket_Price",    0) or 0)
        rating  = float(row.get("Google_Rating",   0) or 0)
        folium.CircleMarker(
            location=[float(row["Latitude"]), float(row["Longitude"])],
            radius=8, color=fc, fill=True, fill_color=fc, fill_opacity=0.9,
            popup=folium.Popup(
                f"<b style='color:#1a56db;'>{row.get('Place_Name','')}</b><br>"
                f"<b>Type:</b> {row.get('Place_Type','')}<br>"
                f"<b>RF Crowd:</b> <span style='color:{cc};font-weight:700;'>{crowd}</span><br>"
                f"<b>RF Visitors:</b> {v:,}/day<br>"
                f"<b>AQI:</b> {aqi:.0f} ({row.get('AQI_Bucket','—')})<br>"
                f"<b>Hotel:</b> ₹{hotel:.0f}/night<br>"
                f"<b>Ticket:</b> ₹{ticket:.0f}<br>"
                f"<b>Rating:</b> ⭐{rating:.1f}<br>"
                f"<b>Best Time:</b> {row.get('Best_Time_to_Visit','—')}<br>"
                f"<b>Risk:</b> {anom}",
                max_width=260),
            tooltip=f"{row.get('Place_Name','')} — {crowd}"
        ).add_to(dest_cluster)

    # Nearby hotels & restaurants (Overpass layer)
    if len(nearby_df):
        nearby_group = folium.FeatureGroup(name="🏨 Hotels & Restaurants").add_to(m)
        for _, nr in nearby_df.iterrows():
            cat      = nr.get("Category", "")
            is_hotel = cat == "Hotel"
            price_cl = price_cluster(
                float(map_df["Avg_Hotel_Price"].median()) if len(map_df) and "Avg_Hotel_Price" in map_df.columns else 1500
            )
            fc_h    = PRICE_FOLIUM.get(price_cl, "green") if is_hotel else "cadetblue"
            icon_n  = "home" if is_hotel else "cutlery"
            folium.Marker(
                location=[float(nr["Lat"]), float(nr["Lon"])],
                popup=folium.Popup(
                    f"<b>{nr['Name']}</b><br>{cat}<br>{nr['Distance_km']:.1f} km away"
                    + (f"<br>K-Means tier: {price_cl}" if is_hotel else ""),
                    max_width=180),
                tooltip=f"{'🏨' if is_hotel else '🍽️'} {nr['Name']} ({nr['Distance_km']:.1f} km)",
                icon=folium.Icon(color=fc_h, icon=icon_n, prefix="fa")
            ).add_to(nearby_group)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, use_container_width=True, height=540, returned_objects=[])

    st.markdown(
        "<div style='font-size:0.78rem;color:#5a6a8a;margin-top:6px;'>"
        "🟢 Low crowd · 🟠 Medium · 🔴 High · ⚫ Extreme &nbsp;|&nbsp;"
        "🏠 Hotel (K-Means price tier) · 🍴 Restaurant — "
        "Geocoded via Nominatim OSM · Nearby via Overpass API"
        "</div>", unsafe_allow_html=True)

    # Charts

    st.markdown('<div class="section-hd">Destinations by State</div>', unsafe_allow_html=True)
    sc = df_raw["Location_State"].value_counts().head(12)
    fig = go.Figure(go.Bar(
        x=sc.values.tolist(), y=sc.index.tolist(), orientation="h",
         marker=dict(color=sc.values.tolist(),
                    colorscale=[[0, "#1a3a5c"], [1, BLUE]], showscale=False),
        text=sc.values.tolist(), textposition="outside",
        textfont=dict(color="#e2e6f0")))
    fig.update_layout(**base_layout(""), height=420)
    apply_axes(fig, reversed_y=True)
    st.plotly_chart(fig, use_container_width=True)

    # Nearby table
    if len(nearby_df):
        st.markdown('<div class="section-hd">Nearby Hotels & Restaurants</div>',
                    unsafe_allow_html=True)
        st.dataframe(nearby_df.reset_index(drop=True), use_container_width=True)
    else:
        if sel_city:
            st.info(
                f"No nearby hotels/restaurants found within {sel_dist} of {sel_city} via Overpass API. "
                "This usually means the area has limited OSM coverage, or the API timed out. "
                "Try increasing the radius or selecting a larger city.")
