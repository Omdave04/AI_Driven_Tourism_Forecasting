# ─────────────────────────────────────────────────────────────────────────────
# crowd_map.py  |  Admin Dashboard — Crowd Map
# ─────────────────────────────────────────────────────────────────────────────

# ── Standard library ──────────────────────────────────────────────────────────
import os
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import folium
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap, MarkerCluster
from sklearn.preprocessing import LabelEncoder
from streamlit_folium import st_folium

# ── Internal ──────────────────────────────────────────────────────────────────
from dashboards.ml_cache import get_ml_cache as get_cache
from .utils import (
    apply_axes, base_layout, kpi_css, kpi_html,
    load_data, BLUE, GOLD, GREEN, RED,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')

CLF_FEAT = [
    "Visitors_Count", "Season_Num", "Is_Weekend_Num",
    "Avg_AQI", "Avg_Rainfall_mm",
    "Zone_Enc", "Weather_Type_Enc", "Accessibility_Enc", "Place_Type_Enc",
]

CROWD_FOLIUM_COLORS = {
    "Low":     "green",
    "Medium":  "orange",
    "High":    "red",
    "Extreme": "darkred",
}

CROWD_COLORS_FALLBACK = {
    "Low":     "#4cd97b",
    "Medium":  "#fcd97d",
    "High":    "#e05c5c",
    "Extreme": "#a855f7",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
def encode_data(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical + numeric columns for ML features."""
    df = df.copy()
    SEASON_MAP = {"Winter": 0, "Spring": 1, "Summer": 2, "Monsoon": 3, "Autumn": 4, "Fall": 4}
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes": 1, "No": 0}).fillna(0)
    for col in ["Place_Type", "Zone", "Weather_Type", "Tourist_Type", "Accessibility"]:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
    for col in ["Visitors_Count", "Avg_AQI", "Avg_Rainfall_mm",
                "Avg_Temperature", "Avg_Hotel_Price", "Ticket_Price", "Google_Rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────────────────────────────────────
def show():
    df     = load_data()
    cache_data     = get_cache()
    df_enc = cache_data.df
    kpi_css()

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown('<div class="page-title">Crowd Map</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">RF Classifier predicts crowd level for every destination '
        'and all map markers are ML Generated.</div>',
        unsafe_allow_html=True,
    )

    # ── Load RF Classifier predictions ───────────────────────────────────────
    try:
        from ml_models.rf_classifier import predict_crowd_level, CROWD_COLORS, CROWD_LABEL_MAP
        place_df = df_enc.drop_duplicates("Place_Name").copy()
        place_df["RF_Crowd"] = place_df["RF_Crowd"]
        RF_OK = True
    except Exception:
        place_df = df_enc.drop_duplicates("Place_Name").copy()
        place_df["RF_Crowd"] = "Medium"
        CROWD_COLORS = CROWD_COLORS_FALLBACK.copy()
        RF_OK = False

    # ── KPIs ─────────────────────────────────────────────────────────────────
    crowd_counts  = place_df["RF_Crowd"].value_counts()
    total         = len(place_df)
    low_pct       = round(crowd_counts.get("Low", 0) / total * 100, 1)
    high_pct      = round((crowd_counts.get("High", 0) + crowd_counts.get("Extreme", 0)) / total * 100, 1)
    most_crowded  = df_enc.groupby("Location_State")["Visitors_Count"].mean().idxmax()
    safest_season = df_enc.groupby("Season")["Visitors_Count"].mean().idxmin()

    st.markdown(kpi_html([
        ("", f"{low_pct}%",     "RF Classifier — % Low Crowd",    "▲ Safe destinations",    "kpi-up"),
        ("", f"{high_pct}%",    "RF Classifier — % High/Extreme", "▼ Overcrowded zones",    "kpi-down"),
        ("", most_crowded[:14], "Most Crowded State (CSV)",        "● Highest avg visitors", "kpi-down"),
        ("", safest_season,     "Safest Season (CSV)",             "● Lowest visitor count", "kpi-up"),
    ]), unsafe_allow_html=True)

    # ── Folium HeatMap + MarkerCluster ────────────────────────────────────────
    st.markdown(
        '<div class="section-hd">All India RF Classifier Crowd Color Map</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="font-size:0.83rem;color:#5a6a8a;margin-bottom:8px;">'
        'Green=Low · Orange=Medium · Red=High · DarkRed=Extreme</div>',
        unsafe_allow_html=True,
    )
    try:
        map_df = place_df.dropna(subset=["Latitude", "Longitude"]).copy().head(1080)
        m      = folium.Map(location=[22.5, 82.5], zoom_start=5, tiles="CartoDB dark_matter")

        heat_data = [
            [float(r["Latitude"]), float(r["Longitude"]), float(r["Visitors_Count"])]
            for _, r in map_df.iterrows()
        ]
        HeatMap(
            heat_data, radius=15, blur=20, min_opacity=0.3,
            gradient={"0.2": "#1a3a5c", "0.5": "#64c4ff", "1.0": "#fcd97d"},
        ).add_to(m)

        mc = MarkerCluster(name="Destinations").add_to(m)
        for _, row in map_df.iterrows():
            crowd = row.get("RF_Crowd", "Medium")
            fc    = CROWD_FOLIUM_COLORS.get(str(crowd), "orange")
            v     = int(row.get("Visitors_Count", 0))
            aqi   = row.get("Avg_AQI", 0)
            folium.CircleMarker(
                location=[float(row["Latitude"]), float(row["Longitude"])],
                radius=6, color=fc, fill=True, fill_color=fc, fill_opacity=0.85,
                popup=folium.Popup(
                    f"<b>{row.get('Place_Name','')}</b><br>{row.get('Place_Type','')}<br>"
                    f"{row.get('Location_State','')}<br>RF Crowd: <b>{crowd}</b><br>"
                    f"Avg Visitors: {v:,}<br>AQI: {float(aqi):.0f}",
                    max_width=220,
                ),
                tooltip=f"{row.get('Place_Name', '')} — {crowd}",
            ).add_to(mc)

        folium.LayerControl().add_to(m)
        st_folium(m, use_container_width=True, height=520, returned_objects=[])
        st.markdown("""
        <div style="display:flex;gap:16px;flex-wrap:wrap;margin:8px 0;font-size:0.8rem;">
            <span>🟢 <b>Low</b> crowd</span>
            <span>🟠 <b>Medium</b> crowd</span>
            <span>🔴 <b>High</b> crowd</span>
            <span>🟣 <b>Extreme</b> crowd</span>
        </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Folium map: {e}")

    # ── Pie + Sunburst ────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="section-hd">RF Classifier — Predicted Crowd Distribution</div>',
            unsafe_allow_html=True,
        )
        try:
            fig = go.Figure(go.Pie(
                labels=crowd_counts.index.tolist(),
                values=crowd_counts.values.tolist(),
                hole=0.5,
                marker=dict(colors=[CROWD_COLORS.get(l, BLUE) for l in crowd_counts.index]),
                textfont=dict(color="#e2e6f0"),
            ))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True, key="cm_pie_dist")
        except Exception as e:
            st.info(f"Pie: {e}")

    with c2:
        st.markdown(
            '<div class="section-hd">Sunburst — Zone → State → RF Crowd Level</div>',
            unsafe_allow_html=True,
        )
        try:
            top_st = place_df["Location_State"].value_counts().head(12).index.tolist()
            sub    = place_df[place_df["Location_State"].isin(top_st)]
            fig    = px.sunburst(
                sub, path=["Zone", "Location_State", "RF_Crowd"],
                color="RF_Crowd", color_discrete_map=CROWD_COLORS,
            )
            fig.update_layout(**base_layout(""), height=380)
            st.plotly_chart(fig, use_container_width=True, key="cm_sunburst")
        except Exception as e:
            st.info(f"Sunburst: {e}")

    # ── Top 10 crowded destinations table ─────────────────────────────────────
    st.markdown(
        '<div class="section-hd">Top 10 Crowded Destinations (RF Classifier)</div>',
        unsafe_allow_html=True,
    )
    extreme_high = (
        place_df[place_df["RF_Crowd"].isin(["High", "Extreme"])]
        .nlargest(10, "Visitors_Count")
    )
    if len(extreme_high):
        tbl = extreme_high[
            ["Place_Name", "Location_State", "Place_Type", "RF_Crowd", "Visitors_Count", "Google_Rating"]
        ].reset_index(drop=True)
        tbl.index += 1
        st.dataframe(
            tbl.style.format({"Visitors_Count": "{:,}", "Google_Rating": "{:.2f}"}),
            use_container_width=True,
        )