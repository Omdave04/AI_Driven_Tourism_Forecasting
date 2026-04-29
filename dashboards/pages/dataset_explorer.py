import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, kpi_css, kpi_html, base_layout, apply_axes, GOLD, BLUE, GREEN, RED

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')


def hex_to_rgba(hex_color: str, alpha: float = 0.18) -> str:
    """Convert #RRGGBB hex to rgba(r,g,b,alpha) — safe for Plotly scatterpolar fillcolor."""
    h = hex_color.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color  # fallback


def show():
    df = load_data()
    kpi_css()
    st.markdown('<div class="page-title">Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Full dataset with filters + K-Means ML cluster analysis.</div>', unsafe_allow_html=True)

    # Load K-Means results
    try:
        from ml_models.kmeans_clustering import (get_cluster_profile, CLUSTER_NAMES,
                                                  CLUSTER_COLORS, load_kmeans)
        with open(os.path.join(MODELS_DIR, 'kmeans_df.pkl'), 'rb') as f:
            km_df = pickle.load(f)
        model_km, scaler_km, pca_km = load_kmeans()
        KM_OK = True
        largest_cluster = km_df["Cluster_Name"].value_counts().idxmax()
        cluster_profile = get_cluster_profile()
    except Exception:
        KM_OK = False
        km_df = pd.DataFrame()
        largest_cluster = "—"
        CLUSTER_COLORS = {
            "Budget Explorer":    "#4cd97b",
            "Premium Destination":"#fcd97d",
            "Nature & Adventure": "#64c4ff",
            "Cultural Heritage":  "#a855f7",
        }
        cluster_profile = pd.DataFrame()

    # KPIs
    st.markdown(kpi_html([
        ("", "4",
         "K-Means Total Clusters",  "● Optimal K (Elbow method)",  "kpi-neu"),
        ("", largest_cluster[:14] if largest_cluster != "—" else "—",
         "K-Means Largest Cluster", "● Most destinations",          "kpi-up"),
        ("", f"{len(df):,}",
         "Total Records (CSV)",     "● travel_data_final.csv",      "kpi-neu"),
        ("", f"{df['Place_Name'].nunique():,}",
         "Unique Places",           "● Across 32 states",           "kpi-up"),
    ]), unsafe_allow_html=True)

    # K-Means Section
    st.markdown('<div class="section-hd">K-Means Cluster Analysis</div>', unsafe_allow_html=True)

        # CHART 1: PCA 2D Scatter
    if KM_OK and "PCA_1" in km_df.columns:
        try:
            fig = go.Figure()
            for cn, col in CLUSTER_COLORS.items():
                s = km_df[km_df["Cluster_Name"] == cn]
                if len(s):
                    fig.add_trace(go.Scatter(
                        x=s["PCA_1"].tolist(), y=s["PCA_2"].tolist(),
                        mode="markers", name=cn,
                        marker=dict(color=col, size=6, opacity=0.75),
                        text=s["Place_Name"].tolist() if "Place_Name" in s.columns else [],
                        hovertemplate="<b>%{text}</b><br>PC1:%{x:.2f}<br>PC2:%{y:.2f}<extra></extra>"))
            fig.update_layout(**base_layout(""),
                                legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                                height=350)
            apply_axes(fig, x_title="Principal Component 1", y_title="Principal Component 2")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"PCA scatter: {e}")

    c3, c4 = st.columns(2)
    with c3:
        # CHART 3: Radar — Cluster Profile
        if KM_OK and len(cluster_profile):
            try:
                radar_cols = [c for c in ["Visitors_Count", "Ticket_Price", "Avg_Hotel_Price",
                                           "Google_Rating", "Avg_AQI", "Avg_Temperature"]
                              if c in cluster_profile.columns]
                if radar_cols:
                    norm = (cluster_profile[radar_cols] - cluster_profile[radar_cols].min()) / \
                           (cluster_profile[radar_cols].max() - cluster_profile[radar_cols].min() + 1e-8)
                    fig = go.Figure()
                    for cn, col in CLUSTER_COLORS.items():
                        if cn in norm.index:
                            vals = norm.loc[cn].tolist()
                            fig.add_trace(go.Scatterpolar(
                                r=vals + [vals[0]],
                                theta=radar_cols + [radar_cols[0]],
                                fill="toself",
                                name=cn,
                                line=dict(color=col, width=2),
                                # ✅ FIXED: use rgba() instead of hex+"33"
                                fillcolor=hex_to_rgba(col, 0.18),
                            ))
                    fig.update_layout(
                        **base_layout("Cluster Profile Radar"),
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(visible=True, showticklabels=False,
                                            gridcolor="rgba(255,255,255,0.08)"),
                            angularaxis=dict(color="#9aabcc"),
                        ),
                        legend=dict(orientation="h", y=-0.15, bgcolor="rgba(0,0,0,0)"),
                        height=350,
                    )
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Radar: {e}")

    with c4:
        # CHART 4: Bar — Destinations per cluster
        if KM_OK and len(km_df):
            try:
                counts = km_df["Cluster_Name"].value_counts()
                fig = go.Figure(go.Bar(
                    x=counts.index.tolist(), y=counts.values.tolist(),
                    marker_color=[CLUSTER_COLORS.get(c, BLUE) for c in counts.index],
                    text=counts.values.tolist(), textposition="outside",
                    textfont=dict(color="#e2e6f0")))
                fig.update_layout(**base_layout("Destinations per K-Means Cluster"), height=350)
                apply_axes(fig, y_title="Number of Destinations")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Bar: {e}")

    # ── TABLE 1: Cluster Profile ──────────────────────────────
    if KM_OK and len(cluster_profile):
        st.markdown('<div class="section-hd">📋 K-Means Cluster Profile (Avg Stats per Cluster)</div>', unsafe_allow_html=True)
        fmt = {}
        for c in cluster_profile.columns:
            if "Price" in c or "Cost" in c or "Revenue" in c:
                fmt[c] = "₹{:.0f}"
            elif "Rating" in c:
                fmt[c] = "{:.2f}"
            elif "Count" in c or "Visitors" in c:
                fmt[c] = "{:.0f}"
        st.dataframe(cluster_profile.style.format(fmt), use_container_width=True)

    # ── TABLE 2: Full Dataset with Filters ───────────────────
    st.markdown('<div class="section-hd">🔍 Full Dataset Explorer</div>', unsafe_allow_html=True)

    def opts(col):
        return ["All"] + sorted(df[col].dropna().unique().tolist()) if col in df.columns else ["All"]

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1: sel_s  = st.selectbox("Season",     opts("Season"),         key="de_sea2")
    with fc2: sel_t  = st.selectbox("Place Type", opts("Place_Type"),     key="de_typ2")
    with fc3: sel_st = st.selectbox("State",       opts("Location_State"), key="de_st2")
    with fc4: sel_z  = st.selectbox("Zone",        opts("Zone"),           key="de_z2")

    fdf = df.copy()
    if sel_s  != "All": fdf = fdf[fdf["Season"]         == sel_s]
    if sel_t  != "All": fdf = fdf[fdf["Place_Type"]     == sel_t]
    if sel_st != "All": fdf = fdf[fdf["Location_State"] == sel_st]
    if sel_z  != "All": fdf = fdf[fdf["Zone"]           == sel_z]

    # Add K-Means cluster column
    if KM_OK and "Place_Name" in fdf.columns and "Place_Name" in km_df.columns:
        cluster_map = dict(zip(km_df["Place_Name"], km_df["Cluster_Name"]))
        fdf["K-Means Cluster"] = fdf["Place_Name"].map(cluster_map).fillna("—")

    search = st.text_input("🔎 Search by Place Name or City",
                           placeholder="e.g. Taj Mahal, Goa…", key="de_srch2")
    if search:
        mask = pd.Series([False] * len(fdf), index=fdf.index)
        for col in ["Place_Name", "Location_City"]:
            if col in fdf.columns:
                mask |= fdf[col].astype(str).str.contains(search, case=False, na=False)
        fdf = fdf[mask]

    st.markdown(f'<div style="font-size:0.8rem;color:#5a6a8a;margin-bottom:8px;">'
                f'Showing {len(fdf):,} of {len(df):,} records</div>', unsafe_allow_html=True)

    default_cols = [c for c in ["Place_Name", "Location_State", "Place_Type", "Season",
                                 "Visitors_Count", "Google_Rating", "Revenue", "Accessibility",
                                 "AQI_Bucket", "K-Means Cluster"] if c in fdf.columns]
    st.dataframe(fdf[default_cols].head(100), use_container_width=True)
    st.download_button(
        "📥 Download Filtered CSV",
        data=fdf[default_cols].to_csv(index=False).encode(),
        file_name="filtered_travel_data.csv",
        mime="text/csv")

    # ── TABLE 3: Chat histories ───────────────────────────────
    chat_path = os.path.join(os.path.dirname(__file__), '..', '..', 'chat_history.csv')
    if os.path.exists(chat_path):
        st.markdown('<div class="section-hd">💬 All User Chat Histories</div>', unsafe_allow_html=True)
        try:
            chat_df = pd.read_csv(chat_path)
            st.dataframe(chat_df, use_container_width=True)
        except Exception as e:
            st.info(f"Chat history: {e}")

    # ── EXPORT: Full ML-enriched dataset ──────────────────────
    st.markdown('<div class="section-hd">📤 Export ML-Enriched Dataset</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.78rem;color:#5a6a8a;margin-bottom:10px;">'
        '● Download the full dataset with all ML predictions '
        '(RF_Visitors, RF_Crowd, XGB_Revenue, Cluster, Anomaly) appended.</div>',
        unsafe_allow_html=True)
    try:
        export_df = df.copy()
        cache_data2 = get_cache()
        if hasattr(cache_data2, "df") and len(cache_data2.df):
            ml_cols = [c for c in ["RF_Visitors", "RF_Crowd", "XGB_Revenue",
                                    "Cluster_Name", "Is_Anomaly", "Anomaly_Score"]
                       if c in cache_data2.df.columns]
            if ml_cols and "Place_Name" in cache_data2.df.columns:
                ml_merge = cache_data2.df[["Place_Name"] + ml_cols].drop_duplicates("Place_Name")
                export_df = export_df.merge(ml_merge, on="Place_Name",
                                             how="left", suffixes=("", "_ml"))
        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button(
                "📥 Download Full ML Dataset (CSV)",
                data=export_df.to_csv(index=False).encode(),
                file_name="travel_data_ml_enriched.csv",
                mime="text/csv",
                use_container_width=True)
        with col_b:
            summary_stats = export_df.describe(include="all").T.reset_index()
            st.download_button(
                "📊 Download Summary Statistics (CSV)",
                data=summary_stats.to_csv(index=False).encode(),
                file_name="travel_data_summary_stats.csv",
                mime="text/csv",
                use_container_width=True)
    except Exception as e:
        st.info(f"Export: {e}")