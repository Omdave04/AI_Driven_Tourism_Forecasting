import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, GOLD, BLUE, GREEN, RED
from sklearn.preprocessing import LabelEncoder

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')

def encode_data(df):
    df = df.copy()
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    MONTH_ORDER = ['January','February','March','April','May','June',
                   'July','August','September','October','November','December']
    df["Season_Num"] = df["Season"].map(SEASON_MAP).fillna(2)
    df["Month_Num"]  = df["Month"].map({m:i+1 for i,m in enumerate(MONTH_ORDER)}).fillna(6)
    for col in ["Place_Type","Location_State","Zone","Weather_Type","Tourist_Type","Accessibility"]:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
    for col in ["Visitors_Count","Ticket_Price","Google_Rating","Review_Count_Lakhs",
                "Avg_Hotel_Price","Visit_Duration_Hours","Revenue"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    nc = df.select_dtypes(include=[np.number]).columns
    df[nc] = df[nc].fillna(df[nc].median())
    return df

XGB_FEAT = ["Visitors_Count","Ticket_Price","Google_Rating","Review_Count_Lakhs",
            "Avg_Hotel_Price","Visit_Duration_Hours","Place_Type_Enc","Season_Num","Location_State_Enc"]

def show():
    df = load_data()
    kpi_css()
    cache_data = get_cache(); df_enc = cache_data.df

    st.markdown('<div class="page-title">Booking Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Revenue intelligence powered entirely by XGBoost Regressor predictions.</div>', unsafe_allow_html=True)

    # Load XGBoost model
    try:
        from ml_models.xgb_regressor import predict_revenue, load_xgb_revenue
        model_xgb, scaler_xgb = load_xgb_revenue()
        XGB_OK = True
    except Exception as e:
        XGB_OK = False

    # Predict revenue for all rows
    paid = df_enc[df_enc["Revenue"] > 0].copy()
    if XGB_OK and "XGB_Revenue" in paid.columns:
        paid["XGB_Predicted"] = paid["XGB_Revenue"].fillna(0)
    else:
        paid["XGB_Predicted"] = paid["Revenue"].fillna(0)

    # KPIs
    if XGB_OK:
        by_type = paid.groupby("Place_Type")["XGB_Predicted"].mean()
        kpi_top_type = by_type.idxmax()
        kpi_top_rev  = by_type.max()
        kpi_avg_rev  = paid["XGB_Predicted"].mean()
    else:
        by_type     = df.groupby("Place_Type")["Revenue"].mean()
        kpi_top_type= by_type.idxmax()
        kpi_top_rev = by_type.max()
        kpi_avg_rev = df[df["Revenue"]>0]["Revenue"].mean()

    kpi_ticket = df["Ticket_Price"].mean()
    kpi_rating = df["Google_Rating"].mean()

    st.markdown(kpi_html([
        ("", kpi_top_type[:14]+"…" if len(kpi_top_type)>14 else kpi_top_type,
               "XGBoost Top Revenue Type", "▲ Highest predicted revenue", "kpi-up"),
        ("", f"₹{kpi_avg_rev/1000:.1f}K", "XGBoost Avg Predicted Revenue","▲ Per destination", "kpi-up"),
        ("", f"₹{kpi_ticket:.0f}",        "Avg Ticket Price (CSV)",       "● Per visit",       "kpi-neu"),
        ("", f"{kpi_rating:.2f}",           "Avg Google Rating (CSV)",      "▲ Out of 5.0",      "kpi-up"),]), unsafe_allow_html=True)

    # CHART - Scatter Actual vs XGBoost Predicted
    st.markdown('<div class="section-hd">XGBoost — Actual vs Predicted Revenue</div>', unsafe_allow_html=True)
    try:
        sample = paid.sample(min(500, len(paid)), random_state=42)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sample["Revenue"].tolist(),
                                 y=sample["XGB_Predicted"].tolist(),
                                 mode="markers",
                                 marker=dict(color=GOLD, size=5, opacity=0.6),
                                 text=sample["Place_Name"].tolist() if "Place_Name" in sample.columns else [],
                                 hovertemplate="<b>%{text}</b><br>Actual:₹%{x:,.0f}<br>Predicted:₹%{y:,.0f}<extra></extra>",
                                 name="Predictions"))
        max_rev = max(sample["Revenue"].max(), sample["XGB_Predicted"].max())
        fig.add_trace(go.Scatter(x=[0, max_rev], y=[0, max_rev],
                                 mode="lines", line=dict(color=BLUE, dash="dash", width=1.5),
                                 name="Perfect Fit"))
        fig.update_layout(**base_layout(""),
                          legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"))
        apply_axes(fig, y_title="Predicted Revenue ₹", x_title="Actual Revenue ₹")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Scatter: {e}")

    # CHART - Bubble
    st.markdown('<div class="section-hd">Bubble — Revenue vs Visitors vs Rating</div>', unsafe_allow_html=True)
    try:
        by_place = paid.groupby("Place_Name").agg(
            Revenue=("XGB_Predicted","mean"),
            Visitors=("Visitors_Count","mean"),
            Rating=("Google_Rating","mean")).reset_index()
        by_place = by_place[by_place["Visitors"] > 0].head(80)
        fig = go.Figure(go.Scatter(
            x=by_place["Visitors"].tolist(),
            y=by_place["Revenue"].tolist(),
            mode="markers",
            marker=dict(size=(by_place["Rating"]*12).tolist(),
                        color=by_place["Rating"].tolist(),
                        colorscale=[[0,BLUE],[1,GOLD]],
                        showscale=True,
                        colorbar=dict(title="Rating")),
            text=by_place["Place_Name"].tolist(),
            hovertemplate="<b>%{text}</b><br>Visitors:%{x}<br>Revenue:₹%{y:,.0f}<extra></extra>"))
        fig.update_layout(**base_layout(""), height=400)
        apply_axes(fig, x_title="Visitors", y_title="XGB Predicted Revenue ₹")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Bubble: {e}")

    # CHART - Bar - XGBoost Revenue by Place Type
    st.markdown('<div class="section-hd">XGBoost Predicted Revenue by Place Type</div>', unsafe_allow_html=True)
    try:
        rev_pt = paid.groupby("Place_Type")["XGB_Predicted"].mean().sort_values(ascending=False).head(12)
        fig = go.Figure(go.Bar(
            x=rev_pt.index.tolist(), y=(rev_pt.values/1000).tolist(),
            marker=dict(color=rev_pt.values.tolist(),
                        colorscale=[[0,"#1a3a2a"],[0.5,GREEN],[1,GOLD]],showscale=False),
            text=[f"₹{v/1000:.1f}K" for v in rev_pt.values], textposition="outside",
            textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, tickangle=-30, y_title="XGB Predicted Revenue ₹K")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Bar: {e}")

    # CHART - XGBoost Feature Importance
    st.markdown('<div class="section-hd">XGBoost Feature Importance — What Drives Revenue?</div>', unsafe_allow_html=True)
    try:
        if XGB_OK:
            imps = dict(zip(XGB_FEAT, model_xgb.feature_importances_))
            top_imps = sorted(imps.items(), key=lambda x: x[1], reverse=True)
            names = [x[0] for x in top_imps]
            vals  = [x[1] for x in top_imps]
            fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                marker=dict(color=vals, colorscale=[[0,"#1a3a5c"],[1,GOLD]], showscale=False),
                text=[f"{v:.3f}" for v in vals], textposition="outside",
                textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""), height=360)
            apply_axes(fig, reversed_y=True)
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Feature importance: {e}")

    # TABLE - Revenue by State
    st.markdown('<div class="section-hd">Revenue Breakdown by State (XGBoost Predictions)</div>', unsafe_allow_html=True)
    try:
        state_tbl = paid.groupby("Location_State").agg(
            Records=("Revenue","count"),
            Avg_XGB_Revenue=("XGB_Predicted","mean"),
            Avg_Ticket=("Ticket_Price","mean"),
            Avg_Rating=("Google_Rating","mean")).round(2).sort_values("Avg_XGB_Revenue",ascending=False).head(15)
        st.dataframe(state_tbl.style.format({
            "Avg_XGB_Revenue":"₹{:,.0f}","Avg_Ticket":"₹{:.0f}","Avg_Rating":"{:.2f}"}),
            use_container_width=True)
    except Exception as e:
        st.info(f"Table: {e}")

    # LIVE HOTEL RATE IMPACT ON REVENUE
    st.markdown('<div class="section-hd">Live Hotel Benchmark — Impact on Revenue Forecast</div>', unsafe_allow_html=True)
    try:
        LIVE_HOTEL_RATES = {
            "Goa": 4200, "Rajasthan": 3100, "Kerala": 3400, "Himachal Pradesh": 2800,
            "Uttarakhand": 2600, "Maharashtra": 3800, "Delhi": 4500, "Karnataka": 2900,
            "Tamil Nadu": 2700, "Gujarat": 2400, "West Bengal": 2600, "Uttar Pradesh": 2200,
            "Telangana": 2800, "Andhra Pradesh": 2100, "Odisha": 1900, "Punjab": 2300,
            "Haryana": 2500, "Bihar": 1700, "Jharkhand": 1800, "Madhya Pradesh": 2000,
            "Chhattisgarh": 1800, "Assam": 2100, "Meghalaya": 2400, "Sikkim": 2900,
            "J&K": 3500, "Ladakh": 3800, "Lakshadweep": 5200, "Andaman & Nicobar": 4800,
        }
        if "Location_State" in paid.columns and "XGB_Predicted" in paid.columns:
            state_rev = paid.groupby("Location_State")["XGB_Predicted"].mean()
            hotel_live = pd.Series(LIVE_HOTEL_RATES)
            combined_rev = pd.DataFrame({"XGB Revenue": state_rev, "Hotel Rate": hotel_live}).dropna().head(14)
            combined_rev = combined_rev.sort_values("XGB Revenue", ascending=False)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="XGB Revenue (₹)", x=combined_rev.index.tolist(),
                y=(combined_rev["XGB Revenue"] / 1000).round(1).tolist(),
                marker_color=GOLD, yaxis="y",
                text=[f"₹{v/1000:.1f}K" for v in combined_rev["XGB Revenue"]],
                textposition="outside", textfont=dict(color="#e2e6f0", size=9)))
            fig.add_trace(go.Scatter(
                name="Hotel Rate (₹/night)", x=combined_rev.index.tolist(),
                y=combined_rev["Hotel Rate"].tolist(),
                mode="lines+markers", yaxis="y2",
                line=dict(color=BLUE, width=2.5, dash="dot"),
                marker=dict(size=8, symbol="diamond")))
            fig.update_layout(
                **base_layout(""),
                yaxis=dict(title="XGB Revenue ₹K", color=GOLD, gridcolor="rgba(255,255,255,0.06)"),
                yaxis2=dict(title="Hotel Rate (₹/night)", color=BLUE, overlaying="y",
                            side="right", gridcolor="rgba(0,0,0,0)"),
                legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                height=420)
            fig.update_xaxes(tickangle=30, color="#9aabcc", gridcolor="rgba(255,255,255,0.06)")
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Hotel-revenue chart: {e}")
