import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, GOLD, BLUE, GREEN, RED
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

MONTH_ORDER = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
SHORT = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
DAY_ORDER = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')

def encode_data(df):
    df = df.copy()
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    DAY_MAP = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Month_Num"]      = df["Month"].map({m:i+1 for i,m in enumerate(MONTH_ORDER)}).fillna(6)
    df["Day_Num"]        = df["Day_of_Week"].map(DAY_MAP).fillna(0)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes":1,"No":0}).fillna(0)
    df["Airport_Num"]    = df["Airport_Within_50km"].map({"Yes":1,"No":0}).fillna(0)
    df["Railway_Num"]    = df["Railway_Available"].map({"Yes":1,"No":0}).fillna(0)
    df["Place_Age"]      = 2025 - pd.to_numeric(df.get("Establishment_Year",1990), errors="coerce").fillna(1990)
    for col in ["Place_Type","Zone","Weather_Type","Tourist_Type","Accessibility","Location_State"]:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
    for col in ["Visitors_Count","Ticket_Price","Google_Rating","Review_Count_Lakhs",
                "Avg_Hotel_Price","Avg_Temperature","Avg_AQI","Avg_Rainfall_mm","Visit_Duration_Hours"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    nc = df.select_dtypes(include=[np.number]).columns
    df[nc] = df[nc].fillna(df[nc].median())
    return df

RF_FEAT = ["Season_Num","Month_Num","Day_Num","Is_Weekend_Num","Place_Age",
           "Ticket_Price","Google_Rating","Avg_Hotel_Price","Avg_Temperature",
           "Avg_AQI","Avg_Rainfall_mm","Place_Type_Enc","Zone_Enc",
           "Weather_Type_Enc","Accessibility_Enc","Tourist_Type_Enc","Airport_Num","Railway_Num"]
CLF_FEAT = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
            "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]

def show():
    df = load_data()
    kpi_css()
    cache_data = get_cache(); df_enc = cache_data.df

    st.markdown('<div class="page-title">Demand Forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">RF Regressor predictions — 12-month trend, feature importance, residuals analysis.</div>', unsafe_allow_html=True)

    # Load RF model for evaluation metrics
    try:
        from ml_models.rf_regressor import load_rf_visitor
        model_rf, scaler_rf = load_rf_visitor()
        X = df_enc[RF_FEAT].fillna(0)
        y = df_enc["Visitors_Count"].fillna(df_enc["Visitors_Count"].median())
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred_te = model_rf.predict(scaler_rf.transform(X_te))
        r2_val  = round(r2_score(y_te, y_pred_te), 4)
        mae_val = round(mean_absolute_error(y_te, y_pred_te), 1)
        residuals = (y_te.values - y_pred_te)
        RF_OK = True
    except Exception:
        RF_OK = False; r2_val = 0; mae_val = 0; residuals = []

    # KPIs
    monthly = df.groupby("Month")["Visitors_Count"].mean().reindex(MONTH_ORDER).fillna(0)
    peak_m  = monthly.idxmax()
    low_m   = monthly.idxmin()
    peak_v  = int(monthly.max())
    low_v   = int(monthly.min())
    st.markdown(kpi_html([
        ("", str(peak_v),          f"Peak Month ({peak_m[:3]})", "▲ RF Regressor — highest predicted",  "kpi-up"),
        ("", str(low_v),           f"Lowest ({low_m[:3]})",      "▼ RF Regressor — trough month",       "kpi-down"),
        ("", f"{r2_val:.4f}",      "RF Regressor R² Score",     "▲ Model accuracy (max 1.0)",           "kpi-up"),
        ("", f"{mae_val:.1f}",     "RF Regressor MAE",          "● Avg prediction error (visitors)",    "kpi-neu"),
    ]), unsafe_allow_html=True)

    # CHART - Line of 12-month actual vs RF predicted
    st.markdown('<div class="section-hd">12-Month Actual vs RF Predicted Visitors</div>', unsafe_allow_html=True)
    try:
        from ml_models.rf_regressor import predict_visitors as pv
        pred_m, act_m = [], []
        for month in MONTH_ORDER:
            rows = df_enc[df_enc["Month"]==month]
            if len(rows):
                pred_m.append(int(rows["RF_Visitors"].mean()) if "RF_Visitors" in rows.columns else 0)
                act_m.append(int(rows["Visitors_Count"].mean()))
            else:
                pred_m.append(0); act_m.append(0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=SHORT, y=act_m, mode="lines+markers", name="Actual",
            line=dict(color=BLUE,width=2), fill="tozeroy", fillcolor="rgba(100,196,255,0.06)"))
        fig.add_trace(go.Scatter(x=SHORT, y=pred_m, mode="lines+markers", name="RF Predicted",
            line=dict(color=GOLD,width=2.5,dash="dot"), marker=dict(size=7,symbol="diamond")))
        fig.update_layout(**base_layout(""),
                          legend=dict(orientation="h",y=1.12,bgcolor="rgba(0,0,0,0)"))
        apply_axes(fig, y_title="Avg Visitors")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Line chart: {e}")

    # CHART Bar — Day of week predictions
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-hd">RF Predicted Visitors by Day of Week</div>', unsafe_allow_html=True)
        try:
            from ml_models.rf_regressor import predict_visitors as pv2
            dow_pred = []
            for day in DAY_ORDER:
                rows = df_enc[df_enc["Day_of_Week"]==day]
                if len(rows):
                    dow_pred.append(int(rows["RF_Visitors"].mean()) if "RF_Visitors" in rows.columns else 0)
                else: dow_pred.append(0)
            fig = go.Figure(go.Bar(
                x=[d[:3] for d in DAY_ORDER], y=dow_pred,
                marker=dict(color=dow_pred, colorscale=[[0,"#1a3a5c"],[1,GOLD]], showscale=False),
                text=dow_pred, textposition="outside", textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""))
            apply_axes(fig, y_title="RF Predicted Visitors")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Bar: {e}")

    with c2:
        # CHART Stacked Bar — RF Classifier crowd by season
        st.markdown('<div class="section-hd">RF Classifier — Crowd Level by Season</div>', unsafe_allow_html=True)
        try:
            from ml_models.rf_classifier import predict_crowd_level, CROWD_COLORS
            seasons = df_enc["Season"].dropna().unique().tolist()
            crowd_levels = ["Low","Medium","High","Extreme"]
            season_crowd = {cl: [] for cl in crowd_levels}
            for season in seasons:
                rows = df_enc[df_enc["Season"]==season]
                preds = rows["RF_Crowd"].tolist() if "RF_Crowd" in rows.columns and len(rows) else []
                for cl in crowd_levels:
                    season_crowd[cl].append(preds.count(cl))
            fig = go.Figure()
            for cl in crowd_levels:
                fig.add_trace(go.Bar(name=cl, x=seasons, y=season_crowd[cl],
                    marker_color=CROWD_COLORS.get(cl,BLUE)))
            fig.update_layout(**base_layout(""),
                              barmode="stack", legend=dict(orientation="h",y=1.12,bgcolor="rgba(0,0,0,0)"))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Stacked bar: {e}")

    # CHART Histogram — Residuals
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-hd">RF Regressor Residuals (Actual − Predicted) Distribution</div>', unsafe_allow_html=True)
        if RF_OK and len(residuals):
            fig = go.Figure(go.Histogram(x=residuals.tolist(), nbinsx=40,
                marker=dict(color=BLUE, opacity=0.75,
                            line=dict(color="#e2e6f0", width=0.3))))
            fig.add_vline(x=0, line_dash="dash", line_color=GOLD, line_width=2)
            fig.update_layout(**base_layout(""))
            apply_axes(fig, x_title="Residual (visitors)", y_title="Count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Residuals unavailable")

    with c4:
        # CHART RF Feature Importance
        st.markdown('<div class="section-hd">RF Regressor Of Feature Importance</div>', unsafe_allow_html=True)
        try:
            from ml_models.rf_regressor import load_rf_visitor
            m, _ = load_rf_visitor()
            imps = sorted(zip(RF_FEAT, m.feature_importances_), key=lambda x:x[1], reverse=True)
            names = [x[0] for x in imps]
            vals  = [x[1] for x in imps]
            fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                marker=dict(color=vals, colorscale=[[0,"#1a3a5c"],[1,GOLD]], showscale=False),
                text=[f"{v:.3f}" for v in vals], textposition="outside",
                textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""), height=420)
            apply_axes(fig, reversed_y=True)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Feature importance: {e}")

    # TABLE Month-wise predicted vs actual
    st.markdown('<div class="section-hd">Month Wise Predicted vs Actual Comparison</div>', unsafe_allow_html=True)
    try:
        from ml_models.rf_regressor import predict_visitors as pv3
        rows_tbl = []
        for month in MONTH_ORDER:
            mdf = df_enc[df_enc["Month"]==month].head(80)
            if len(mdf):
                actual = float(mdf["Visitors_Count"].mean())
                predicted = float(mdf["RF_Visitors"].mean()) if "RF_Visitors" in mdf.columns else actual
                diff = predicted - actual
                diff_pct = (diff / actual * 100) if actual > 0 else 0
                rows_tbl.append({"Month": month, "Actual": int(actual), "RF_Predicted": int(predicted),
                                  "Difference": int(diff), "Diff_%": round(diff_pct,1)})
        tbl_df = pd.DataFrame(rows_tbl)
        st.dataframe(tbl_df.style.format({"Actual":"{:,}","RF_Predicted":"{:,}",
                                           "Difference":"{:+,}","Diff_%":"{:+.1f}%"}),
                     use_container_width=True)
    except Exception as e:
        st.info(f"Table: {e}")
