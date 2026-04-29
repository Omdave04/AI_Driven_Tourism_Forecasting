import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED
from sklearn.preprocessing import LabelEncoder

CLF_FEAT = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
            "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]

def encode_data(df):
    df = df.copy()
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes":1,"No":0}).fillna(0)
    for col in ["Place_Type","Zone","Weather_Type","Tourist_Type","Accessibility"]:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
    for col in ["Visitors_Count","Avg_AQI","Avg_Rainfall_mm","Avg_Temperature"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    nc = df.select_dtypes(include=[np.number]).columns
    df[nc] = df[nc].fillna(df[nc].median())
    return df

import numpy as np

def show():
    df = load_data()
    kpi_css()
    cache_data = get_cache(); df_enc = cache_data.df

    st.markdown('<div class="page-title">My Alerts</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Personalised alerts powered by anomaly detection + RF Classifier crowd warnings.</div>', unsafe_allow_html=True)

    # Load ML models
    try:
        from ml_models.isolation_forest import get_anomaly_summary, get_anomaly_df
        summary = get_anomaly_summary()
        anom_df = get_anomaly_df()
        IF_OK   = True
    except Exception:
        summary = {"n_anomalies":0,"anomaly_pct":0,"n_normal":0,"top_states":[]}
        anom_df = pd.DataFrame()
        IF_OK   = False

    try:
        from ml_models.rf_classifier import predict_crowd_level, CROWD_COLORS, CROWD_LABEL_MAP
        pl = df_enc.drop_duplicates("Place_Name").head(200).copy()
        pl["RF_Crowd"] = pl["RF_Crowd"]
        high_risk_ct = ((pl["RF_Crowd"]=="High") | (pl["RF_Crowd"]=="Extreme")).sum()
        safe_ct      = ((pl["RF_Crowd"]=="Low")  | (pl["RF_Crowd"]=="Medium")).sum()
        RF_OK = True
    except Exception:
        high_risk_ct = 0; safe_ct = 0; RF_OK = False
        CROWD_COLORS = {"Low":"#4cd97b","Medium":"#fcd97d","High":"#e05c5c","Extreme":"#a855f7"}

    n_anom = summary["n_anomalies"]
    best_season = df.groupby("Season")["Visitors_Count"].mean().idxmin() if "Season" in df.columns else "Monsoon"

    #  KPIs
    st.markdown(kpi_html([
        ("", f"{n_anom:,}",       "Isolation Forest Active Alerts","● Anomaly detections",      "kpi-down"),
        ("", f"{high_risk_ct}",    "RF Classifier High Risk",       "● High + Extreme crowd",    "kpi-down"),
        ("", f"{safe_ct}",          "RF Classifier Safe Dests",      "● Low + Medium crowd",      "kpi-up"),
        ("", best_season,          "Safest Season (Lowest Crowd)",  "● RF-based recommendation", "kpi-up"),
    ]), unsafe_allow_html=True)

    # Build alert list
    alerts = []
    now_str = datetime.now().strftime("%d %b %Y %H:%M")

    # Isolation Forest anomaly alerts
    if IF_OK and n_anom > 0:
        top_st = ", ".join(summary["top_states"][:3]) if summary["top_states"] else "—"
        alerts.append({"level":"🔴 High","color":RED,"bg":"#3a1515",
            "category":"ML Anomaly",
            "title":f"Isolation Forest: {n_anom:,} Anomalous Destinations ({summary['anomaly_pct']}%)",
            "msg":f"Unusual crowd/revenue/AQI combinations detected at {n_anom:,} destinations. "
                  f"Top affected states: {top_st}. Check Risk Monitor for details.",
            "ts":now_str})

    # RF Classifier extreme crowd warnings
    if RF_OK and high_risk_ct > 0:
        alerts.append({"level":"🔴 High","color":RED,"bg":"#3a1515",
            "category":"Crowd Warning",
            "title":f"RF Classifier: {high_risk_ct} High/Extreme Crowd Destinations",
            "msg":f"RF Classifier predicts {high_risk_ct} destinations will have High or Extreme crowd levels. "
                  "Plan visits during off-peak hours or consider alternatives.",
            "ts":now_str})

    # AQI caution alerts from CSV
    if "AQI_Bucket" in df.columns:
        poor_aqi = df[df["AQI_Bucket"].isin(["Poor","Very Poor","Severe"])]
        if len(poor_aqi):
            states = poor_aqi["Location_State"].value_counts().head(3).index.tolist()
            alerts.append({"level":"🟡 Medium","color":GOLD,"bg":"#2a2500",
                "category":"AQI Caution",
                "title":f"Poor Air Quality at {len(poor_aqi):,} Destinations",
                "msg":f"States with poor AQI: {', '.join(states)}. "
                      "Carry masks and check AQI before travelling to these zones.",
                "ts":now_str})

    # Monsoon advisory
    if "Season" in df.columns:
        monsoon_avg = df[df["Season"]=="Monsoon"]["Visitors_Count"].mean()
        overall_avg = df["Visitors_Count"].mean()
        if monsoon_avg < overall_avg * 0.75:
            alerts.append({"level":"🟡 Medium","color":GOLD,"bg":"#2a2500",
                "category":"Monsoon Advisory",
                "title":"Monsoon Season — Low Visitor Period",
                "msg":f"Monsoon avg visitors ({monsoon_avg:.0f}/day) is "
                      f"{(1-monsoon_avg/overall_avg)*100:.0f}% below annual average. "
                      "Expect lower footfall but also lower crowds at popular spots.",
                "ts":now_str})

    # Best season tip
    peak_season = df.groupby("Season")["Visitors_Count"].mean().idxmax() if "Season" in df.columns else "Winter"
    peak_avg    = int(df.groupby("Season")["Visitors_Count"].mean().max()) if "Season" in df.columns else 0
    alerts.append({"level":"🟢 Info","color":GREEN,"bg":"#0a2a15",
        "category":"Travel Tip",
        "title":f"Peak Season: {peak_season} — Best Time to Visit Popular Spots",
        "msg":f"{peak_season} averages {peak_avg:,} visitors/day across India. "
              "Book hotels early and check RF Classifier crowd predictions before finalising.",
        "ts":now_str})

    # Transport tip
    if "Airport_Within_50km" in df.columns:
        airport_pct = round((df["Airport_Within_50km"]=="Yes").sum() / len(df) * 100, 1)
        alerts.append({"level":"🟢 Info","color":BLUE,"bg":"#0a1a2a",
            "category":"Transport",
            "title":f"{airport_pct}% of Destinations Have Airport Within 50km",
            "msg":"Most destinations are well-connected by air. "
                  "Check Railway availability for budget travel options.",
            "ts":now_str})

    # Render alert cards
    st.markdown(f'<div style="font-size:0.85rem;color:#5a6a8a;margin-bottom:16px;">'
                f'{len(alerts)} active alerts · {now_str}</div>', unsafe_allow_html=True)

    for a in alerts:
        st.markdown(f"""
        <div style="background:#{a['bg']};border:1px solid {a['color']}44;
            border-left:4px solid {a['color']};border-radius:12px;
            padding:16px 20px;margin-bottom:12px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
                <span style="font-size:0.8rem;font-weight:700;color:{a['color']};
                    background:{a['color']}22;padding:3px 10px;border-radius:20px;">{a['level']}</span>
                <span style="font-size:0.78rem;color:#5a6a8a;">{a['category']}</span>
                <span style="font-size:0.95rem;font-weight:700;color:#e2e6f0;">{a['title']}</span>
            </div>
            <div style="font-size:0.85rem;color:#8a9abc;line-height:1.5;">{a['msg']}</div>
            <div style="font-size:0.73rem;color:#3a4a68;margin-top:8px;">{a['ts']}</div>
        </div>""", unsafe_allow_html=True)

    # TABLE All alerts
    st.markdown('<div class="section-hd">All Alerts with Severity & Timestamp</div>', unsafe_allow_html=True)
    tbl_rows = [{"Severity":a["level"],"Category":a["category"],
                 "Title":a["title"],"Timestamp":a["ts"]} for a in alerts]
    st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)
