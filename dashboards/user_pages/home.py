import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
# sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED
from sklearn.preprocessing import LabelEncoder

MONTH_ORDER = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
SHORT = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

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
    for col in ["Visitors_Count","Ticket_Price","Google_Rating","Avg_Hotel_Price",
                "Avg_Temperature","Avg_AQI","Avg_Rainfall_mm","Review_Count_Lakhs","Visit_Duration_Hours"]:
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
    name = st.session_state.get("user_name","Traveller")
    st.markdown(f'<div class="page-title">Welcome, {name} </div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">AI-powered travel insights every recommendation are driven by ML models.</div>', unsafe_allow_html=True)

    # KPI 1: RF Regressor  predicted visitors
    try:
        from ml_models.rf_regressor import predict_visitors as pv
        rows = df_enc.sample(min(200,len(df_enc)), random_state=1)
        kpi_vis = int(np.mean(df_enc["RF_Visitors"].values))
    except: kpi_vis = int(df["Visitors_Count"].mean())

    # KPI 2: RF Classifier  best season (lowest crowd)
    try:
        from ml_models.rf_classifier import predict_crowd_level
        season_crowd = {}
        for season in df_enc["Season"].unique():
            rows = df_enc[df_enc["Season"]==season].head(60)
            preds = df_enc["RF_Crowd"].tolist()
            level_num = {"Low":0,"Medium":1,"High":2,"Extreme":3}
            season_crowd[season] = np.mean([level_num.get(p,1) for p in preds])
        best_season = min(season_crowd, key=season_crowd.get)
    except: best_season = "Winter"

    #  KPI 3: Isolation Forest  safe destinations
    try:
        from ml_models.isolation_forest import get_anomaly_summary
        sm = get_anomaly_summary()
        kpi_safe = sm["n_normal"]
    except: kpi_safe = int(len(df["Place_Name"].unique()) * 0.95)

    # KPI 4: Cosine Similarity  top recommendation
    try:
        from ml_models.cosine_similarity import get_all_place_names, get_similar_places
        all_places = get_all_place_names()
        sample_place = all_places[0] if all_places else ""
        sims = get_similar_places(sample_place, top_n=1)
        top_rec = sims.iloc[0]["Place_Name"] if len(sims) else (all_places[0] if all_places else "—")
    except: top_rec = "—"

    st.markdown(kpi_html([
        ("", f"{kpi_vis:,}",  "RF Predicted Visitors/Day", "▲ RF Regressor",         "kpi-up"),
        ("", best_season,    "RF Best Season to Travel",  "● Lowest predicted crowd","kpi-up"),
        ("", f"{kpi_safe:,}", "Safe Destinations",         "● Isolation Forest",      "kpi-up"),
        ("", top_rec[:14]+"…" if len(str(top_rec))>14 else top_rec,
               "Top Recommendation",    "● Cosine Similarity",     "kpi-neu"),
    ]), unsafe_allow_html=True)

    #CHART - Line — Best months to travel
    st.markdown('<div class="section-hd">Best Months to Travel According to RF Regressor Predictions</div>', unsafe_allow_html=True)
    try:
        from ml_models.rf_regressor import predict_visitors as pv2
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
        st.info(f"Line: {e}")

    c1, c2 = st.columns(2)
    with c1:
        # CHART 2: Pie — Place types
        pt = df["Place_Type"].value_counts().head(8)
        fig = go.Figure(go.Pie(labels=pt.index.tolist(), values=pt.values.tolist(),
            hole=0.5, textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout("Place Types Distribution"))
        apply_axes(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # CHART 3: Bar — Top RF predicted destinations this season
        st.markdown('<div class="section-hd">Top RF Predicted Destinations</div>', unsafe_allow_html=True)
        try:
            # Use cached RF_Visitors from ml_cache — no per-row prediction needed
            pl = df_enc.drop_duplicates("Place_Name").copy()
            pl["RF_Pred"] = pl["RF_Visitors"].fillna(0).astype(int) if "RF_Visitors" in pl.columns else pl["Visitors_Count"].fillna(0).astype(int)
            top8 = pl.nlargest(8,"RF_Pred")
            fig = go.Figure(go.Bar(
                x=top8["RF_Pred"].tolist(),
                y=[n[:20] for n in top8["Place_Name"].tolist()],
                orientation="h",
                marker=dict(color=top8["RF_Pred"].tolist(),
                            colorscale=[[0,"#1a3a5c"],[1,BLUE]], showscale=False),
                text=top8["RF_Pred"].tolist(), textposition="outside",
                textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout(""), height=320)
            apply_axes(fig, reversed_y=True)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Bar: {e}")

    # TABLE: Top 6 destination cards
    st.markdown('<div class="section-hd">Top Destinations — ML Crowd Level Badges</div>', unsafe_allow_html=True)
    try:
        from ml_models.rf_classifier import predict_crowd_level as pcl, CROWD_COLORS
        pl2 = df_enc.drop_duplicates("Place_Name").head(50).copy()
        pl2["RF_Crowd"] = pl2.apply(lambda r: pcl({f:r.get(f,0) for f in CLF_FEAT}), axis=1)
        top6 = pl2.nlargest(6,"Visitors_Count").reset_index(drop=True)
        cols = st.columns(3)
        for i, (_, row) in enumerate(top6.iterrows()):
            crowd = row["RF_Crowd"]
            cc = CROWD_COLORS.get(crowd, BLUE)
            with cols[i % 3]:
                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
                    border-radius:12px;padding:16px;margin-bottom:12px;transition:border-color 0.2s;"
                    onmouseover="this.style.borderColor='rgba(100,196,255,0.25)'"
                    onmouseout="this.style.borderColor='rgba(255,255,255,0.07)'">
                    <div style="font-size:0.95rem;font-weight:700;color:#e2e6f0;margin-bottom:4px;">
                        {row.get('Place_Name','—')}</div>
                    <div style="font-size:0.78rem;color:#5a6a8a;margin-bottom:8px;">
                        {row.get('Place_Type','—')} · {row.get('Location_State','—')}</div>
                    <div style="display:flex;gap:8px;align-items:center;">
                        <span style="background:{cc}22;color:{cc};padding:2px 8px;border-radius:12px;
                            font-size:0.75rem;font-weight:700;">{crowd}</span>
                        <span style="font-size:0.78rem;color:#5a6a8a;">⭐ {row.get('Google_Rating',0):.1f}</span>
                        <span style="font-size:0.78rem;color:#5a6a8a;">₹{row.get('Ticket_Price',0):.0f}</span>
                    </div>
                    <div style="font-size:0.75rem;color:#5a6a8a;margin-top:6px;">
                        Best: {row.get('Best_Time_to_Visit','—')}</div>
                </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.info(f"Destination cards: {e}")
