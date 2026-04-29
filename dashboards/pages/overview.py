import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from .utils import base_layout, apply_axes, kpi_css, kpi_html, GOLD, BLUE, GREEN, RED

MONTH_ORDER = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
SHORT = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']


def show():
    kpi_css()
    from dashboards.ml_cache import get_ml_cache, get_anomaly_data, get_kmeans_data
    c = get_ml_cache()
    df  = c.df
    k   = c.kpis

    st.markdown('<div class="page-title">Agency Dashboard</div>', unsafe_allow_html=True)

    # KPIs
    cc = {"Low":"kpi-up","Medium":"kpi-neu","High":"kpi-down","Extreme":"kpi-down"}
    st.markdown(kpi_html([
        ("", f"{k['kpi_visitors']:,}",         "RF Predicted Visitors/Day",  "▲ RF Regressor",             "kpi-up"),
        ("", f"₹{k['kpi_revenue']/1000:.1f}K", "XGBoost Predicted Revenue",  "▲ XGBoost Regressor",        "kpi-up"),
        ("", k['most_common_crowd'],             "RF Crowd Level (Mode)",      "● RF Classifier prediction", cc.get(k['most_common_crowd'],"kpi-neu")),
        ("", f"{k['n_anomalies']:,}",           "Isolation Forest Anomalies", f"● {k['anomaly_pct']}% flagged", "kpi-down"),
    ]), unsafe_allow_html=True)

    # CHART - RF Regressor Of Predicted vs Actual Monthly Visitors
    st.markdown('<div class="section-hd">RF Regressor Of Predicted vs Actual Monthly Visitors</div>', unsafe_allow_html=True)
    mp  = k.get("monthly_pred", {})
    act = df.groupby("Month")["Visitors_Count"].mean().reindex(MONTH_ORDER).fillna(0) if "Month" in df.columns else {}
    pred_vals = [mp.get(m, 0) for m in MONTH_ORDER]
    act_vals  = [float(act[m]) if m in act.index else 0 for m in MONTH_ORDER]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=SHORT, y=act_vals, mode="lines+markers", name="Actual (CSV)",
        line=dict(color=BLUE, width=2), fill="tozeroy", fillcolor="rgba(100,196,255,0.06)"))
    fig.add_trace(go.Scatter(x=SHORT, y=pred_vals, mode="lines+markers", name="RF Predicted",
        line=dict(color=GOLD, width=2.5, dash="dot"), marker=dict(size=7, symbol="diamond")))
    fig.update_layout(**base_layout(""),
                      legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"))
    apply_axes(fig, y_title="Avg Visitors")
    st.plotly_chart(fig, use_container_width=True)

    #CHART - Pie -Tourist Type Split
    c1, c2 = st.columns(2)
    with c1:
        tt  = df["Tourist_Type"].value_counts() if "Tourist_Type" in df.columns else {}
        fig = go.Figure(go.Pie(labels=tt.index.tolist(), values=tt.values.tolist(),
            hole=0.5, marker=dict(colors=[BLUE,GOLD]), textfont=dict(color="#e2e6f0")))
        fig.update_layout(**base_layout("Tourist Type Split"))
        apply_axes(fig)
        st.plotly_chart(fig, use_container_width=True)
    # CHART - Sunburst Of Zone → State → RF Crowd Level
    with c2:
        st.markdown('<div class="section-hd">Sunburst Of Zone → State → RF Crowd Level</div>', unsafe_allow_html=True)
        try:
            places = c.places  # already deduplicated + has RF_Crowd
            top_st = places["Location_State"].value_counts().head(10).index.tolist()
            sub    = places[places["Location_State"].isin(top_st)]
            fig    = px.sunburst(sub, path=["Zone","Location_State","RF_Crowd"],
                                 color="RF_Crowd", color_discrete_map=c.CROWD_COLORS)
            fig.update_layout(**base_layout(""), height=380)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.info(f"Sunburst: {e}")

    # CHART - Sankey Of Tourist Flow Type → Season → Place

    st.markdown('<div class="section-hd">Sankey Of Tourist Flow Type → Season → Place</div>',
                    unsafe_allow_html=True)
    try:
        raw_df = df  # use enriched df (has original columns too)
        top_pt = raw_df["Place_Type"].value_counts().head(5).index.tolist()
        sub = raw_df[raw_df["Place_Type"].isin(top_pt)]
        tts = sub["Tourist_Type"].dropna().unique().tolist()
        seas = sub["Season"].dropna().unique().tolist()
        nodes = tts + seas + top_pt
        ni = {n: i for i, n in enumerate(nodes)}
        pal = [BLUE] * len(tts) + [GOLD] * len(seas) + [GREEN, RED, "#a855f7", "#f97316", "#06b6d4"][:len(top_pt)]
        src, tgt, val = [], [], []
        for tt in tts:
            for s in seas:
                cv = len(sub[(sub["Tourist_Type"] == tt) & (sub["Season"] == s)])
                if cv > 0: src.append(ni[tt]);tgt.append(ni[s]);val.append(cv)
        for s in seas:
            for pt in top_pt:
                cv = len(sub[(sub["Season"] == s) & (sub["Place_Type"] == pt)])
                if cv > 0: src.append(ni[s]);tgt.append(ni[pt]);val.append(cv)
        fig = go.Figure(go.Sankey(
            node=dict(label=nodes, color=pal, pad=12, thickness=12),
            link=dict(source=src, target=tgt, value=val, color=["rgba(100,196,255,0.25)"] * len(src))))
        fig.update_layout(**base_layout(""), height=380)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info(f"Sankey: {e}")

    # TABLE - Top 10 by RF predicted visitors
    st.markdown('<div class="section-hd">Top 10 Destinations Of RF Predicted Visitors</div>', unsafe_allow_html=True)
    try:
        pl  = c.places.copy()
        cols_show = [col for col in ["Place_Name","Location_State","Place_Type","RF_Visitors","Google_Rating"] if col in pl.columns]
        top10 = pl.nlargest(10, "RF_Visitors")[cols_show].reset_index(drop=True)
        top10.index += 1
        st.dataframe(top10.style.format({"RF_Visitors":"{:,.0f}","Google_Rating":"{:.2f}"}), use_container_width=True)
    except Exception as e:
        st.info(f"Top 10 table: {e}")

    # LIVE WEATHER Kpis
    try:
        from dashboards.pages.overview_weather_patch import render_weather_strip
        render_weather_strip()
    except Exception:
        pass
