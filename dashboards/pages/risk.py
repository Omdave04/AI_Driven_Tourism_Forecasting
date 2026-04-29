# ─────────────────────────────────────────────────────────────────────────────
# risk.py  |  Admin Dashboard — Crowd & Risk: RF Classifier Deep Dive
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
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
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
CLF_FEAT = [
    "Visitors_Count", "Season_Num", "Is_Weekend_Num",
    "Avg_AQI", "Avg_Rainfall_mm",
    "Zone_Enc", "Weather_Type_Enc", "Accessibility_Enc", "Place_Type_Enc",
]

CROWD_COLORS_FALLBACK = {
    "Low":     "#4cd97b",
    "Medium":  "#fcd97d",
    "High":    "#e05c5c",
    "Extreme": "#a855f7",
}

SAFE_WX    = {"Clear", "Pleasant", "Sunny", "Cool", "Partly Cloudy"}
CAUTION_WX = {"Cloudy", "Warm", "Rainy", "Humid", "Cold", "Foggy", "Snowy"}


def risk_category(weather: str) -> str:
    if weather in SAFE_WX:    return "Safe"
    if weather in CAUTION_WX: return "Caution"
    return "High Risk"


# ─────────────────────────────────────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────────────────────────────────────
def show():
    df     = load_data()
    cache_data     = get_cache()
    df_enc = cache_data.df
    kpi_css()

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown('<div class="page-title">Crowd & Risk — RF Classifier Deep Dive</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">RF Classifier + Isolation Forest: live crowd prediction, '
        'anomaly detection, classifier metrics, weather risk and destination safety intelligence. '
        'All KPIs, charts and maps are ML Generated.</div>',
        unsafe_allow_html=True,
    )

    # ── Load both ML models up-front ─────────────────────────────────────────

    # Isolation Forest
    try:
        from ml_models.isolation_forest import get_anomaly_summary, get_anomaly_df
        summary = get_anomaly_summary()
        anom_df = get_anomaly_df()
        IF_OK   = True
    except Exception:
        summary = {"n_anomalies": 0, "anomaly_pct": 0, "n_normal": 0, "top_states": []}
        anom_df = pd.DataFrame()
        IF_OK   = False

    n_anom     = summary["n_anomalies"]
    anom_pct   = summary["anomaly_pct"]
    n_normal   = summary["n_normal"]
    top_states = summary["top_states"]
    top_state  = top_states[0] if top_states else "—"
    poor_aqi   = int(
        df[df["AQI_Bucket"].isin(["Poor", "Very Poor", "Severe"])].shape[0]
    ) if "AQI_Bucket" in df.columns else 0

    # RF Classifier
    try:
        from ml_models.rf_classifier import (
            load_rf_crowd, make_crowd_labels,
            predict_crowd_proba,
            CROWD_COLORS, CROWD_LABEL_MAP,
        )
        model_rf, scaler_rf = load_rf_crowd()
        X   = df_enc[CLF_FEAT].fillna(0)
        y   = make_crowd_labels(df_enc["Visitors_Count"])
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y,
        )
        y_pred_te     = model_rf.predict(scaler_rf.transform(X_te))
        cm            = confusion_matrix(y_te, y_pred_te)
        present       = sorted(y.unique().tolist())
        present_names = [CROWD_LABEL_MAP[i] for i in present]
        report        = classification_report(
            y_te, y_pred_te,
            labels=present, target_names=present_names,
            output_dict=True, zero_division=0,
        )
        accuracy  = float((y_pred_te == np.array(y_te)).mean())
        RF_OK     = True
    except Exception:
        RF_OK         = False
        accuracy      = 0
        CROWD_COLORS  = CROWD_COLORS_FALLBACK.copy()
        CROWD_LABEL_MAP = {0: "Low", 1: "Medium", 2: "High", 3: "Extreme"}

    # RF crowd counts
    try:
        pl_cr         = df_enc.drop_duplicates("Place_Name").copy()
        cc_cr         = pl_cr["RF_Crowd"].value_counts()
        safe_pct_cr   = round((cc_cr.get("Low", 0) + cc_cr.get("Medium", 0)) / len(pl_cr) * 100, 1)
        extreme_ct_cr = cc_cr.get("Extreme", 0)
    except Exception:
        safe_pct_cr   = 75
        extreme_ct_cr = 0
        cc_cr         = pd.Series(dtype=int)

    # ── ROW 1: Combined KPIs (IF + RF) ───────────────────────────────────────
    st.markdown(kpi_html([
        ("", f"{n_anom:,}",       "Isolation Forest Anomalies",  "● Flagged by model",        "kpi-down"),
        ("", f"{anom_pct}%",      "Anomaly Rate %",               "● Contamination=5%",        "kpi-down"),
        ("", f"{safe_pct_cr}%",   "RF Safe Destinations",         "● Low + Medium crowd",      "kpi-up"),
        ("", f"{extreme_ct_cr}",  "Extreme Crowd Destinations",   "● RF Classifier — Extreme", "kpi-down"),
    ]), unsafe_allow_html=True)

    # ── Destination selector for live prediction ──────────────────────────────
    all_places = (
        sorted(df["Place_Name"].dropna().unique().tolist())
        if "Place_Name" in df.columns else []
    )
    sel_place = st.selectbox(
        "Select a destination for live crowd prediction:", all_places, key="cr_place_admin",
    )

    # Compute live values for selected place
    live_crowd = "Medium"
    if sel_place and RF_OK:
        try:
            row = df_enc[df_enc["Place_Name"] == sel_place].head(1)
            if len(row):
                live_crowd = (
                    str(row.iloc[0].get("RF_Crowd", "Medium"))
                    if "RF_Crowd" in row.columns else "Medium"
                )
        except Exception:
            pass

    live_risk = "✅ Normal"
    try:
        adf_check = get_anomaly_df() if IF_OK else pd.DataFrame()
        if len(adf_check) and "Place_Name" in adf_check.columns and sel_place:
            match = adf_check[adf_check["Place_Name"] == sel_place]
            if len(match) and bool(match["Is_Anomaly"].any()):
                live_risk = "Anomaly"
    except Exception:
        pass

    # ── Live prediction KPIs for selected place ───────────────────────────────
    crowd_cls = {"Low": "kpi-up", "Medium": "kpi-neu", "High": "kpi-down", "Extreme": "kpi-down"}
    st.markdown(kpi_html([
        ("", live_crowd,    "RF Crowd Prediction",        f"● {sel_place[:20] if sel_place else '—'}",  crowd_cls.get(live_crowd, "kpi-neu")),
        ("", live_risk,     "Isolation Forest Risk Flag", "● Anomaly detection",                         "kpi-down" if "Anomaly" in live_risk else "kpi-up"),
        ("", top_state[:14],"Top Anomaly State",          "● Most anomalies detected",                   "kpi-down"),
        ("", f"{poor_aqi:,}","Poor AQI Destinations",    "● Poor/Very Poor/Severe",                     "kpi-down"),
    ]), unsafe_allow_html=True)

    # ── Crowd Level Probability bars ──────────────────────────────────────────
    if RF_OK and sel_place:
        try:
            row = df_enc[df_enc["Place_Name"] == sel_place].head(1)
            if len(row):
                proba = predict_crowd_proba({f: row.iloc[0].get(f, 0) for f in CLF_FEAT})
                st.markdown(
                    '<div class="section-hd">Crowd Level Probability</div>',
                    unsafe_allow_html=True,
                )
                cols_p = st.columns(4)
                for i, (level, prob) in enumerate(proba.items()):
                    col = CROWD_COLORS.get(level, BLUE)
                    with cols_p[i]:
                        st.markdown(f"""
                        <div style="background:{col}22;border:1px solid {col}44;border-radius:10px;
                            padding:14px;text-align:center;">
                            <div style="font-size:1.3rem;font-weight:800;color:{col};">{prob*100:.1f}%</div>
                            <div style="font-size:0.78rem;color:#5a6a8a;margin-top:4px;">{level}</div>
                        </div>""", unsafe_allow_html=True)
        except Exception:
            pass
    # ── Anomaly Alert Map ─────────────────────────────────────────────────────
    st.markdown(
        '<div class="section-hd">Anomaly Alert Map — Red = Isolation Forest Flagged</div>',
        unsafe_allow_html=True,
    )
    if IF_OK and len(anom_df) and "Latitude" in anom_df.columns:
        try:
            map_df   = anom_df.dropna(subset=["Latitude", "Longitude"]).drop_duplicates("Place_Name").head(400)
            risk_map = folium.Map(location=[22.5, 82.5], zoom_start=5, tiles="CartoDB dark_matter")
            for _, row in map_df.iterrows():
                is_anom = bool(row.get("Is_Anomaly", False))
                fc      = "red" if is_anom else "green"
                status  = "Anomaly" if is_anom else "Normal"
                v       = int(row.get("Visitors_Count", 0))
                aqi     = float(row.get("Avg_AQI", 0))
                folium.CircleMarker(
                    location=[float(row["Latitude"]), float(row["Longitude"])],
                    radius=7 if is_anom else 5,
                    color=fc, fill=True, fill_color=fc,
                    fill_opacity=0.9 if is_anom else 0.5,
                    popup=folium.Popup(
                        f"<b>{row.get('Place_Name','')}</b><br>State: {row.get('Location_State','')}<br>"
                        f"Visitors: {v:,}<br>AQI: {aqi:.0f}<br>Status: {status}",
                        max_width=200,
                    ),
                    tooltip=f"{row.get('Place_Name', '')} — {status}",
                ).add_to(risk_map)
            st_folium(risk_map, use_container_width=True, height=460, returned_objects=[])
        except Exception as e:
            st.warning(f"Anomaly map: {e}")

    # ── Scatter (IF) + Pie (Normal vs Anomaly) ────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            '<div class="section-hd">Top States by Anomaly Count</div>',
            unsafe_allow_html=True,
        )
        if IF_OK and len(anom_df) and "Location_State" in anom_df.columns:
            try:
                state_counts = anom_df[anom_df["Is_Anomaly"]]["Location_State"].value_counts().head(10)
                fig = go.Figure(go.Bar(
                    x=state_counts.values.tolist(),
                    y=state_counts.index.tolist(),
                    orientation="h",
                    marker=dict(
                        color=state_counts.values.tolist(),
                        colorscale=[[0, "#3a1515"], [1, RED]],
                        showscale=False,
                    ),
                    text=state_counts.values.tolist(),
                    textposition="outside",
                    textfont=dict(color="#e2e6f0"),
                ))
                fig.update_layout(**base_layout(""), height=380)
                apply_axes(fig, reversed_y=True)
                st.plotly_chart(fig, use_container_width=True, key="rm_state_bar")
            except Exception as e:
                st.info(f"Bar: {e}")

    with col2:
        st.markdown(
            '<div class="section-hd">RF Classifier — Confusion Matrix</div>',
            unsafe_allow_html=True,
        )
        if RF_OK:
            try:
                fig = go.Figure(go.Heatmap(
                    z=cm.tolist(),
                    x=present_names, y=present_names,
                    colorscale=[[0, "#0a1628"], [0.5, BLUE], [1, GOLD]],
                    text=[[str(v) for v in r] for r in cm],
                    texttemplate="%{text}",
                    textfont=dict(size=14, color="white"),
                    showscale=True,
                ))
                fig.update_layout(**base_layout(""))
                fig.update_xaxes(title_text="Predicted", color="#9aabcc")
                fig.update_yaxes(title_text="Actual",    color="#9aabcc", autorange="reversed")
                st.plotly_chart(fig, use_container_width=True, key="cr_conf_matrix")
            except Exception as e:
                st.info(f"Confusion matrix: {e}")


    # ── Weather Risk Distribution ─────────────────────────────────────────────
    st.markdown(
        '<div class="section-hd">Weather Risk Distribution</div>',
        unsafe_allow_html=True,
    )
    if "Weather_Type" in df.columns:
        risk_df = df["Weather_Type"].value_counts().reset_index()
        risk_df.columns = ["Weather", "Count"]
        risk_df["Risk"] = risk_df["Weather"].apply(risk_category)
        risk_colors = {"Safe": GREEN, "Caution": GOLD, "High Risk": RED}
        fig = go.Figure(go.Bar(
            x=risk_df["Weather"].tolist(),
            y=risk_df["Count"].tolist(),
            marker_color=[risk_colors.get(r, BLUE) for r in risk_df["Risk"]],
            text=risk_df["Count"].tolist(),
            textposition="outside",
            textfont=dict(color="#e2e6f0", size=9),
        ))
        fig.update_layout(**base_layout(""))
        apply_axes(fig, tickangle=-30)
        st.plotly_chart(fig, use_container_width=True, key="cr_weather_bar")
    # ── Histogram + Top States bar ────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="section-hd">Anomaly Score Distribution</div>',
            unsafe_allow_html=True,
        )
        if IF_OK and len(anom_df) and "Anomaly_Score" in anom_df.columns:
            try:
                normal_scores = anom_df[~anom_df["Is_Anomaly"]]["Anomaly_Score"].tolist()
                anomal_scores = anom_df[anom_df["Is_Anomaly"]]["Anomaly_Score"].tolist()
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=normal_scores, nbinsx=40, name="Normal",
                    marker=dict(color=BLUE, opacity=0.7),
                ))
                fig.add_trace(go.Histogram(
                    x=anomal_scores, nbinsx=20, name="Anomaly",
                    marker=dict(color=RED, opacity=0.85),
                ))
                fig.update_layout(
                    **base_layout(""),
                    barmode="overlay",
                    legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                )
                apply_axes(fig, x_title="Anomaly Score (more negative = more anomalous)")
                st.plotly_chart(fig, use_container_width=True, key="rm_histogram")
            except Exception as e:
                st.info(f"Histogram: {e}")

    with c2:
        st.markdown(
            '<div class="section-hd">Isolation Forest — Visitors vs AQI</div>',
            unsafe_allow_html=True,
        )
        if IF_OK and len(anom_df) and "Avg_AQI" in anom_df.columns:
            try:
                normal = anom_df[~anom_df["Is_Anomaly"]].sample(
                    min(400, (~anom_df["Is_Anomaly"]).sum()), random_state=42,
                )
                anomal = anom_df[anom_df["Is_Anomaly"]]
                fig    = go.Figure()
                fig.add_trace(go.Scatter(
                    x=normal["Avg_AQI"].tolist(), y=normal["Visitors_Count"].tolist(),
                    mode="markers", name="Normal",
                    marker=dict(color=BLUE, size=4, opacity=0.4),
                    text=(normal["Place_Name"].tolist() if "Place_Name" in normal.columns else [""] * len(normal)),
                    hovertemplate="<b>%{text}</b><br>AQI:%{x}<br>Visitors:%{y}<extra></extra>",
                ))
                fig.add_trace(go.Scatter(
                    x=anomal["Avg_AQI"].tolist(), y=anomal["Visitors_Count"].tolist(),
                    mode="markers", name="Anomaly",
                    marker=dict(color=RED, size=8, opacity=0.9, symbol="x",
                                line=dict(width=1.5, color=RED)),
                    text=(anomal["Place_Name"].tolist() if "Place_Name" in anomal.columns else [""] * len(anomal)),
                    hovertemplate="<b>%{text}</b><br>AQI:%{x}<br>Visitors:%{y}<extra></extra>",
                ))
                fig.update_layout(
                    **base_layout(""),
                    legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                    height=400,
                )
                apply_axes(fig, x_title="Avg AQI", y_title="Visitors Count")
                st.plotly_chart(fig, use_container_width=True, key="rm_scatter")
            except Exception as e:
                st.info(f"Scatter: {e}")

    # ── RF Classifier — Crowd Distribution + Confusion Matrix ─────────────────
    cr1, cr2 = st.columns(2)
    with cr1:
        st.markdown(
            '<div class="section-hd">RF Classifier — Crowd Distribution</div>',
            unsafe_allow_html=True,
        )
        try:
            fig = go.Figure(go.Pie(
                labels=cc_cr.index.tolist(),
                values=cc_cr.values.tolist(),
                hole=0.5,
                marker=dict(colors=[CROWD_COLORS.get(l, BLUE) for l in cc_cr.index]),
                textfont=dict(color="#e2e6f0"),
            ))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True, key="cr_pie_dist")
        except Exception as e:
            st.info(f"Pie: {e}")

    with cr2:
        st.markdown(
            '<div class="section-hd">Isolation Forest — Normal vs Anomaly Split</div>',
            unsafe_allow_html=True,
        )
        try:
            fig = go.Figure(go.Pie(
                labels=["Normal", "Anomaly"],
                values=[n_normal, n_anom],
                hole=0.5,
                marker=dict(colors=[GREEN, RED]),
                textfont=dict(color="#e2e6f0"),
            ))
            fig.update_layout(**base_layout(""))
            apply_axes(fig)
            st.plotly_chart(fig, use_container_width=True, key="rm_pie")
        except Exception as e:
            st.info(f"Pie: {e}")

    # ── Precision / Recall / F1 per class ────────────────────────────────────
    st.markdown(
        '<div class="section-hd">RF Classifier — Precision / Recall / F1 per Crowd Class</div>',
        unsafe_allow_html=True,
    )
    if RF_OK:
        try:
            metrics_data = [
                {
                    "Class":     cls_name,
                    "Precision": report[cls_name]["precision"],
                    "Recall":    report[cls_name]["recall"],
                    "F1-Score":  report[cls_name]["f1-score"],
                }
                for cls_name in present_names if cls_name in report
            ]
            if metrics_data:
                mdf = pd.DataFrame(metrics_data)
                fig = go.Figure()
                for metric, color in [("Precision", BLUE), ("Recall", GOLD), ("F1-Score", GREEN)]:
                    fig.add_trace(go.Bar(
                        name=metric,
                        x=mdf["Class"].tolist(),
                        y=mdf[metric].tolist(),
                        marker_color=color,
                        text=[f"{v:.2f}" for v in mdf[metric]],
                        textposition="outside",
                        textfont=dict(color="#e2e6f0"),
                    ))
                fig.update_layout(
                    **base_layout(""),
                    barmode="group",
                    legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)"),
                )
                apply_axes(fig, y_title="Score (0–1)")
                st.plotly_chart(fig, use_container_width=True, key="cr_f1_bar")
        except Exception as e:
            st.info(f"F1 chart: {e}")



    # ── Safety Tips for selected destination ──────────────────────────────────
    st.markdown(
        '<div class="section-hd">Safety Tips for Selected Destination</div>',
        unsafe_allow_html=True,
    )
    if sel_place and "Place_Name" in df.columns:
        tips_row = df[df["Place_Name"] == sel_place].head(1)
        if len(tips_row):
            r    = tips_row.iloc[0]
            tips = {
                "Place Name":         r.get("Place_Name",         "—"),
                "Best Time to Visit": r.get("Best_Time_to_Visit", "—"),
                "Best Time of Day":   r.get("Best_Time_of_Day",   "—"),
                "Accessibility":      r.get("Accessibility",      "—"),
                "Weekly Off":         r.get("Weekly_Off",         "—"),
                "DSLR Allowed":       r.get("DSLR_Allowed",       "—"),
                "Opening Time":       r.get("Opening_Time",       "—"),
                "Closing Time":       r.get("Closing_Time",       "—"),
                "RF Crowd Level":     live_crowd,
                "Risk Flag":          live_risk,
                "Avg AQI":            f"{r.get('Avg_AQI', 0):.0f}",
                "AQI Category":       r.get("AQI_Bucket",         "—"),
                "Avg Rainfall (mm)":  f"{r.get('Avg_Rainfall_mm', 0):.1f}",
                "Avg Temperature":    f"{r.get('Avg_Temperature', 0):.1f}°C",
            }
            tips_df = pd.DataFrame(list(tips.items()), columns=["Field", "Value"])
            st.dataframe(tips_df, use_container_width=True, hide_index=True)