import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os, requests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, base_layout, apply_axes, kpi_css, kpi_html, BLUE, GOLD, GREEN, RED

try:
    from config import OWM_API_KEY as owm_api_key
except Exception:
    owm_api_key = ""

def get_live_weather(city: str) -> dict:
    """Fetch live weather for a city from OpenWeatherMap. Returns dict with temp, humidity, desc."""
    if not owm_api_key or not city:
        return {}
    try:
        resp = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": f"{city},IN", "appid": owm_api_key, "units": "metric"},
            timeout=3
        )
        if resp.status_code == 200:
            d = resp.json()
            return {
                "temp":     round(d["main"]["temp"], 1),
                "humidity": d["main"]["humidity"],
                "desc":     d["weather"][0]["description"].title(),
            }
    except Exception:
        pass
    return {}
from sklearn.preprocessing import LabelEncoder

def encode_data(df):
    df = df.copy()
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    MONTH_ORDER = ['January','February','March','April','May','June','July','August','September','October','November','December']
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Month_Num"]      = df["Month"].map({m:i+1 for i,m in enumerate(MONTH_ORDER)}).fillna(6)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes":1,"No":0}).fillna(0)
    for col in ["Place_Type","Zone","Weather_Type","Tourist_Type","Accessibility","Location_State"]:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
    for col in ["Visitors_Count","Ticket_Price","Google_Rating","Avg_Hotel_Price","Avg_AQI","Avg_Rainfall_mm"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    nc = df.select_dtypes(include=[np.number]).columns
    df[nc] = df[nc].fillna(df[nc].median())
    return df

CLF_FEAT = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
            "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]

def show():
    df = load_data()
    kpi_css()
    cache_data = get_cache(); df_enc = cache_data.df

    st.markdown('<div class="page-title">Search Packages</div>', unsafe_allow_html=True)

    # Filters
    def opts(col):
        return ["All"] + sorted(df[col].dropna().unique().tolist()) if col in df.columns else ["All"]

    fc1,fc2,fc3,fc4 = st.columns(4)
    with fc1: sel_type   = st.selectbox("Place Type",    opts("Place_Type"),     key="sp_type2")
    with fc2: sel_state  = st.selectbox("State",         opts("Location_State"), key="sp_state2")
    with fc3: sel_season = st.selectbox("Season",        opts("Season"),         key="sp_season2")
    with fc4: sel_access = st.selectbox("Accessibility", opts("Accessibility"),  key="sp_access2")
    fc5,fc6,fc7 = st.columns(3)
    with fc5: sel_tourist= st.selectbox("Tourist Type",  opts("Tourist_Type"),   key="sp_tourist2")
    with fc6: search     = st.text_input("Search by Name/City", placeholder="e.g. Taj Mahal, Goa…", key="sp_search2")
    with fc7: sel_date   = st.date_input("Travel Date", value=None, min_value=None, max_value=None, key="sp_date2")

    fdf = df_enc.copy()
    if sel_type   != "All": fdf = fdf[fdf["Place_Type"]     == sel_type]
    if sel_state  != "All": fdf = fdf[fdf["Location_State"] == sel_state]
    if sel_season != "All": fdf = fdf[fdf["Season"]         == sel_season]
    if sel_access != "All": fdf = fdf[fdf["Accessibility"]  == sel_access]
    if sel_tourist!= "All": fdf = fdf[fdf["Tourist_Type"]   == sel_tourist]
    if search:
        mask = pd.Series([False]*len(fdf), index=fdf.index)
        for col in ["Place_Name","Location_City"]:
            if col in fdf.columns:
                mask |= fdf[col].astype(str).str.contains(search, case=False, na=False)
        fdf = fdf[mask]

    # Show selected travel date banner if a date was picked
    if sel_date:
        import datetime
        st.markdown(
            f'<div style="background:rgba(100,196,255,0.06);border:1px solid rgba(100,196,255,0.2);'
            f'border-radius:10px;padding:10px 16px;margin-bottom:10px;font-size:0.88rem;color:#64c4ff;">'
            f'📅 Showing results for travel date: <b>{sel_date.strftime("%d %B %Y")}</b>'
            f'</div>',
            unsafe_allow_html=True
        )

    #  ML KPIs
    try:
        from ml_models.rf_classifier import predict_crowd_level, CROWD_COLORS
        sample = fdf.drop_duplicates("Place_Name").head(50)
        crowd_preds = df_enc["RF_Crowd"].tolist()
        from collections import Counter
        common_crowd = Counter(crowd_preds).most_common(1)[0][0] if crowd_preds else "Medium"
    except: common_crowd = "Medium"

    try:
        from ml_models.kmeans_clustering import get_place_cluster, CLUSTER_NAMES
        if "Place_Name" in fdf.columns:
            sample_place = fdf["Place_Name"].dropna().iloc[0] if len(fdf) else ""
            price_cluster = get_place_cluster(sample_place)
        else: price_cluster = "Budget Explorer"
    except: price_cluster = "Budget Explorer"

    try:
        from ml_models.cosine_similarity import get_similar_places
        if "Place_Name" in fdf.columns and len(fdf):
            top_result = fdf["Place_Name"].dropna().iloc[0]
            alts = get_similar_places(top_result, top_n=1)
            best_alt = alts.iloc[0]["Place_Name"] if len(alts) else "—"
        else: best_alt = "—"
    except: best_alt = "—"

    st.markdown(kpi_html([
        ("", f"{len(fdf):,}",       "Matching Destinations",     "● Current filter results", "kpi-neu"),
        ("", common_crowd,           "RF Classifier Avg Crowd",   "● Predicted crowd level",  "kpi-neu"),
        ("", price_cluster[:14],     "K-Means Price Cluster",     "● Budget category",        "kpi-neu"),
        ("", best_alt[:14]+"…" if len(str(best_alt))>14 else best_alt,
               "Cosine Best Alternative",  "● If top result is crowded","kpi-up"),
    ]), unsafe_allow_html=True)

    # CHART 1: Bar + CHART 2: Treemap
    c1, c2 = st.columns(2)
    with c1:
        pt = fdf["Place_Type"].value_counts().head(10) if "Place_Type" in fdf.columns else pd.Series()
        if len(pt):
            fig = go.Figure(go.Bar(
                x=pt.index.tolist(), y=pt.values.tolist(),
                marker_color=BLUE,
                text=pt.values.tolist(), textposition="outside",
                textfont=dict(color="#e2e6f0")))
            fig.update_layout(**base_layout("Results by Place Type"))
            apply_axes(fig, tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "Zone" in fdf.columns and "Place_Type" in fdf.columns and len(fdf) > 0:
            try:
                grp = fdf.groupby(["Zone","Place_Type"]).size().reset_index(name="Count")
                fig = px.treemap(grp, path=["Zone","Place_Type"], values="Count",
                                 color="Count", color_continuous_scale=[[0,"#1a2d45"],[1,BLUE]])
                fig.update_layout(**base_layout("Results by Zone → Place Type"))
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.info(f"Treemap: {e}")

    # Auto-suggestion for crowded suggest moderate
    if common_crowd in ["High","Extreme"] and "Place_Name" in fdf.columns and len(fdf):
        try:
            from ml_models.cosine_similarity import suggest_moderate_alternative
            first_place = fdf["Place_Name"].dropna().iloc[0]
            alternatives = suggest_moderate_alternative(first_place, top_n=3)
            if len(alternatives):
                st.markdown(f"""
                <div style="background:rgba(252,217,125,0.06);border:1px solid rgba(252,217,125,0.2);
                    border-radius:12px;padding:16px 20px;margin:12px 0;">
                    <div style="font-size:0.9rem;font-weight:700;color:#fcd97d;margin-bottom:8px;">
                        💡 Auto-Suggestion — Crowd is {common_crowd}! Cosine Similarity recommends:
                    </div>""", unsafe_allow_html=True)
                for _, alt in alternatives.iterrows():
                    st.markdown(f"""
                    <div style="font-size:0.85rem;color:#9aabcc;padding:4px 0;">
                        → <b style="color:#e2e6f0;">{alt.get('Place_Name','—')}</b>
                        ({alt.get('Location_State','—')}) — 
                        Similarity: <b style="color:#fcd97d;">{alt.get('Similarity_Score',0):.1f}%</b>
                    </div>""", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
        except Exception:
            pass

    # ── CHART 3: Cosine similarity scores bar ─────────────────
    if "Place_Name" in fdf.columns and len(fdf):
        try:
            from ml_models.cosine_similarity import get_similar_places
            top_place = fdf["Place_Name"].dropna().iloc[0]
            sims = get_similar_places(top_place, top_n=6)
            if len(sims):
                st.markdown(f'<div class="section-hd">Cosine Similarity For Places Similar to {top_place}</div>', unsafe_allow_html=True)
                fig = go.Figure(go.Bar(
                    x=[n[:20] for n in sims["Place_Name"].tolist()],
                    y=sims["Similarity_Score"].tolist(),
                    marker_color=sims["Similarity_Score"].tolist(),
                    marker=dict(colorscale=[[0,"#1a3a5c"],[1,BLUE]], showscale=False),
                    text=[f"{s:.1f}%" for s in sims["Similarity_Score"].tolist()],
                    textposition="outside", textfont=dict(color="#e2e6f0")))
                fig.update_layout(**base_layout(""))
                apply_axes(fig, tickangle=-20, y_title="Similarity Score (%)")
                st.plotly_chart(fig, use_container_width=True)
        except Exception:
            pass

    # Head to Head Comparison
    st.markdown('<div class="section-hd">Head to Head Comparison</div>', unsafe_allow_html=True)
    all_places = sorted(df["Place_Name"].dropna().unique().tolist()) if "Place_Name" in df.columns else []
    if all_places:
        h1, h2 = st.columns(2)
        with h1: place_a = st.selectbox("Place A", all_places, key="h2h_a")
        with h2: place_b = st.selectbox("Place B", all_places, index=min(1,len(all_places)-1), key="h2h_b")

        if st.button("Compare", use_container_width=True, key="h2h_btn"):
            try:
                from ml_models.rf_classifier import predict_crowd_level as pcl, CROWD_COLORS
                from ml_models.cosine_similarity import compare_two_places
                row_a = df_enc[df_enc["Place_Name"]==place_a].head(1)
                row_b = df_enc[df_enc["Place_Name"]==place_b].head(1)
                crowd_a = row_a.iloc[0].get("RF_Crowd","Medium") if len(row_a) else "Medium"
                crowd_b = row_b.iloc[0].get("RF_Crowd","Medium") if len(row_b) else "Medium"
                comp = compare_two_places(place_a, place_b)
                sim_score = comp.get("similarity_score", 0)

                # Live weather via OpenWeatherMap
                city_a = row_a.iloc[0].get("Location_City","") if len(row_a) else ""
                city_b = row_b.iloc[0].get("Location_City","") if len(row_b) else ""
                with st.spinner("Fetching live weather..."):
                    wx_a = get_live_weather(city_a)
                    wx_b = get_live_weather(city_b)

                def weather_str(wx):
                    if wx:
                        return f"🌡️ {wx['temp']}°C · 💧 {wx['humidity']}% · {wx['desc']}"
                    return "Weather unavailable"

                c1, c2 = st.columns(2)
                with c1:
                    ca = CROWD_COLORS.get(crowd_a, BLUE)
                    da = row_a.iloc[0] if len(row_a) else pd.Series()
                    st.markdown(f"""
                    <div style="background:rgba(255,255,255,0.03);border:2px solid {ca};
                        border-radius:12px;padding:16px;text-align:center;">
                        <div style="font-size:1.1rem;font-weight:800;color:#e2e6f0;">{place_a}</div>
                        <div style="margin:8px 0;padding:4px 12px;background:{ca}22;
                            color:{ca};border-radius:20px;display:inline-block;font-weight:700;">
                            RF Crowd: {crowd_a}</div>
                        <div style="font-size:0.85rem;color:#5a6a8a;margin-top:8px;">
                            State: {da.get('Location_State','—')}<br>
                            Avg Visitors: {int(da.get('Visitors_Count',0)):,}<br>
                            Google Rating: {da.get('Google_Rating',0):.1f}⭐<br>
                            Ticket: ₹{da.get('Ticket_Price',0):.0f}<br>
                            Hotel: ₹{da.get('Avg_Hotel_Price',0):.0f}/night<br>
                            AQI: {da.get('AQI_Bucket','—')}<br>
                            Best Season: {da.get('Best_Time_to_Visit','—')}
                        </div>
                        <div style="font-size:0.78rem;color:#64c4ff;margin-top:8px;
                            background:rgba(100,196,255,0.06);border-radius:8px;padding:6px;">
                            🌤️ Live: {weather_str(wx_a)}
                        </div>
                    </div>""", unsafe_allow_html=True)
                with c2:
                    cb = CROWD_COLORS.get(crowd_b, BLUE)
                    db = row_b.iloc[0] if len(row_b) else pd.Series()
                    st.markdown(f"""
                    <div style="background:rgba(255,255,255,0.03);border:2px solid {cb};
                        border-radius:12px;padding:16px;text-align:center;">
                        <div style="font-size:1.1rem;font-weight:800;color:#e2e6f0;">{place_b}</div>
                        <div style="margin:8px 0;padding:4px 12px;background:{cb}22;
                            color:{cb};border-radius:20px;display:inline-block;font-weight:700;">
                            RF Crowd: {crowd_b}</div>
                        <div style="font-size:0.85rem;color:#5a6a8a;margin-top:8px;">
                            State: {db.get('Location_State','—')}<br>
                            Avg Visitors: {int(db.get('Visitors_Count',0)):,}<br>
                            Google Rating: {db.get('Google_Rating',0):.1f}⭐<br>
                            Ticket: ₹{db.get('Ticket_Price',0):.0f}<br>
                            Hotel: ₹{db.get('Avg_Hotel_Price',0):.0f}/night<br>
                            AQI: {db.get('AQI_Bucket','—')}<br>
                            Best Season: {db.get('Best_Time_to_Visit','—')}
                        </div>
                        <div style="font-size:0.78rem;color:#64c4ff;margin-top:8px;
                            background:rgba(100,196,255,0.06);border-radius:8px;padding:6px;">
                            🌤️ Live: {weather_str(wx_b)}
                        </div>
                    </div>""", unsafe_allow_html=True)

                st.markdown(f"""
                <div style="background:rgba(100,196,255,0.06);border:1px solid rgba(100,196,255,0.2);
                    border-radius:10px;padding:12px;text-align:center;margin-top:12px;">
                    <span style="color:#64c4ff;font-weight:700;">
                        Cosine Similarity Score: {sim_score:.1f}%
                    </span>
                </div>""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Comparison error: {e}")

    # TABLE Result cards
    st.markdown('<div class="section-hd">Top 12 Results</div>', unsafe_allow_html=True)
    try:
        from ml_models.rf_classifier import predict_crowd_level as pcl2, CROWD_COLORS
        top12 = fdf.drop_duplicates("Place_Name").head(12).copy()
        top12["RF_Crowd"] = top12["RF_Crowd"] if "RF_Crowd" in top12.columns else "Medium"
        show_cols = [c for c in ["Place_Name","Location_State","Place_Type","RF_Crowd",
                                   "Google_Rating","Ticket_Price","Avg_Hotel_Price","Accessibility"] if c in top12.columns]
        tbl = top12[show_cols].reset_index(drop=True)
        tbl.index += 1
        st.dataframe(tbl.style.format({"Google_Rating":"{:.2f}","Ticket_Price":"₹{:.0f}","Avg_Hotel_Price":"₹{:.0f}"}),
                     use_container_width=True)
    except Exception as e:
        st.info(f"Table: {e}")