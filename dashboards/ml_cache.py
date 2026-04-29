"""
dashboards/ml_cache.py
=======================
Central ML prediction cache for all dashboard pages.

THE PROBLEM this file solves:
    Every page was calling predict_visitors/predict_crowd_level in iterrows loops
    → 300+ individual pickle loads + predictions per KPI, on every page switch
    → Result: 10-30 second load time per page

THE SOLUTION:
    All heavy ML computations are wrapped in @st.cache_data here.
    First call: computes everything (takes ~10s once)
    Every subsequent call: returns instantly from cache (0ms)
    Cache persists across all page switches in the same session.

Usage in any page:
    from dashboards.ml_cache import get_ml_cache
    cache = get_ml_cache()
    # cache.kpi_visitors, cache.kpi_revenue, cache.df_with_crowd, etc.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

BASE_DIR   = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, BASE_DIR)

# Use model_loader for zero-overhead pickle access (cache_resource)
try:
    from dashboards.model_loader import get_model
except Exception:
    def get_model(name):
        path = os.path.join(MODELS_DIR, name + ".pkl")
        try:
            with open(path, "rb") as f:
                import pickle as pathlib_module; return pathlib_module.load(f)
        except Exception:
            return None

# ── Feature lists (shared, single source of truth) ───────────
RF_FEAT  = ["Season_Num","Month_Num","Day_Num","Is_Weekend_Num","Place_Age",
            "Ticket_Price","Google_Rating","Avg_Hotel_Price","Avg_Temperature",
            "Avg_AQI","Avg_Rainfall_mm","Place_Type_Enc","Zone_Enc",
            "Weather_Type_Enc","Accessibility_Enc","Tourist_Type_Enc","Airport_Num","Railway_Num"]

XGB_FEAT = ["Visitors_Count","Ticket_Price","Google_Rating","Review_Count_Lakhs",
            "Avg_Hotel_Price","Visit_Duration_Hours","Place_Type_Enc","Season_Num","Location_State_Enc"]

CLF_FEAT = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
            "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]

MONTH_ORDER = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
SHORT       = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
DAY_ORDER   = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
SHORT_DAY   = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']

CROWD_COLORS = {"Low":"#4cd97b","Medium":"#fcd97d","High":"#e05c5c","Extreme":"#a855f7"}
CROWD_FOLIUM = {"Low":"green","Medium":"orange","High":"red","Extreme":"darkred"}


# ── Step 1: Encode entire dataframe ONCE ─────────────────────
@st.cache_data(show_spinner=False)
def get_encoded_df() -> pd.DataFrame:
    """
    Loads CSV and encodes all features once.
    Cached — runs only ONCE per session, regardless of how many pages use it.
    """
    SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    DAY_MAP    = {d:i for i,d in enumerate(
                  ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])}
    MONTH_MAP  = {m:i+1 for i,m in enumerate(MONTH_ORDER)}

    # Find CSV
    candidates = [
        "travel_data_final.csv",
        os.path.join(BASE_DIR, "travel_data_final.csv"),
    ]
    df = None
    for p in candidates:
        if os.path.exists(p):
            df = pd.read_csv(p, low_memory=False)
            break
    if df is None:
        return pd.DataFrame()

    df = df.copy()
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Month_Num"]      = df["Month"].map(MONTH_MAP).fillna(6)
    df["Day_Num"]        = df["Day_of_Week"].map(DAY_MAP).fillna(0)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes":1,"No":0}).fillna(0)
    df["Airport_Num"]    = df["Airport_Within_50km"].map({"Yes":1,"No":0}).fillna(0)
    df["Railway_Num"]    = df["Railway_Available"].map({"Yes":1,"No":0}).fillna(0)
    df["Place_Age"]      = 2025 - pd.to_numeric(
        df.get("Establishment_Year", pd.Series([1990]*len(df))), errors="coerce"
    ).fillna(1990)

    cat_cols = ["Place_Type","Location_State","Zone","Weather_Type",
                "Tourist_Type","Accessibility"]
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))

    num_cols = ["Visitors_Count","Revenue","Ticket_Price","Google_Rating","Review_Count_Lakhs",
                "Avg_Hotel_Price","Avg_Temperature","Avg_Food_Cost","Avg_Restaurant_Rating",
                "Num_Restaurants","Avg_AQI","Avg_Rainfall_mm","Visit_Duration_Hours",
                "Latitude","Longitude"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    nc = df.select_dtypes(include=[np.number]).columns
    df[nc] = df[nc].fillna(df[nc].median())
    return df


# ── Step 2: Batch predict visitors (vectorized) ───────────────
@st.cache_data(show_spinner=False)
def get_all_visitor_predictions() -> np.ndarray:
    """
    Batch-predicts visitor count for ALL rows in one model.predict() call.
    Vectorized — no iterrows loop. ~100x faster than row-by-row.
    Returns numpy array of predicted visitors (one per row).
    """
    df = get_encoded_df()
    if df.empty:
        return np.array([])
    try:
        model = get_model("rf_visitor_model"); scaler = get_model("rf_visitor_scaler")
        if model is None or scaler is None: raise FileNotFoundError("rf_visitor models not trained")
        X = df[[c for c in RF_FEAT if c in df.columns]].fillna(0)
        for c in RF_FEAT:
            if c not in X.columns:
                X[c] = 0
        X = X[RF_FEAT]
        return model.predict(scaler.transform(X))
    except Exception:
        return df["Visitors_Count"].values if "Visitors_Count" in df.columns else np.array([])


# ── Step 3: Batch predict revenue (vectorized) ────────────────
@st.cache_data(show_spinner=False)
def get_all_revenue_predictions() -> np.ndarray:
    """Batch-predicts revenue for ALL rows in one call."""
    df = get_encoded_df()
    if df.empty:
        return np.array([])
    try:
        model = get_model("xgb_revenue_model"); scaler = get_model("xgb_revenue_scaler")
        if model is None or scaler is None: raise FileNotFoundError("xgb_revenue models not trained")
        X = df[[c for c in XGB_FEAT if c in df.columns]].fillna(0)
        for c in XGB_FEAT:
            if c not in X.columns:
                X[c] = 0
        X = X[XGB_FEAT]
        preds = model.predict(scaler.transform(X))
        return np.maximum(preds, 0)
    except Exception:
        return df["Revenue"].values if "Revenue" in df.columns else np.array([])


# ── Step 4: Batch predict crowd level (vectorized) ────────────
@st.cache_data(show_spinner=False)
def get_all_crowd_predictions() -> list:
    """
    Batch-predicts crowd level for ALL rows in one model.predict() call.
    Returns list of strings: ["Low", "Medium", "High", "Extreme", ...]
    """
    df = get_encoded_df()
    if df.empty:
        return []
    CROWD_MAP = {0:"Low",1:"Medium",2:"High",3:"Extreme"}
    try:
        model = get_model("rf_crowd_model"); scaler = get_model("rf_crowd_scaler")
        if model is None or scaler is None: raise FileNotFoundError("rf_crowd models not trained")
        X = df[[c for c in CLF_FEAT if c in df.columns]].fillna(0)
        for c in CLF_FEAT:
            if c not in X.columns:
                X[c] = 0
        X = X[CLF_FEAT]
        preds = model.predict(scaler.transform(X))
        return [CROWD_MAP.get(int(p), "Medium") for p in preds]
    except Exception:
        # Fallback: derive from visitor count using SRS thresholds
        if "Visitors_Count" in df.columns:
            def label(v):
                if v < 138:  return "Low"
                if v < 309:  return "Medium"
                if v < 814:  return "High"
                return "Extreme"
            return df["Visitors_Count"].apply(label).tolist()
        return ["Medium"] * len(df)


# ── Step 5: Get enriched dataframe with ALL predictions ───────
@st.cache_data(show_spinner=False)
def get_enriched_df() -> pd.DataFrame:
    """
    Returns encoded dataframe with 3 new ML-predicted columns:
        RF_Visitors  → predicted visitor count (float)
        XGB_Revenue  → predicted revenue (float)
        RF_Crowd     → predicted crowd level (str)

    This is the SINGLE DataFrame all pages should use.
    Computed once, reused by every page — zero re-computation.
    """
    df           = get_encoded_df()
    vis_preds    = get_all_visitor_predictions()
    rev_preds    = get_all_revenue_predictions()
    crowd_preds  = get_all_crowd_predictions()

    if len(vis_preds)   == len(df): df["RF_Visitors"] = vis_preds
    else:                            df["RF_Visitors"] = df.get("Visitors_Count", 200)
    if len(rev_preds)   == len(df): df["XGB_Revenue"]  = rev_preds
    else:                            df["XGB_Revenue"]  = df.get("Revenue", 0)
    if len(crowd_preds) == len(df): df["RF_Crowd"]    = crowd_preds
    else:                            df["RF_Crowd"]    = "Medium"

    return df


# ── Step 6: Pre-computed KPIs (used by overview + home) ──────
@st.cache_data(show_spinner=False)
def get_kpis() -> dict:
    """Returns all ML-powered KPIs as a dict. Computed once per session."""
    df = get_enriched_df()

    kpi_visitors = int(df["RF_Visitors"].mean()) if "RF_Visitors" in df.columns else 0
    kpi_revenue  = int(df[df["XGB_Revenue"] > 0]["XGB_Revenue"].mean()) if "XGB_Revenue" in df.columns else 0

    crowd_counts  = df["RF_Crowd"].value_counts() if "RF_Crowd" in df.columns else {}
    total         = max(len(df), 1)
    low_pct       = round(crowd_counts.get("Low", 0)  / total * 100, 1)
    high_ext_pct  = round((crowd_counts.get("High", 0) + crowd_counts.get("Extreme", 0)) / total * 100, 1)
    most_common_crowd = crowd_counts.idxmax() if len(crowd_counts) else "Medium"

    # Isolation Forest summary
    n_anomalies = 0
    anomaly_pct = 0.0
    try:
        idf = get_model("iforest_df")
        if idf is None: raise FileNotFoundError()
        n_anomalies = int(idf["Is_Anomaly"].sum())
        anomaly_pct = round(n_anomalies / len(idf) * 100, 2)
    except Exception:
        pass

    # K-Means summary
    largest_cluster = "Budget Explorer"
    try:
        kdf = get_model("kmeans_df")
        if kdf is None: raise FileNotFoundError()
        largest_cluster = kdf["Cluster_Name"].value_counts().idxmax()
    except Exception:
        pass

    # Month-wise predictions (for line charts)
    monthly_pred = {}
    if "Month" in df.columns and "RF_Visitors" in df.columns:
        monthly_pred = df.groupby("Month")["RF_Visitors"].mean().reindex(MONTH_ORDER).fillna(0).to_dict()

    # Season predictions
    season_pred = {}
    if "Season" in df.columns and "RF_Visitors" in df.columns:
        season_pred = df.groupby("Season")["RF_Visitors"].mean().to_dict()

    # Day of week predictions
    dow_pred = {}
    if "Day_of_Week" in df.columns and "RF_Visitors" in df.columns:
        dow_pred = df.groupby("Day_of_Week")["RF_Visitors"].mean().reindex(DAY_ORDER).fillna(0).to_dict()

    # Revenue by place type
    rev_by_type = {}
    if "Place_Type" in df.columns and "XGB_Revenue" in df.columns:
        rev_by_type = df.groupby("Place_Type")["XGB_Revenue"].mean().sort_values(ascending=False).head(10).to_dict()

    # Crowd by season (stacked)
    crowd_season = {}
    if "Season" in df.columns and "RF_Crowd" in df.columns:
        crowd_season = df.groupby(["Season", "RF_Crowd"]).size().unstack(fill_value=0).to_dict()

    best_season = max(season_pred, key=season_pred.get) if season_pred else "Winter"
    peak_month  = max(monthly_pred, key=monthly_pred.get) if monthly_pred else "December"
    low_candidates = [k for k,v in monthly_pred.items() if v > 0]
    low_month   = min(low_candidates, key=monthly_pred.get) if low_candidates else (min(monthly_pred, key=monthly_pred.get) if monthly_pred else "June")

    return {
        # Core KPIs
        "kpi_visitors":     kpi_visitors,
        "kpi_revenue":      kpi_revenue,
        "most_common_crowd": most_common_crowd,
        "low_pct":          low_pct,
        "high_ext_pct":     high_ext_pct,
        "n_anomalies":      n_anomalies,
        "anomaly_pct":      anomaly_pct,
        "largest_cluster":  largest_cluster,
        # Chart data
        "monthly_pred":     monthly_pred,
        "season_pred":      season_pred,
        "dow_pred":         dow_pred,
        "rev_by_type":      rev_by_type,
        "crowd_season":     crowd_season,
        # Derived
        "best_season":      best_season,
        "peak_month":       peak_month,
        "low_month":        low_month,
    }


# ── Step 7: Place-level predictions (for maps) ───────────────
@st.cache_data(show_spinner=False)
def get_place_predictions() -> pd.DataFrame:
    """
    Returns deduplicated place-level dataframe with RF_Crowd column.
    Used by crowd_map and travel_map — computed once, cached.
    """
    df = get_enriched_df()
    if df.empty or "Place_Name" not in df.columns:
        return pd.DataFrame()
    return df.drop_duplicates("Place_Name").copy()


# ── Step 8: Anomaly dataframe ─────────────────────────────────
@st.cache_data(show_spinner=False)
def get_anomaly_data() -> pd.DataFrame:
    """Returns Isolation Forest labeled dataframe. Loaded once."""
    try:
        result = get_model("iforest_df")
        if result is None: raise FileNotFoundError()
        return result
    except Exception:
        return pd.DataFrame()


# ── Step 9: K-Means labeled dataframe ────────────────────────
@st.cache_data(show_spinner=False)
def get_kmeans_data() -> pd.DataFrame:
    """Returns K-Means labeled dataframe with PCA columns. Loaded once."""
    try:
        # kmeans_df via model_loader
        with open(os.path.join(MODELS_DIR, "kmeans_df.pkl"), "rb") as f:
            return pickle.load(f)
    except Exception:
        return pd.DataFrame()


# ── Step 10: Model summary ────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_model_summary() -> dict:
    """Returns saved model metrics summary. Loaded once."""
    try:
        result = get_model("model_summary")
        if result is None: raise FileNotFoundError()
        return result
    except Exception:
        return {}


# ── Main cache object — single import in all pages ───────────
class MLCache:
    """
    Thin wrapper that gives pages clean attribute access to all cached data.

    Usage:
        from dashboards.ml_cache import get_ml_cache
        c = get_ml_cache()
        c.df          → enriched dataframe (all rows, ML predictions added)
        c.places      → deduplicated place-level df with RF_Crowd
        c.anomalies   → Isolation Forest labeled df
        c.kmeans_df   → K-Means labeled df
        c.kpis        → dict of all pre-computed KPI values
        c.summary     → model metrics dict
        c.RF_FEAT     → feature list for RF Regressor
        c.XGB_FEAT    → feature list for XGBoost
        c.CLF_FEAT    → feature list for RF Classifier
        c.MONTH_ORDER → month name list
        c.SHORT       → short month labels
        c.DAY_ORDER   → day name list
        c.CROWD_COLORS→ crowd level hex colors
        c.CROWD_FOLIUM→ crowd level folium colors
    """
    def __init__(self):
        self.df          = get_enriched_df()
        self.places      = get_place_predictions()
        self.anomalies   = get_anomaly_data()
        self.kmeans_df   = get_kmeans_data()
        self.kpis        = get_kpis()
        self.summary     = get_model_summary()
        self.RF_FEAT     = RF_FEAT
        self.XGB_FEAT    = XGB_FEAT
        self.CLF_FEAT    = CLF_FEAT
        self.MONTH_ORDER = MONTH_ORDER
        self.SHORT       = SHORT
        self.DAY_ORDER   = DAY_ORDER
        self.SHORT_DAY   = SHORT_DAY
        self.CROWD_COLORS  = CROWD_COLORS
        self.CROWD_FOLIUM  = CROWD_FOLIUM
        self.MODELS_DIR  = MODELS_DIR


def get_ml_cache() -> MLCache:
    """
    Returns MLCache instance. All underlying data is @st.cache_data —
    so no matter how many pages call this, computation only happens ONCE
    per session. Every subsequent call returns instantly.
    """
    return MLCache()
