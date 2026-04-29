"""
ml_models/isolation_forest.py
==============================
Model 5: Isolation Forest — Anomaly Detection

What this model does:
    Detects destination records with unusual/anomalous combinations
    of crowd, revenue, AQI, rainfall and temperature.

    Normal  → typical destination with expected crowd/revenue/AQI
    Anomaly → unusual spike or drop that needs an alert

    Examples of anomalies the model flags:
        - A place with extreme visitor count but very low revenue
        - A destination with severe AQI AND extreme crowd simultaneously
        - Places with unusual temperature + rainfall combinations
        - Revenue spikes that don't match visitor counts

Why Isolation Forest?
    Unlike other anomaly detection methods, Isolation Forest does not
    require labeled data (we don't have labeled "anomalies" in the CSV).
    It works by isolating points that are easy to separate from the rest —
    anomalies are isolated in fewer steps than normal points.
    Perfect for unsupervised anomaly detection on tabular tourism data.

Input Features (7):
    Visitors_Count, Revenue, Ticket_Price,
    Avg_AQI, Avg_Rainfall_mm, Avg_Temperature, Google_Rating

Target:
    1 = Normal, -1 = Anomaly (sklearn convention)
    Contamination = 5% (expected anomaly fraction)

Metrics:
    n_anomalies detected, anomaly_pct, top anomaly states

Used in app pages:
    - Admin Risk Monitor      → Anomaly scatter plot (Visitors vs AQI)
    - Admin Risk Monitor      → Anomaly flagged Folium map
    - Admin Risk Monitor      → Live anomaly checker widget
    - Admin Alerts            → Auto-generated anomaly alerts
    - User My Alerts          → Personal risk alerts
    - User Trip Planner       → Risk flag per day in itinerary
    - User Chatbot 1          → "⚠️ Anomaly detected at this destination"
    - User Weather & Risk     → Risk level badge

Pickle files saved:
    models/isolation_forest_model.pkl
    models/iforest_scaler.pkl
    models/iforest_df.pkl      (df with anomaly flags — for charts)
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# ── Constants ─────────────────────────────────────────────────
CONTAMINATION = 0.05   # 5% of records expected to be anomalous

# ── Feature list ──────────────────────────────────────────────
IFOREST_FEATURES = [
    "Visitors_Count", "Revenue", "Ticket_Price",
    "Avg_AQI", "Avg_Rainfall_mm", "Avg_Temperature", "Google_Rating"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Train ─────────────────────────────────────────────────────
def train_isolation_forest(df: pd.DataFrame) -> dict:
    """
    Trains Isolation Forest for anomaly detection on tourism data.

    Steps:
        1. Select 7 anomaly detection features
        2. MinMaxScaler (scale to [0,1] — distance matters here)
        3. Fit IsolationForest (200 estimators, contamination=5%)
        4. Get anomaly labels (1=Normal, -1=Anomaly)
        5. Get anomaly scores (higher = more normal)
        6. Add flags back to dataframe
        7. Save model + scaler + labeled df

    Args:
        df: Cleaned DataFrame from preprocessor (no encoding needed)

    Returns:
        dict with model, scaler, n_anomalies, anomaly_pct, df
    """
    print("\n" + "─" * 60)
    print("   🚨 Model 5: Isolation Forest — Anomaly Detection")
    print("─" * 60)

    # Validate features
    missing = [f for f in IFOREST_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    X = df[IFOREST_FEATURES].fillna(0)

    print(f"   Features      : {len(IFOREST_FEATURES)}")
    print(f"   Samples       : {len(X):,}")
    print(f"   Contamination : {CONTAMINATION*100:.0f}% expected anomalies")

    # MinMaxScaler — critical for distance-based anomaly detection
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    # n_estimators=200    : more trees = more stable anomaly detection
    # contamination=0.05  : tells the model to expect 5% anomalies
    # n_jobs=-1           : use all CPU cores
    print("   🏋️  Training Isolation Forest (200 estimators)...")
    model  = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1
    )
    preds  = model.fit_predict(X_scaled)    # 1=normal, -1=anomaly
    scores = model.decision_function(X_scaled)  # higher = more normal

    # Add results to dataframe
    df = df.copy()
    df["Anomaly"]       = preds
    df["Anomaly_Score"] = scores
    df["Is_Anomaly"]    = df["Anomaly"] == -1

    n_anomalies  = int(df["Is_Anomaly"].sum())
    anomaly_pct  = round(n_anomalies / len(df) * 100, 2)
    n_normal     = len(df) - n_anomalies

    print(f"   📊 Results:")
    print(f"      Total records  : {len(df):,}")
    print(f"      Normal         : {n_normal:,} ({100-anomaly_pct:.1f}%)")
    print(f"      Anomalies found: {n_anomalies:,} ({anomaly_pct}%)")

    # Top anomaly states
    top_states = []
    if "Location_State" in df.columns:
        top_states = (df[df["Is_Anomaly"]]["Location_State"]
                      .value_counts().head(5).index.tolist())
        print(f"   🔴 Top anomaly states: {', '.join(top_states)}")

    # Score range
    print(f"   📉 Score range: {scores.min():.4f} to {scores.max():.4f}")
    print(f"      (more negative = more anomalous)")

    # Save
    print("   💾 Saving...")
    save_model(model, "isolation_forest_model.pkl")
    save_model(scaler, "iforest_scaler.pkl")
    save_model(df, "iforest_df.pkl")

    return {
        "model":       model,
        "scaler":      scaler,
        "df":          df,
        "n_anomalies": n_anomalies,
        "anomaly_pct": anomaly_pct,
        "n_normal":    n_normal,
        "top_states":  top_states,
        "features":    IFOREST_FEATURES,
    }


# ── Check single record ───────────────────────────────────────
def check_anomaly(input_dict: dict) -> dict:
    """
    Checks if a single destination record is anomalous.

    Args:
        input_dict: dict with feature values, e.g.:
            {"Visitors_Count": 500, "Avg_AQI": 300, "Revenue": 50000, ...}

    Returns:
        dict: {
            "is_anomaly": bool,
            "score": float (more negative = more anomalous),
            "label": str ("⚠️ Anomaly Detected" or "✅ Normal"),
            "risk_level": str ("High" or "Low"),
            "risk_color": str (hex color)
        }
    """
    try:
        with open(os.path.join(MODELS_DIR, "isolation_forest_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "iforest_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return {
            "is_anomaly": False, "score": 0.0,
            "label": "✅ Normal (model not trained)",
            "risk_level": "Low", "risk_color": "#4cd97b"
        }

    row      = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in IFOREST_FEATURES}])
    X_scaled = scaler.transform(row)
    pred     = int(model.predict(X_scaled)[0])
    score    = float(model.decision_function(X_scaled)[0])

    is_anomaly = pred == -1

    return {
        "is_anomaly": is_anomaly,
        "score":      round(score, 4),
        "label":      "⚠️ Anomaly Detected" if is_anomaly else "✅ Normal",
        "risk_level": "High" if is_anomaly else "Low",
        "risk_color": "#e05c5c" if is_anomaly else "#4cd97b",
    }


# ── Get anomaly summary ───────────────────────────────────────
def get_anomaly_summary() -> dict:
    """Returns quick summary stats from the trained model's labeled df."""
    try:
        with open(os.path.join(MODELS_DIR, "iforest_df.pkl"), "rb") as f:
            df = pickle.load(f)
    except FileNotFoundError:
        return {"n_anomalies": 0, "anomaly_pct": 0.0, "top_states": [], "n_normal": 0}

    n   = int(df["Is_Anomaly"].sum())
    pct = round(n / len(df) * 100, 2)
    top = []
    if "Location_State" in df.columns:
        top = df[df["Is_Anomaly"]]["Location_State"].value_counts().head(5).index.tolist()

    return {
        "n_anomalies": n,
        "anomaly_pct": pct,
        "n_normal":    len(df) - n,
        "top_states":  top,
    }


# ── Get full anomaly dataframe ────────────────────────────────
def get_anomaly_df() -> pd.DataFrame:
    """Returns the full dataframe with Is_Anomaly and Anomaly_Score columns."""
    try:
        with open(os.path.join(MODELS_DIR, "iforest_df.pkl"), "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return pd.DataFrame()


# ── Load saved model ──────────────────────────────────────────
def load_isolation_forest():
    with open(os.path.join(MODELS_DIR, "isolation_forest_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "iforest_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "isolation_forest_model.pkl"))


# ── Cached model loader (loaded once per app process) ─────────
try:
    import streamlit as st_module
    @st_module.cache_resource(show_spinner=False)
    def load_models_cached():
        """Loads all pickle files once and keeps in memory."""
        import pickle, os as os_module
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        loaded_models = {}
        for _fname in os.listdir(models_dir):
            if _fname.endswith(".pkl"):
                try:
                    with open(os.path.join(models_dir, _fname), "rb") as _f:
                        loaded_models[_fname] = pickle.load(_f)
                except Exception:
                    pass
        return loaded_models
except Exception:
    def load_models_cached():
        return {}
