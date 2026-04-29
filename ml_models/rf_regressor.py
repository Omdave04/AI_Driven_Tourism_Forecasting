"""
ml_models/rf_regressor.py
==========================
Model 1: Random Forest Regressor — Visitor Count Prediction

What this model does:
    Given information about a destination (season, weather, place type, etc.)
    it predicts how many visitors that place will receive on a given day.

Why Random Forest?
    Our tourism dataset has many categorical + numerical features with
    non-linear relationships. Random Forest handles this naturally.
    It builds 200 decision trees and averages their predictions —
    this reduces overfitting and gives stable, reliable results.

Input Features (18):
    Season_Num, Month_Num, Day_Num, Is_Weekend_Num, Place_Age,
    Ticket_Price, Google_Rating, Avg_Hotel_Price, Avg_Temperature,
    Avg_AQI, Avg_Rainfall_mm, Place_Type_Enc, Zone_Enc,
    Weather_Type_Enc, Accessibility_Enc, Tourist_Type_Enc,
    Airport_Num, Railway_Num

Target:
    Visitors_Count (continuous — ranges from 8 to 4237 in dataset)

Metrics:
    R² Score (higher = better, max = 1.0)
    MAE      (lower = better, average visitor prediction error)

Used in app pages:
    - Admin Overview          → "Predicted visitors this month" KPI
    - Admin Demand Forecast   → 12-month actual vs predicted line chart
    - Admin Demand Forecast   → Feature importance bar chart
    - Admin Demand Forecast   → Residuals histogram
    - User Home               → Best months to travel chart
    - User Trip Planner       → Predicted visitors per day in itinerary
    - User Chatbot 1          → Visitor forecast in chatbot response

Pickle files saved:
    models/rf_visitor_model.pkl
    models/rf_visitor_scaler.pkl
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)


# ── Feature list ──────────────────────────────────────────────
RF_VISITOR_FEATURES = [
    "Season_Num", "Month_Num", "Day_Num", "Is_Weekend_Num", "Place_Age",
    "Ticket_Price", "Google_Rating", "Avg_Hotel_Price", "Avg_Temperature",
    "Avg_AQI", "Avg_Rainfall_mm", "Place_Type_Enc", "Zone_Enc",
    "Weather_Type_Enc", "Accessibility_Enc", "Tourist_Type_Enc",
    "Airport_Num", "Railway_Num"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Train ─────────────────────────────────────────────────────
def train_rf_visitor(df: pd.DataFrame) -> dict:
    """
    Trains Random Forest Regressor on visitor count.

    Steps:
        1. Select 18 input features
        2. 80/20 train-test split
        3. StandardScaler fit on train set
        4. Train RandomForestRegressor (200 trees, max_depth=15)
        5. Evaluate: R², MAE, RMSE
        6. Save model + scaler to models/ folder

    Args:
        df: Cleaned and encoded DataFrame from preprocessor

    Returns:
        dict with model, scaler, metrics, feature list, y_test, y_pred
    """
    print("\n" + "─" * 60)
    print("   🌲 Model 1: Random Forest Regressor — Visitor Prediction")
    print("─" * 60)

    # Validate features exist
    missing = [f for f in RF_VISITOR_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    X = df[RF_VISITOR_FEATURES].fillna(0)
    y = df["Visitors_Count"].fillna(df["Visitors_Count"].median())

    print(f"   Features : {len(RF_VISITOR_FEATURES)}")
    print(f"   Samples  : {len(X):,}")
    print(f"   Target range: {int(y.min())} – {int(y.max())} visitors")

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train
    print("   🏋️  Training (200 trees, max_depth=15)...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred = model.predict(X_test_sc)
    mae  = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))

    print(f"   📊 R²={r2:.4f}  MAE={mae:.1f} visitors  RMSE={rmse:.1f}")

    # Feature importance
    importance = dict(zip(RF_VISITOR_FEATURES, model.feature_importances_))
    top5 = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
    print("   🔑 Top 5 features:")
    for feat, imp in top5:
        print(f"      {feat:25s} {imp:.4f}  {'█' * int(imp * 40)}")

    # Sample predictions
    print("   🔍 Sample predictions vs actual:")
    for i in range(min(3, len(y_test))):
        print(f"      Pred: {y_pred[i]:.0f}  |  Actual: {list(y_test)[i]:.0f}")

    # Save
    print("   💾 Saving...")
    save_model(model,  "rf_visitor_model.pkl")
    save_model(scaler, "rf_visitor_scaler.pkl")

    return {
        "model":      model,
        "scaler":     scaler,
        "r2":         r2,
        "mae":        mae,
        "rmse":       rmse,
        "y_test":     np.array(y_test),
        "y_pred":     y_pred,
        "importance": importance,
        "features":   RF_VISITOR_FEATURES,
    }


# ── Predict single record ─────────────────────────────────────
def predict_visitors(input_dict: dict) -> float:
    """
    Predicts visitor count for a single destination/date combination.

    Args:
        input_dict: dict with feature values, e.g.:
            {"Season_Num": 0, "Month_Num": 12, "Ticket_Price": 50, ...}

    Returns:
        Predicted visitor count as float
    """
    try:
        with open(os.path.join(MODELS_DIR, "rf_visitor_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "rf_visitor_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return 200.0  # fallback

    row = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in RF_VISITOR_FEATURES}])
    return float(model.predict(scaler.transform(row))[0])


# ── Predict with crowd label ──────────────────────────────────
def predict_visitors_with_crowd(input_dict: dict) -> dict:
    """
    Predicts visitor count AND classifies crowd level from that count.

    Returns:
        dict: {predicted_visitors, crowd_label, crowd_color}
    """
    visitors = predict_visitors(input_dict)

    # SRS thresholds
    if visitors < 138:
        label, color = "Low",     "#4cd97b"
    elif visitors < 309:
        label, color = "Medium",  "#fcd97d"
    elif visitors < 814:
        label, color = "High",    "#e05c5c"
    else:
        label, color = "Extreme", "#a855f7"

    return {
        "predicted_visitors": round(visitors),
        "crowd_label":        label,
        "crowd_color":        color,
    }


# ── Load saved model ──────────────────────────────────────────
def load_rf_visitor():
    """Loads the saved RF visitor model and scaler."""
    with open(os.path.join(MODELS_DIR, "rf_visitor_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "rf_visitor_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "rf_visitor_model.pkl"))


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
