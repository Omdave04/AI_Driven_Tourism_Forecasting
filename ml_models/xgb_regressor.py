"""
ml_models/xgb_regressor.py
===========================
Model 2: XGBoost Regressor — Revenue Prediction

What this model does:
    Given a destination's details and visitor count, it predicts
    how much revenue (in ₹) that destination will generate.

Why XGBoost?
    Revenue prediction requires capturing complex relationships between
    ticket prices, visitor volumes, hotel costs and ratings. XGBoost
    builds trees sequentially — each tree corrects errors of the previous.
    This boosting strategy typically outperforms Random Forest on
    structured tabular data with revenue targets.

    Falls back to GradientBoostingRegressor if xgboost not installed.

Input Features (9):
    Visitors_Count, Ticket_Price, Google_Rating, Review_Count_Lakhs,
    Avg_Hotel_Price, Visit_Duration_Hours,
    Place_Type_Enc, Season_Num, Location_State_Enc

Target:
    Revenue (₹) — continuous value (₹0 to ₹6,564,910 in dataset)

Metrics:
    R² Score, MAE (₹), RMSE (₹)

Used in app pages:
    - Admin Overview          → "Predicted revenue this month" KPI
    - Admin Booking Analytics → Actual vs Predicted Revenue scatter
    - Admin Booking Analytics → Treemap (Revenue by Zone → State → Place Type)
    - Admin Booking Analytics → Bubble chart (Revenue vs Visitors vs Rating)
    - Admin Booking Analytics → Feature importance bar chart

Pickle files saved:
    models/xgb_revenue_model.pkl
    models/xgb_revenue_scaler.pkl
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# XGBoost with GradientBoosting fallback
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor
    XGB_AVAILABLE = False

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# ── Feature list ──────────────────────────────────────────────
XGB_REVENUE_FEATURES = [
    "Visitors_Count", "Ticket_Price", "Google_Rating",
    "Review_Count_Lakhs", "Avg_Hotel_Price", "Visit_Duration_Hours",
    "Place_Type_Enc", "Season_Num", "Location_State_Enc"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Train ─────────────────────────────────────────────────────
def train_xgb_revenue(df: pd.DataFrame) -> dict:
    """
    Trains XGBoost Regressor to predict revenue.

    Steps:
        1. Select 9 input features
        2. Remove ₹0 revenue rows (free entry places skew the model)
        3. 80/20 train-test split
        4. StandardScaler fit on train set
        5. Train XGBRegressor (300 trees, lr=0.05, max_depth=6)
        6. Clip negative predictions to 0
        7. Evaluate: R², MAE, RMSE
        8. Save model + scaler to models/ folder

    Args:
        df: Cleaned and encoded DataFrame from preprocessor

    Returns:
        dict with model, scaler, metrics, feature list, y_test, y_pred
    """
    engine = "XGBoost" if XGB_AVAILABLE else "GradientBoosting (XGBoost fallback)"
    print("\n" + "─" * 60)
    print(f"   ⚡ Model 2: {engine} — Revenue Prediction")
    print("─" * 60)

    # Validate features
    missing = [f for f in XGB_REVENUE_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    X = df[XGB_REVENUE_FEATURES].fillna(0)
    y = df["Revenue"].fillna(0)

    # Remove ₹0 revenue rows — they represent free-entry places
    # including them would teach the model that all features → ₹0
    nonzero = y > 0
    X = X[nonzero]
    y = y[nonzero]

    print(f"   Features  : {len(XGB_REVENUE_FEATURES)}")
    print(f"   Samples   : {len(X):,} (after removing ₹0 revenue rows)")
    print(f"   Revenue range: ₹{int(y.min()):,} – ₹{int(y.max()):,}")

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train
    print("   🏋️  Training (300 trees, lr=0.05, max_depth=6)...")
    if XGB_AVAILABLE:
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
            n_jobs=-1
        )
        model.fit(
            X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)],
            verbose=False
        )
    else:
        model = XGBRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )
        model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred = model.predict(X_test_sc)
    y_pred = np.maximum(y_pred, 0)  # clip negative predictions

    mae  = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))

    print(f"   📊 R²={r2:.4f}  MAE=₹{mae:,.0f}  RMSE=₹{rmse:,.0f}")

    # Feature importance
    importance = dict(zip(XGB_REVENUE_FEATURES, model.feature_importances_))
    top5 = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
    print("   🔑 Top 5 features:")
    for feat, imp in top5:
        print(f"      {feat:25s} {imp:.4f}  {'█' * int(imp * 40)}")

    # Sample predictions
    print("   🔍 Sample predictions vs actual:")
    for i in range(min(3, len(y_test))):
        print(f"      Pred: ₹{y_pred[i]:,.0f}  |  Actual: ₹{list(y_test)[i]:,.0f}")

    # Save
    print("   💾 Saving...")
    save_model(model,  "xgb_revenue_model.pkl")
    save_model(scaler, "xgb_revenue_scaler.pkl")

    return {
        "model":         model,
        "scaler":        scaler,
        "r2":            r2,
        "mae":           mae,
        "rmse":          rmse,
        "y_test":        np.array(y_test),
        "y_pred":        y_pred,
        "importance":    importance,
        "features":      XGB_REVENUE_FEATURES,
        "xgb_available": XGB_AVAILABLE,
    }


# ── Predict single record ─────────────────────────────────────
def predict_revenue(input_dict: dict) -> float:
    """
    Predicts revenue for a single destination record.

    Args:
        input_dict: dict with feature values

    Returns:
        Predicted revenue in ₹ (always >= 0)
    """
    try:
        with open(os.path.join(MODELS_DIR, "xgb_revenue_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "xgb_revenue_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return 0.0

    row = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in XGB_REVENUE_FEATURES}])
    val = float(model.predict(scaler.transform(row))[0])
    return max(0.0, val)


# ── Load saved model ──────────────────────────────────────────
def load_xgb_revenue():
    with open(os.path.join(MODELS_DIR, "xgb_revenue_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "xgb_revenue_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "xgb_revenue_model.pkl"))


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
