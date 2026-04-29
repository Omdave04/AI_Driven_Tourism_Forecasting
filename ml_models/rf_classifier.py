"""
ml_models/rf_classifier.py
===========================
Model 3: Random Forest Classifier — Crowd Level Prediction

What this model does:
    Given details about a place and visit timing, classifies the
    expected crowd into one of 4 levels based on SRS thresholds:

        Low     → < 138 visitors    (peaceful, easy to explore)
        Medium  → 138–309 visitors  (comfortable, some queues)
        High    → 309–814 visitors  (busy, plan ahead)
        Extreme → > 814 visitors    (very crowded, avoid if possible)

    This is the CORE model of the entire SRS —
    the Overcrowding Prediction Module.

Why Random Forest Classifier?
    Multi-class classification (4 classes). RF handles this naturally,
    gives probability scores per class (used for confidence indicators),
    and provides feature importance to show what drives crowd levels.

Input Features (9):
    Visitors_Count, Season_Num, Is_Weekend_Num,
    Avg_AQI, Avg_Rainfall_mm,
    Zone_Enc, Weather_Type_Enc, Accessibility_Enc, Place_Type_Enc

Target:
    Crowd_Level: 0=Low, 1=Medium, 2=High, 3=Extreme

Metrics:
    Accuracy %, F1 Score (weighted), Confusion Matrix,
    Precision / Recall / F1 per class

Used in app pages:
    - Admin Crowd Map         → Color coded Folium map by crowd level
    - Admin Risk Monitor      → Crowd risk assessment
    - Admin Demand Forecast   → Stacked bar crowd by season
    - User Crowd & Risk       → Crowd prediction + confusion matrix
    - User Trip Planner       → Crowd level per day in itinerary
    - User Travel Map         → Marker color by crowd level
    - User Search Packages    → Head to Head comparison
    - User Chatbot 1          → "Crowd is High today, try early morning"

Pickle files saved:
    models/rf_crowd_model.pkl
    models/rf_crowd_scaler.pkl
    models/crowd_label_map.pkl
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# ── Constants ─────────────────────────────────────────────────
# SRS-defined crowd thresholds
CROWD_LOW    = 138
CROWD_MEDIUM = 309
CROWD_HIGH   = 814

CROWD_LABEL_MAP = {0: "Low", 1: "Medium", 2: "High", 3: "Extreme"}
CROWD_COLORS    = {
    "Low":     "#4cd97b",
    "Medium":  "#fcd97d",
    "High":    "#e05c5c",
    "Extreme": "#a855f7"
}

# ── Feature list ──────────────────────────────────────────────
RF_CROWD_FEATURES = [
    "Visitors_Count", "Season_Num", "Is_Weekend_Num",
    "Avg_AQI", "Avg_Rainfall_mm",
    "Zone_Enc", "Weather_Type_Enc", "Accessibility_Enc", "Place_Type_Enc"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Build crowd labels from visitor counts ────────────────────
def make_crowd_labels(visitors: pd.Series) -> pd.Series:
    """
    Assigns crowd level (0-3) based on SRS thresholds.
    Low < 138, Medium 138-309, High 309-814, Extreme > 814
    """
    def assign(v):
        if v < CROWD_LOW:    return 0
        if v < CROWD_MEDIUM: return 1
        if v < CROWD_HIGH:   return 2
        return 3
    return visitors.apply(assign)


# ── Train ─────────────────────────────────────────────────────
def train_rf_crowd(df: pd.DataFrame) -> dict:
    """
    Trains Random Forest Classifier to predict crowd level (0/1/2/3).

    Key difference from regressors:
        - Predicts a CLASS not a number
        - Uses stratify=y in split (balanced class representation)
        - Uses class_weight="balanced" (handles any imbalance)
        - Evaluates with accuracy + classification report per class
        - Gives probability scores per class

    Args:
        df: Cleaned and encoded DataFrame from preprocessor

    Returns:
        dict with model, scaler, metrics, confusion matrix,
              classification report, y_test, y_pred
    """
    print("\n" + "─" * 60)
    print("   🎯 Model 3: RF Classifier — Crowd Level Prediction")
    print("─" * 60)

    # Validate features
    missing = [f for f in RF_CROWD_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    # Build crowd labels from visitor counts using SRS thresholds
    if "Visitors_Count" in df.columns:
        df["Crowd_Level_SRS"] = make_crowd_labels(df["Visitors_Count"])
    else:
        df["Crowd_Level_SRS"] = 1  # fallback to Medium

    X = df[RF_CROWD_FEATURES].fillna(0)
    y = df["Crowd_Level_SRS"].astype(int)

    print(f"   Features : {len(RF_CROWD_FEATURES)}")
    print(f"   Samples  : {len(X):,}")
    print(f"   Classes  : 0=Low, 1=Medium, 2=High, 3=Extreme")
    print(f"   Class distribution:")
    for cls, label in CROWD_LABEL_MAP.items():
        count = (y == cls).sum()
        pct   = count / len(y) * 100
        print(f"      {label:8s}: {count:,} ({pct:.1f}%)")

    # Stratified split — ensures each class proportionally represented
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train — class_weight="balanced" gives equal attention to all 4 classes
    print("   🏋️  Training (300 trees, balanced classes)...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred     = model.predict(X_test_sc)
    y_proba    = model.predict_proba(X_test_sc)
    accuracy   = float(accuracy_score(y_test, y_pred))
    f1         = float(f1_score(y_test, y_pred, average="weighted"))
    cm         = confusion_matrix(y_test, y_pred)

    present_labels = sorted(y.unique().tolist())
    present_names  = [CROWD_LABEL_MAP[i] for i in present_labels]

    report = classification_report(
        y_test, y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0
    )

    print(f"   📊 Accuracy={accuracy*100:.2f}%  F1={f1:.4f}")
    print(f"   📋 Classification Report:")
    report_str = classification_report(
        y_test, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0
    )
    for line in report_str.split("\n"):
        print(f"      {line}")

    # Feature importance
    importance = dict(zip(RF_CROWD_FEATURES, model.feature_importances_))
    top5 = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
    print("   🔑 Top 5 features:")
    for feat, imp in top5:
        print(f"      {feat:25s} {imp:.4f}  {'█' * int(imp * 40)}")

    # Sample predictions with confidence
    print("   🔍 Sample predictions vs actual:")
    for i in range(min(3, len(y_test))):
        pred_label   = CROWD_LABEL_MAP[int(y_pred[i])]
        actual_label = CROWD_LABEL_MAP[int(list(y_test)[i])]
        confidence   = max(y_proba[i]) * 100
        print(f"      Pred: {pred_label:8s} ({confidence:.1f}% conf)  |  Actual: {actual_label}")

    # Save
    print("   💾 Saving...")
    save_model(model,           "rf_crowd_model.pkl")
    save_model(scaler,          "rf_crowd_scaler.pkl")
    save_model(CROWD_LABEL_MAP, "crowd_label_map.pkl")

    return {
        "model":      model,
        "scaler":     scaler,
        "accuracy":   accuracy,
        "f1":         f1,
        "cm":         cm,
        "report":     report,
        "y_test":     np.array(y_test),
        "y_pred":     y_pred,
        "importance": importance,
        "features":   RF_CROWD_FEATURES,
        "labels":     present_names,
        "label_map":  CROWD_LABEL_MAP,
    }


# ── Predict crowd level ───────────────────────────────────────
def predict_crowd_level(input_dict: dict) -> str:
    """
    Predicts crowd level for a single destination/date.

    Returns:
        str: "Low", "Medium", "High", or "Extreme"
    """
    try:
        with open(os.path.join(MODELS_DIR, "rf_crowd_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "rf_crowd_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return "Medium"

    row  = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in RF_CROWD_FEATURES}])
    pred = int(model.predict(scaler.transform(row))[0])
    return CROWD_LABEL_MAP.get(pred, "Medium")


# ── Predict crowd probabilities ───────────────────────────────
def predict_crowd_proba(input_dict: dict) -> dict:
    """
    Returns probability of each crowd level.

    Returns:
        dict: {"Low": 0.xx, "Medium": 0.xx, "High": 0.xx, "Extreme": 0.xx}
    """
    try:
        with open(os.path.join(MODELS_DIR, "rf_crowd_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "rf_crowd_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return {"Low": 0.25, "Medium": 0.25, "High": 0.25, "Extreme": 0.25}

    row    = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in RF_CROWD_FEATURES}])
    proba  = model.predict_proba(scaler.transform(row))[0]
    result = {}
    for i, cls in enumerate(model.classes_):
        label = CROWD_LABEL_MAP.get(int(cls), str(cls))
        result[label] = float(proba[i])
    return result


# ── Load saved model ──────────────────────────────────────────
def load_rf_crowd():
    with open(os.path.join(MODELS_DIR, "rf_crowd_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "rf_crowd_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "rf_crowd_model.pkl"))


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
