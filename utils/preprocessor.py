"""
utils/preprocessor.py
Foundation preprocessor for all ML models in AI Turium.
Loads travel_data_final.csv, cleans, engineers features, encodes, scales.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ─── CSV Loader ───────────────────────────────────────────────────────────────

CSV_PATHS = [
    "travel_data_final_v2.csv",
    "travel_data_final.csv",
    os.path.join(os.path.dirname(__file__), "..", "travel_data_final_v2.csv"),
    os.path.join(os.path.dirname(__file__), "..", "travel_data_final.csv"),
]

def load_data() -> pd.DataFrame:
    for path in CSV_PATHS:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"[preprocessor] Loaded {len(df)} rows from {path}")
            return df
    raise FileNotFoundError("travel_data_final CSV not found. Check CSV_PATHS in preprocessor.py")


# ─── Feature Engineering ──────────────────────────────────────────────────────

SEASON_MAP = {"Winter": 0, "Spring": 1, "Summer": 2, "Monsoon": 3, "Autumn": 4, "Fall": 4}
DAY_MAP    = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
              "Friday": 4, "Saturday": 5, "Sunday": 6}
MONTH_MAP  = {"January": 1, "February": 2, "March": 3, "April": 4,
              "May": 5, "June": 6, "July": 7, "August": 8,
              "September": 9, "October": 10, "November": 11, "December": 12}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Season numeric
    df["Season_Num"] = df["Season"].map(SEASON_MAP).fillna(2)

    # Day numeric
    df["Day_Num"] = df["Day_of_Week"].map(DAY_MAP).fillna(0)

    # Month numeric
    if "Month" in df.columns:
        df["Month_Num"] = df["Month"].map(MONTH_MAP).fillna(df["Month"] if df["Month"].dtype in [int, float] else 1)
        if df["Month_Num"].isna().any():
            df["Month_Num"] = pd.to_numeric(df["Month"], errors="coerce").fillna(1)
    else:
        df["Month_Num"] = 1

    # Place age
    current_year = 2025
    if "Establishment_Year" in df.columns:
        df["Place_Age"] = current_year - pd.to_numeric(df["Establishment_Year"], errors="coerce").fillna(1990)
    else:
        df["Place_Age"] = 30

    # Weekend binary
    if "Is_Weekend" in df.columns:
        df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes": 1, "No": 0, True: 1, False: 0}).fillna(0)
    else:
        df["Is_Weekend_Num"] = 0

    # Crowd level from Visitors_Count
    if "Visitors_Count" in df.columns:
        df["Visitors_Count"] = pd.to_numeric(df["Visitors_Count"], errors="coerce").fillna(df["Visitors_Count"].median() if "Visitors_Count" in df else 500)
        q33 = df["Visitors_Count"].quantile(0.33)
        q66 = df["Visitors_Count"].quantile(0.66)
        df["Crowd_Level"] = pd.cut(
            df["Visitors_Count"],
            bins=[-np.inf, q33, q66, np.inf],
            labels=[0, 1, 2]
        ).astype(float).fillna(1)

    # Numeric coercions
    for col in ["Ticket_Price", "Revenue", "Google_Rating", "Review_Count_Lakhs",
                "Avg_Hotel_Price", "Avg_Temperature", "Avg_Food_Cost",
                "Avg_Restaurant_Rating", "Num_Restaurants", "Avg_AQI", "Avg_Rainfall_mm",
                "Visit_Duration_Hours", "Latitude", "Longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill numeric NaNs with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df


# ─── Encoders ─────────────────────────────────────────────────────────────────

CAT_COLS = ["Place_Type", "Location_State", "Zone", "Weather_Type",
            "Tourist_Type", "Accessibility", "Significance", "Top_Cuisine"]

def encode_categorical(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns. Returns (encoded_df, encoders_dict)."""
    df = df.copy()
    encoders = {}
    for col in CAT_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col + "_Enc"] = le.fit_transform(df[col].astype(str).fillna("Unknown"))
            encoders[col] = le
    return df, encoders


# ─── Feature Sets ─────────────────────────────────────────────────────────────

REGRESSION_FEATURES = [
    "Season_Num", "Day_Num", "Month_Num", "Is_Weekend_Num", "Place_Age",
    "Ticket_Price", "Google_Rating", "Review_Count_Lakhs",
    "Avg_Hotel_Price", "Avg_Temperature", "Avg_AQI", "Avg_Rainfall_mm",
    "Visit_Duration_Hours", "Place_Type_Enc", "Location_State_Enc",
    "Zone_Enc", "Weather_Type_Enc", "Tourist_Type_Enc", "Accessibility_Enc"
]

CLASSIFICATION_FEATURES = REGRESSION_FEATURES  # same features, target = Crowd_Level

CLUSTERING_FEATURES = [
    "Visitors_Count", "Ticket_Price", "Google_Rating", "Avg_Hotel_Price",
    "Avg_Temperature", "Avg_AQI", "Avg_Rainfall_mm", "Visit_Duration_Hours",
    "Review_Count_Lakhs", "Avg_Food_Cost", "Num_Restaurants", "Avg_Restaurant_Rating"
]

ANOMALY_FEATURES = [
    "Visitors_Count", "Revenue", "Ticket_Price", "Avg_AQI",
    "Avg_Rainfall_mm", "Avg_Temperature", "Google_Rating"
]


def get_feature_matrix(df: pd.DataFrame, feature_list: list) -> pd.DataFrame:
    """Return only available features from feature_list, filled with 0 if missing."""
    available = [f for f in feature_list if f in df.columns]
    missing   = [f for f in feature_list if f not in df.columns]
    if missing:
        print(f"[preprocessor] Warning: missing features filled with 0: {missing}")
        for f in missing:
            df[f] = 0
    return df[feature_list].fillna(0)


# ─── Scaler ───────────────────────────────────────────────────────────────────

def get_scaler(X: pd.DataFrame, scaler_type: str = "standard") -> tuple:
    """Fit and return (scaler, X_scaled)."""
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return scaler, X_scaled


# ─── Full Pipeline ────────────────────────────────────────────────────────────

def full_pipeline(scaler_type: str = "standard") -> tuple:
    """
    One-call pipeline used by every ML model.
    Returns: (df_clean, df_encoded, encoders, X_regression, X_classification,
              X_clustering, X_anomaly, scaler, y_visitors, y_revenue, y_crowd)
    """
    df = load_data()
    df = engineer_features(df)
    df, encoders = encode_categorical(df)

    X_reg   = get_feature_matrix(df, REGRESSION_FEATURES)
    X_clf   = get_feature_matrix(df, CLASSIFICATION_FEATURES)
    X_clust = get_feature_matrix(df, CLUSTERING_FEATURES)
    X_anom  = get_feature_matrix(df, ANOMALY_FEATURES)

    scaler, _ = get_scaler(X_reg, scaler_type)

    y_visitors = df["Visitors_Count"].fillna(0)
    y_revenue  = df["Revenue"].fillna(0)
    y_crowd    = df["Crowd_Level"].fillna(1)

    return df, df, encoders, X_reg, X_clf, X_clust, X_anom, scaler, y_visitors, y_revenue, y_crowd
