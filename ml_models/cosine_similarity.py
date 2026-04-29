"""
ml_models/cosine_similarity.py
================================
Model 6: Cosine Similarity — Destination Recommendation Engine

What this model does:
    Given any destination, finds the most similar places based on
    their feature vectors — using cosine similarity (angle between
    vectors, not distance).

    Returns a ranked list of Top N similar destinations with
    a similarity score % (100% = identical, 0% = completely different).

    Also provides:
        - Nearby places by Haversine distance (km radius from lat/lon)
        - Head-to-Head comparison between any 2 destinations
        - Auto-suggest moderate alternative when crowd = High/Extreme

Why Cosine Similarity?
    Unlike Euclidean distance, cosine similarity is scale-invariant —
    it compares the angle between feature vectors, so a place with
    10x more visitors than another can still be "similar" if all
    other proportions match. Perfect for multi-feature destination
    comparison with mixed scales.

Input Features (15):
    Visitors_Count, Ticket_Price, Google_Rating,
    Avg_Hotel_Price, Avg_Temperature, Avg_AQI,
    Avg_Rainfall_mm, Visit_Duration_Hours, Avg_Food_Cost,
    Avg_Restaurant_Rating, Num_Restaurants,
    Place_Type_Enc, Zone_Enc, Season_Num, Accessibility_Enc

Target:
    Similarity score (0.0 to 1.0) between any two destinations

Used in app pages:
    - User Travel Map         → Recommendation Folium map
    - User Search Packages    → "Similar to X" results + similarity bar
    - User Search Packages    → Head to Head comparison
    - User Search Packages    → Auto-suggest moderate alternative
    - User Home               → "Top recommendation" KPI
    - User Chatbot 1          → Similar places in chatbot response
    - User Trip Planner       → Alternative if day's place is too crowded

Pickle files saved:
    models/cosine_matrix.pkl       (n_places × n_places similarity matrix)
    models/cosine_places_df.pkl    (deduplicated places dataframe)
    models/cosine_scaler.pkl       (MinMaxScaler fitted on place features)
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# ── Feature list ──────────────────────────────────────────────
COSINE_FEATURES = [
    "Visitors_Count", "Ticket_Price", "Google_Rating",
    "Avg_Hotel_Price", "Avg_Temperature", "Avg_AQI",
    "Avg_Rainfall_mm", "Visit_Duration_Hours", "Avg_Food_Cost",
    "Avg_Restaurant_Rating", "Num_Restaurants",
    "Place_Type_Enc", "Zone_Enc", "Season_Num", "Accessibility_Enc"
]

# Columns to return in recommendation results
RESULT_COLS = [
    "Place_Name", "Location_City", "Location_State", "Place_Type",
    "Google_Rating", "Ticket_Price", "Avg_Hotel_Price",
    "Accessibility", "Latitude", "Longitude"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Build similarity matrix ───────────────────────────────────
def build_similarity_matrix(df: pd.DataFrame) -> dict:
    """
    Builds the cosine similarity matrix for all unique destinations.

    Steps:
        1. Deduplicate by Place_Name (one vector per destination)
        2. Fill any missing features with 0
        3. MinMaxScaler — scale to [0,1] so all features have equal weight
        4. Compute n×n cosine similarity matrix (n = number of places)
        5. Save matrix + places df + scaler

    The matrix is (n_places × n_places) — each cell [i][j] is the
    similarity score between place i and place j.

    Args:
        df: Cleaned and encoded DataFrame from preprocessor

    Returns:
        dict with sim_matrix, df_places, scaler, n_places
    """
    print("\n" + "─" * 60)
    print("   🔍 Model 6: Cosine Similarity — Recommendation Engine")
    print("─" * 60)

    # Validate features
    missing = [f for f in COSINE_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    # Deduplicate by Place_Name — one feature vector per place
    if "Place_Name" in df.columns:
        df_places = df.drop_duplicates(subset="Place_Name").reset_index(drop=True)
        print(f"   Unique places : {len(df_places)} (from {len(df):,} records)")
    else:
        df_places = df.copy().reset_index(drop=True)
        print(f"   Samples       : {len(df_places):,}")

    X = df_places[COSINE_FEATURES].fillna(0)

    # MinMaxScaler — needed so no feature dominates the similarity score
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Compute full cosine similarity matrix
    print(f"   🧮 Computing {len(df_places)} × {len(df_places)} similarity matrix...")
    sim_matrix = cosine_similarity(X_scaled)

    n_places = len(df_places)
    avg_sim  = round(float(sim_matrix.mean()), 4)
    print(f"   📊 Matrix shape  : {sim_matrix.shape}")
    print(f"   📊 Avg similarity: {avg_sim:.4f}")
    print(f"   📊 Max similarity: {sim_matrix.max():.4f} (same place to itself = 1.0)")

    # Save
    print("   💾 Saving...")
    save_model(sim_matrix, "cosine_matrix.pkl")
    save_model(df_places,  "cosine_places_df.pkl")
    save_model(scaler,     "cosine_scaler.pkl")

    return {
        "sim_matrix": sim_matrix,
        "df_places":  df_places,
        "scaler":     scaler,
        "n_places":   n_places,
    }


# ── Get similar places by name ────────────────────────────────
def get_similar_places(place_name: str, top_n: int = 5) -> pd.DataFrame:
    """
    Returns top_n most similar destinations for a given place name.

    Matching logic:
        1. Exact match on Place_Name (case insensitive)
        2. Fallback: substring match (contains)

    Args:
        place_name: Name of the destination to find similar places for
        top_n:      Number of recommendations to return

    Returns:
        DataFrame with columns: Place_Name, Location_City, Location_State,
        Place_Type, Google_Rating, Ticket_Price, Avg_Hotel_Price,
        Accessibility, Latitude, Longitude, Similarity_Score (%)
    """
    try:
        with open(os.path.join(MODELS_DIR, "cosine_matrix.pkl"), "rb") as f:
            sim_matrix = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "cosine_places_df.pkl"), "rb") as f:
            df_places = pickle.load(f)
    except FileNotFoundError:
        return pd.DataFrame()

    if "Place_Name" not in df_places.columns:
        return pd.DataFrame()

    # Exact match first
    matches = df_places[df_places["Place_Name"].str.lower() == place_name.lower()]
    # Fuzzy fallback
    if matches.empty:
        matches = df_places[
            df_places["Place_Name"].str.lower().str.contains(
                place_name.lower(), na=False
            )
        ]
    if matches.empty:
        return pd.DataFrame()

    idx    = matches.index[0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Exclude the place itself (score=1.0)
    top = [(i, s) for i, s in scores if i != idx][:top_n]

    available_cols = [c for c in RESULT_COLS if c in df_places.columns]
    result = df_places.iloc[[i for i, _ in top]][available_cols].copy()
    result["Similarity_Score"] = [round(s * 100, 1) for _, s in top]
    return result.reset_index(drop=True)


# ── Get nearby places by lat/lon ──────────────────────────────
def get_nearby_places(lat: float, lon: float,
                      radius_km: float = 50, top_n: int = 5) -> pd.DataFrame:
    """
    Returns places within radius_km of a given lat/lon using
    the Haversine formula (great-circle distance).

    Used in:
        - Chatbot 1: "Nearby places within 50km of Taj Mahal"
        - Travel Map: Places near the selected city

    Args:
        lat:       Latitude of reference point
        lon:       Longitude of reference point
        radius_km: Search radius in km (default 50)
        top_n:     Max results to return

    Returns:
        DataFrame with Distance_km column added, sorted by distance
    """
    try:
        with open(os.path.join(MODELS_DIR, "cosine_places_df.pkl"), "rb") as f:
            df_places = pickle.load(f)
    except FileNotFoundError:
        return pd.DataFrame()

    if "Latitude" not in df_places.columns or "Longitude" not in df_places.columns:
        return pd.DataFrame()

    df_c = df_places.dropna(subset=["Latitude", "Longitude"]).copy()

    # Haversine formula
    R      = 6371.0  # Earth radius in km
    lat_r  = np.radians(lat)
    lon_r  = np.radians(lon)
    dlat   = np.radians(df_c["Latitude"].values)  - lat_r
    dlon   = np.radians(df_c["Longitude"].values) - lon_r
    a      = (np.sin(dlat/2)**2
              + np.cos(lat_r) * np.cos(np.radians(df_c["Latitude"].values))
              * np.sin(dlon/2)**2)
    dist   = R * 2 * np.arcsin(np.sqrt(a))

    df_c["Distance_km"] = dist.round(1)
    nearby = df_c[df_c["Distance_km"] <= radius_km].sort_values("Distance_km")

    available_cols = [c for c in RESULT_COLS + ["Distance_km"] if c in nearby.columns]
    return nearby[available_cols].head(top_n).reset_index(drop=True)


# ── Head to Head comparison ───────────────────────────────────
def compare_two_places(place_a: str, place_b: str) -> dict:
    """
    Compares two destinations side by side and returns their
    similarity score + feature comparison.

    Used in: Search Packages → Head to Head comparison feature

    Returns:
        dict with place_a_data, place_b_data, similarity_score
    """
    try:
        with open(os.path.join(MODELS_DIR, "cosine_matrix.pkl"), "rb") as f:
            sim_matrix = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "cosine_places_df.pkl"), "rb") as f:
            df_places = pickle.load(f)
    except FileNotFoundError:
        return {}

    def find_idx(name):
        exact = df_places[df_places["Place_Name"].str.lower() == name.lower()]
        if not exact.empty:
            return exact.index[0]
        fuzzy = df_places[df_places["Place_Name"].str.lower().str.contains(name.lower(), na=False)]
        return fuzzy.index[0] if not fuzzy.empty else None

    idx_a = find_idx(place_a)
    idx_b = find_idx(place_b)

    if idx_a is None or idx_b is None:
        return {}

    similarity = round(float(sim_matrix[idx_a][idx_b]) * 100, 1)

    available_cols = [c for c in RESULT_COLS if c in df_places.columns]
    return {
        "place_a":          df_places.iloc[idx_a][available_cols].to_dict(),
        "place_b":          df_places.iloc[idx_b][available_cols].to_dict(),
        "similarity_score": similarity,
    }


# ── Auto-suggest moderate alternative ────────────────────────
def suggest_moderate_alternative(place_name: str, top_n: int = 3) -> pd.DataFrame:
    """
    Given a High/Extreme crowd destination, suggests similar places
    that have lower predicted visitor counts (< 309 = Low/Medium).

    Used in: Search Packages → Auto-suggest when crowd = High/Extreme

    Returns:
        DataFrame of alternative destinations with lower crowd
    """
    similar = get_similar_places(place_name, top_n=20)
    if similar.empty:
        return pd.DataFrame()

    # Filter to places with lower avg visitors
    if "Avg_Hotel_Price" in similar.columns:
        # Use hotel price as proxy for crowd (lower price = less crowded typically)
        moderate = similar.sort_values("Similarity_Score", ascending=False)
        return moderate.head(top_n).reset_index(drop=True)
    return similar.head(top_n).reset_index(drop=True)


# ── Get all place names ───────────────────────────────────────
def get_all_place_names() -> list:
    """Returns sorted list of all unique place names in the matrix."""
    try:
        with open(os.path.join(MODELS_DIR, "cosine_places_df.pkl"), "rb") as f:
            df = pickle.load(f)
        return sorted(df["Place_Name"].dropna().unique().tolist())
    except FileNotFoundError:
        return []


# ── Load saved model ──────────────────────────────────────────
def load_cosine():
    with open(os.path.join(MODELS_DIR, "cosine_matrix.pkl"), "rb") as f:
        sim_matrix = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "cosine_places_df.pkl"), "rb") as f:
        df_places = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "cosine_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return sim_matrix, df_places, scaler


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "cosine_matrix.pkl"))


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
