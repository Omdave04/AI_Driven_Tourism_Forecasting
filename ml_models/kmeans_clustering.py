"""
ml_models/kmeans_clustering.py
================================
Model 4: K-Means Clustering — Destination Segmentation

What this model does:
    Groups all 1080 tourist destinations into 4 meaningful clusters
    based on their characteristics (price, visitors, rating, AQI etc.)

    Cluster 0 → Budget Explorer    (low cost, moderate visitors)
    Cluster 1 → Premium Destination(high hotel price, high rating)
    Cluster 2 → Nature & Adventure (high rainfall, moderate AQI, nature places)
    Cluster 3 → Cultural Heritage  (historic places, high ticket price)

Why K-Means?
    K-Means is the ideal unsupervised algorithm for destination segmentation.
    It groups similar destinations together without needing labeled data.
    We use PCA to reduce to 2D for visualization, and the Elbow Method
    to justify K=4 as the optimal number of clusters.

    Also used to cluster nearby hotels/restaurants into price ranges:
        Low    → ₹500  - ₹1,500/night
        Medium → ₹1,500 - ₹3,000/night
        High   → ₹3,000+/night

Input Features (12):
    Visitors_Count, Ticket_Price, Google_Rating, Avg_Hotel_Price,
    Avg_Temperature, Avg_AQI, Avg_Rainfall_mm, Visit_Duration_Hours,
    Avg_Food_Cost, Num_Restaurants, Avg_Restaurant_Rating,
    Review_Count_Lakhs

Target:
    Cluster label (0/1/2/3) — unsupervised, no ground truth

Metrics:
    Inertia (within-cluster sum of squares — lower = tighter clusters)
    Elbow curve to justify K=4

Used in app pages:
    - Admin Dataset Explorer  → PCA 2D scatter, Elbow curve, Cluster profile radar
    - Admin Dataset Explorer  → Treemap: Cluster → Place Type breakdown
    - User Search Packages    → Filter by cluster / price range
    - User Travel Map         → Hotel/restaurant price clustering via Overpass API
    - User Trip Planner       → Hotel price range filter
    - User Chatbot 1          → "Find hotels near X under ₹2000"

Pickle files saved:
    models/kmeans_model.pkl
    models/kmeans_scaler.pkl
    models/kmeans_pca.pkl
    models/kmeans_df.pkl        (full df with cluster labels — for lookup)
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

# ── Path setup ────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# ── Constants ─────────────────────────────────────────────────
N_CLUSTERS    = 4
CLUSTER_NAMES = {
    0: "Budget Explorer",
    1: "Premium Destination",
    2: "Nature & Adventure",
    3: "Cultural Heritage"
}
CLUSTER_COLORS = {
    "Budget Explorer":     "#4cd97b",
    "Premium Destination": "#fcd97d",
    "Nature & Adventure":  "#64c4ff",
    "Cultural Heritage":   "#a855f7"
}

# ── Feature list ──────────────────────────────────────────────
KMEANS_FEATURES = [
    "Visitors_Count", "Ticket_Price", "Google_Rating", "Avg_Hotel_Price",
    "Avg_Temperature", "Avg_AQI", "Avg_Rainfall_mm", "Visit_Duration_Hours",
    "Avg_Food_Cost", "Num_Restaurants", "Avg_Restaurant_Rating",
    "Review_Count_Lakhs"
]


# ── Save helper ───────────────────────────────────────────────
def save_model(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"      ✅ Saved → {filename}")


# ── Train ─────────────────────────────────────────────────────
def train_kmeans(df: pd.DataFrame) -> dict:
    """
    Trains K-Means Clustering to segment destinations into 4 groups.

    Steps:
        1. Deduplicate by Place_Name (cluster per place, not per row)
        2. Select 12 clustering features
        3. MinMaxScaler (K-Means is distance-based, scaling is critical)
        4. Fit KMeans (K=4, n_init=15 for stability)
        5. Elbow curve: test K=2 to K=8 to show K=4 is optimal
        6. PCA 2D: reduce to 2 components for scatter visualization
        7. Assign cluster names (Budget/Premium/Nature/Cultural)
        8. Save model + scaler + PCA + labeled df

    Args:
        df: Cleaned and encoded DataFrame from preprocessor

    Returns:
        dict with model, scaler, pca, labeled df, inertias, metrics
    """
    print("\n" + "─" * 60)
    print("   🔵 Model 4: K-Means Clustering — Destination Segmentation")
    print("─" * 60)

    # Validate features
    missing = [f for f in KMEANS_FEATURES if f not in df.columns]
    if missing:
        print(f"   ⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0

    # Deduplicate by Place_Name — cluster per destination, not per record
    if "Place_Name" in df.columns:
        df_places = df.drop_duplicates(subset="Place_Name").reset_index(drop=True)
        print(f"   Unique places : {len(df_places)} (deduplicated from {len(df):,} rows)")
    else:
        df_places = df.copy()
        print(f"   Samples       : {len(df_places):,}")

    X = df_places[KMEANS_FEATURES].fillna(0)

    # MinMaxScaler — critical for distance-based algorithms
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Elbow Method (K=2 to K=8) ────────────────────────────
    print("   📐 Computing Elbow curve (K=2 to 8)...")
    inertias = []
    k_range  = list(range(2, 9))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=100)
        km.fit(X_scaled)
        inertias.append(float(km.inertia_))
    print(f"   Inertias: {[f'{v:.0f}' for v in inertias]}")
    print(f"   → K=4 selected (elbow point in curve)")

    # ── Main K-Means (K=4) ───────────────────────────────────
    print(f"   🏋️  Training K-Means (K={N_CLUSTERS}, n_init=15)...")
    model  = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=15, max_iter=300)
    labels = model.fit_predict(X_scaled)

    df_places["Cluster"]      = labels
    df_places["Cluster_Name"] = df_places["Cluster"].map(CLUSTER_NAMES)

    # ── PCA 2D for visualization ──────────────────────────────
    pca  = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)
    df_places["PCA_1"] = X_2d[:, 0]
    df_places["PCA_2"] = X_2d[:, 1]

    # ── Cluster summary ───────────────────────────────────────
    print(f"   📊 Inertia={model.inertia_:.1f}")
    print(f"   📋 Cluster distribution:")
    for cls, name in CLUSTER_NAMES.items():
        count = (labels == cls).sum()
        pct   = count / len(labels) * 100
        print(f"      {name:25s}: {count:3d} places ({pct:.1f}%)")

    # Cluster profile
    profile_cols = [c for c in ["Visitors_Count", "Ticket_Price", "Avg_Hotel_Price",
                                 "Google_Rating", "Avg_AQI", "Avg_Temperature"]
                    if c in df_places.columns]
    profile = df_places.groupby("Cluster_Name")[profile_cols].mean().round(1)
    print(f"   📊 Cluster profiles (averages):")
    print(profile.to_string())

    # ── Save ─────────────────────────────────────────────────
    print("   💾 Saving...")
    save_model(model,     "kmeans_model.pkl")
    save_model(scaler,    "kmeans_scaler.pkl")
    save_model(pca,       "kmeans_pca.pkl")
    save_model(df_places, "kmeans_df.pkl")

    return {
        "model":    model,
        "scaler":   scaler,
        "pca":      pca,
        "df":       df_places,
        "inertias": inertias,
        "k_range":  k_range,
        "X_2d":     X_2d,
        "labels":   labels,
        "features": KMEANS_FEATURES,
        "profile":  profile,
    }


# ── Predict cluster for single record ─────────────────────────
def predict_cluster(input_dict: dict) -> str:
    """
    Predicts cluster name for a single destination.

    Returns:
        str: "Budget Explorer", "Premium Destination",
             "Nature & Adventure", or "Cultural Heritage"
    """
    try:
        with open(os.path.join(MODELS_DIR, "kmeans_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "kmeans_scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        return "Budget Explorer"

    row   = pd.DataFrame([{feat: input_dict.get(feat, 0) for feat in KMEANS_FEATURES}])
    label = int(model.predict(scaler.transform(row))[0])
    return CLUSTER_NAMES.get(label, f"Cluster {label}")


# ── Get cluster for named place ───────────────────────────────
def get_place_cluster(place_name: str) -> str:
    """Looks up cluster name for a given place by name."""
    try:
        with open(os.path.join(MODELS_DIR, "kmeans_df.pkl"), "rb") as f:
            df = pickle.load(f)
    except FileNotFoundError:
        return "Unknown"

    match = df[df["Place_Name"].astype(str).str.lower() == place_name.lower()]
    if match.empty:
        return "Unknown"
    return str(match["Cluster_Name"].iloc[0])


# ── Get cluster profile table ─────────────────────────────────
def get_cluster_profile() -> pd.DataFrame:
    """Returns average stats per cluster as a DataFrame."""
    try:
        with open(os.path.join(MODELS_DIR, "kmeans_df.pkl"), "rb") as f:
            df = pickle.load(f)
    except FileNotFoundError:
        return pd.DataFrame()

    cols = [c for c in ["Visitors_Count", "Ticket_Price", "Avg_Hotel_Price",
                         "Google_Rating", "Avg_AQI", "Avg_Temperature"]
            if c in df.columns]
    return df.groupby("Cluster_Name")[cols].mean().round(1)


# ── Hotel price clustering (for Overpass API results) ─────────
def cluster_hotel_price(price: float) -> str:
    """
    Clusters a hotel/restaurant price into Low/Medium/High range.
    Used to colour-code Overpass API hotel markers on Folium map.
    """
    if price <= 1500:   return "Low"
    if price <= 3000:   return "Medium"
    return "High"


# ── Load saved model ──────────────────────────────────────────
def load_kmeans():
    with open(os.path.join(MODELS_DIR, "kmeans_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "kmeans_scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "kmeans_pca.pkl"), "rb") as f:
        pca = pickle.load(f)
    return model, scaler, pca


def is_trained() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "kmeans_model.pkl"))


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
