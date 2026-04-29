import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CSV_PATH   = os.path.join(BASE_DIR, "travel_data_final.csv")
os.makedirs(MODELS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

BOLD  = "\033[1m"
GREEN = "\033[92m"
RED   = "\033[91m"
CYAN  = "\033[96m"
GOLD  = "\033[93m"
RESET = "\033[0m"

def header(text):
    print(f"\n{BOLD}{CYAN}{'═'*65}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'═'*65}{RESET}")

def section(text):
    print(f"\n{BOLD}{GOLD}{'─'*65}{RESET}")
    print(f"{BOLD}{GOLD}  {text}{RESET}")
    print(f"{BOLD}{GOLD}{'─'*65}{RESET}")

def ok(text):   print(f"   {GREEN}✅ {text}{RESET}")
def err(text):  print(f"   {RED}❌ {text}{RESET}")
def info(text): print(f"   {CYAN}ℹ️  {text}{RESET}")

def save_pickle(obj, filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    size = os.path.getsize(path) / 1024
    ok(f"Saved {filename:<45} ({size:.1f} KB)")


# ─────────────────────────────────────────────────────────────
#  STEP 1: Load dataset
# ─────────────────────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    print(f"\n{BOLD}📂 Loading dataset...{RESET}")
    if not os.path.exists(CSV_PATH):
        err(f"CSV not found: {CSV_PATH}")
        err("Place travel_data_final.csv in the project root folder")
        sys.exit(1)
    df = pd.read_csv(CSV_PATH)
    ok(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    ok(f"Place names: {df['Place_Name'].nunique() if 'Place_Name' in df.columns else '?'} unique")
    ok(f"States: {df['Location_State'].nunique() if 'Location_State' in df.columns else '?'} unique")
    return df


# ─────────────────────────────────────────────────────────────
#  STEP 2: Clean and engineer features
# ─────────────────────────────────────────────────────────────

MONTH_MAP  = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
               "July":7,"August":8,"September":9,"October":10,"November":11,"December":12}
SEASON_MAP = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
DAY_MAP    = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,
               "Friday":4,"Saturday":5,"Sunday":6}

# SRS crowd thresholds
CROWD_LOW, CROWD_MEDIUM, CROWD_HIGH = 138, 309, 814
CROWD_LABEL_MAP = {0:"Low", 1:"Medium", 2:"High", 3:"Extreme"}


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{BOLD}🔧 Engineering features...{RESET}")
    df = df.copy()

    # Numeric mappings
    df["Month_Num"]      = df["Month"].map(MONTH_MAP).fillna(6)
    df["Season_Num"]     = df["Season"].map(SEASON_MAP).fillna(2)
    df["Day_Num"]        = df["Day_of_Week"].map(DAY_MAP).fillna(0)
    df["Is_Weekend_Num"] = df["Is_Weekend"].map({"Yes":1,"No":0}).fillna(0)
    df["Airport_Num"]    = df["Airport_Within_50km"].map({"Yes":1,"No":0}).fillna(0)
    df["Railway_Num"]    = df["Railway_Available"].map({"Yes":1,"No":0}).fillna(0)

    # Place age
    df["Place_Age"] = 2025 - pd.to_numeric(
        df["Establishment_Year"], errors="coerce"
    ).fillna(1990)

    # Numeric coercions
    numeric_cols = [
        "Visitors_Count","Revenue","Ticket_Price","Google_Rating",
        "Review_Count_Lakhs","Avg_Hotel_Price","Avg_Temperature",
        "Avg_Food_Cost","Avg_Restaurant_Rating","Num_Restaurants",
        "Avg_AQI","Avg_Rainfall_mm","Visit_Duration_Hours",
        "Latitude","Longitude"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to
            numeric(df[col], errors="coerce")

    # Fill NaNs with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Crowd level from SRS thresholds
    def assign_crowd(v):
        if v < CROWD_LOW:    return 0
        if v < CROWD_MEDIUM: return 1
        if v < CROWD_HIGH:   return 2
        return 3

    df["Crowd_Level"] = df["Visitors_Count"].apply(assign_crowd)
    df["Crowd_Label"] = df["Crowd_Level"].map(CROWD_LABEL_MAP)

    ok("Feature engineering complete")
    print(f"   Crowd distribution:")
    for level, label in CROWD_LABEL_MAP.items():
        count = (df["Crowd_Level"] == level).sum()
        pct   = count / len(df) * 100
        print(f"      {label:8s}: {count:,} ({pct:.1f}%)")

    return df


# ─────────────────────────────────────────────────────────────
#  STEP 3: Encode categorical columns
# ─────────────────────────────────────────────────────────────

CAT_COLS = [
    "Place_Type", "Location_State", "Zone",
    "Weather_Type", "Tourist_Type", "Accessibility"
]


def encode_categories(df: pd.DataFrame) -> tuple:
    print(f"\n{BOLD}🔤 Encoding categorical columns...{RESET}")
    df = df.copy()
    encoders = {}

    for col in CAT_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col + "_Enc"] = le.fit_transform(df[col].fillna("Unknown").astype(str))
            encoders[col]    = le
            ok(f"{col:20s} → {len(le.classes_)} categories encoded")

    return df, encoders


# ─────────────────────────────────────────────────────────────
#  MODEL 1: Random Forest Regressor — Visitor Count
# ─────────────────────────────────────────────────────────────
def run_model_1(df: pd.DataFrame) -> dict:
    section("1 / 6 — Random Forest Regressor  (Visitor Count)")
    try:
        from ml_models.rf_regressor import train_rf_visitor
        t0  = time.time()
        res = train_rf_visitor(df)
        elapsed = round(time.time() - t0, 1)
        ok(f"Done in {elapsed}s  |  R²={res['r2']:.4f}  MAE={res['mae']:.1f} visitors")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  MODEL 2: XGBoost Regressor — Revenue
# ─────────────────────────────────────────────────────────────
def run_model_2(df: pd.DataFrame) -> dict:
    section("2 / 6 — XGBoost Regressor  (Revenue ₹)")
    try:
        from ml_models.xgb_regressor import train_xgb_revenue
        t0  = time.time()
        res = train_xgb_revenue(df)
        elapsed = round(time.time() - t0, 1)
        ok(f"Done in {elapsed}s  |  R²={res['r2']:.4f}  MAE=₹{res['mae']:,.0f}")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  MODEL 3: Random Forest Classifier — Crowd Level
# ─────────────────────────────────────────────────────────────
def run_model_3(df: pd.DataFrame) -> dict:
    section("3 / 6 — Random Forest Classifier  (Crowd Level)")
    try:
        from ml_models.rf_classifier import train_rf_crowd
        t0  = time.time()
        res = train_rf_crowd(df)
        elapsed = round(time.time() - t0, 1)
        ok(f"Done in {elapsed}s  |  Accuracy={res['accuracy']*100:.2f}%  F1={res['f1']:.4f}")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  MODEL 4: K-Means Clustering — Destination Segmentation
# ─────────────────────────────────────────────────────────────
def run_model_4(df: pd.DataFrame) -> dict:
    section("4 / 6 — K-Means Clustering  (Destination Segmentation)")
    try:
        from ml_models.kmeans_clustering import train_kmeans
        t0  = time.time()
        res = train_kmeans(df)
        elapsed = round(time.time() - t0, 1)
        n_unique = len(set(res["labels"]))
        ok(f"Done in {elapsed}s  |  Clusters={n_unique}  Inertia={res['model'].inertia_:.0f}")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  MODEL 5: Isolation Forest — Anomaly Detection
# ─────────────────────────────────────────────────────────────
def run_model_5(df: pd.DataFrame) -> dict:
    section("5 / 6 — Isolation Forest  (Anomaly Detection)")
    try:
        from ml_models.isolation_forest import train_isolation_forest
        t0  = time.time()
        res = train_isolation_forest(df)
        elapsed = round(time.time() - t0, 1)
        ok(f"Done in {elapsed}s  |  Anomalies={res['n_anomalies']}  Rate={res['anomaly_pct']}%")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  MODEL 6: Cosine Similarity — Recommendations
# ─────────────────────────────────────────────────────────────
def run_model_6(df: pd.DataFrame) -> dict:
    section("6 / 6 — Cosine Similarity  (Recommendation Engine)")
    try:
        from ml_models.cosine_similarity import build_similarity_matrix
        t0  = time.time()
        res = build_similarity_matrix(df)
        elapsed = round(time.time() - t0, 1)
        ok(f"Done in {elapsed}s  |  Places={res['n_places']}  Matrix={res['sim_matrix'].shape}")
        return res
    except Exception as e:
        err(f"Failed: {e}")
        import traceback; traceback.print_exc()
        return {}


# ─────────────────────────────────────────────────────────────
#  Save shared encoders + model summary
# ─────────────────────────────────────────────────────────────
def save_shared_artifacts(encoders: dict, results: dict):
    section("Saving shared artifacts")

    # Save label encoders (used by all models at prediction time)
    save_pickle(encoders, "label_encoders.pkl")

    # Build model summary for app display
    summary = {}

    if results.get("m1"):
        summary["rf_visitor"] = {
            "name":     "Random Forest Regressor",
            "purpose":  "Visitor Count Prediction",
            "r2":       round(results["m1"].get("r2", 0), 4),
            "mae":      round(results["m1"].get("mae", 0), 2),
            "rmse":     round(results["m1"].get("rmse", 0), 2),
            "features": 18,
            "target":   "Visitors_Count",
            "status":   "✅ Trained"
        }

    if results.get("m2"):
        summary["xgb_revenue"] = {
            "name":     "XGBoost Regressor",
            "purpose":  "Revenue Prediction",
            "r2":       round(results["m2"].get("r2", 0), 4),
            "mae":      round(results["m2"].get("mae", 0), 2),
            "rmse":     round(results["m2"].get("rmse", 0), 2),
            "features": 9,
            "target":   "Revenue (₹)",
            "status":   "✅ Trained"
        }

    if results.get("m3"):
        summary["rf_crowd"] = {
            "name":     "Random Forest Classifier",
            "purpose":  "Crowd Level Prediction",
            "accuracy": round(results["m3"].get("accuracy", 0), 4),
            "f1":       round(results["m3"].get("f1", 0), 4),
            "features": 9,
            "target":   "Crowd_Level (Low/Medium/High/Extreme)",
            "status":   "✅ Trained"
        }

    if results.get("m4"):
        summary["kmeans"] = {
            "name":     "K-Means Clustering",
            "purpose":  "Destination Segmentation",
            "clusters": 4,
            "inertia":  round(results["m4"]["model"].inertia_, 1),
            "features": 12,
            "target":   "Cluster (Budget/Premium/Nature/Cultural)",
            "status":   "✅ Trained"
        }

    if results.get("m5"):
        summary["isolation_forest"] = {
            "name":        "Isolation Forest",
            "purpose":     "Anomaly Detection",
            "n_anomalies": results["m5"].get("n_anomalies", 0),
            "anomaly_pct": results["m5"].get("anomaly_pct", 0),
            "features":    7,
            "target":      "Normal / Anomaly",
            "status":      "✅ Trained"
        }

    if results.get("m6"):
        summary["cosine"] = {
            "name":     "Cosine Similarity",
            "purpose":  "Recommendation Engine",
            "n_places": results["m6"].get("n_places", 0),
            "features": 15,
            "target":   "Similarity Score (%)",
            "status":   "✅ Built"
        }

    save_pickle(summary, "model_summary.pkl")


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    total_start = time.time()

    header("AI Demand Tourism Forecasting — ML Model Training Script  |  All 6 Models")
    print(f"   Project root : {BASE_DIR}")
    print(f"   Models saved : {MODELS_DIR}")
    print(f"   Dataset      : {CSV_PATH}")

    # ── Data prep ─────────────────────────────────────────────
    df               = load_dataset()
    df               = prepare_data(df)
    df, encoders     = encode_categories(df)

    # ── Train models ──────────────────────────────────────────
    results = {}
    results["m1"] = run_model_1(df)
    results["m2"] = run_model_2(df)
    results["m3"] = run_model_3(df)
    results["m4"] = run_model_4(df)
    results["m5"] = run_model_5(df)
    results["m6"] = run_model_6(df)

    # ── Shared artifacts ──────────────────────────────────────
    save_shared_artifacts(encoders, results)

    # ── Final summary ─────────────────────────────────────────
    total_elapsed = round(time.time() - total_start, 1)

    header(f"Training Complete — {total_elapsed}s total")

    passed = sum(1 for v in results.values() if v)
    print(f"\n   {BOLD}Results:{RESET}")
    print(f"   {'─'*55}")

    model_labels = {
        "m1": "Random Forest Regressor (Visitor Count)",
        "m2": "XGBoost Regressor (Revenue)",
        "m3": "Random Forest Classifier (Crowd Level)",
        "m4": "K-Means Clustering (Segmentation)",
        "m5": "Isolation Forest (Anomaly Detection)",
        "m6": "Cosine Similarity (Recommendations)",
    }
    metric_lines = {
        "m1": lambda r: f"R²={r.get('r2',0):.4f}  MAE={r.get('mae',0):.1f} visitors",
        "m2": lambda r: f"R²={r.get('r2',0):.4f}  MAE=₹{r.get('mae',0):,.0f}",
        "m3": lambda r: f"Accuracy={r.get('accuracy',0)*100:.2f}%  F1={r.get('f1',0):.4f}",
        "m4": lambda r: f"Clusters=4  Inertia={r.get('model',type('x',(object,),{'inertia_':0})()).inertia_:.0f}" if r else "—",
        "m5": lambda r: f"Anomalies={r.get('n_anomalies',0)}  Rate={r.get('anomaly_pct',0)}%",
        "m6": lambda r: f"Places={r.get('n_places',0)}  Matrix built",
    }

    for key, label in model_labels.items():
        res = results[key]
        if res:
            try:
                metric = metric_lines[key](res)
            except Exception:
                metric = "trained"
            print(f"   {GREEN}✅{RESET} {label:<45} {metric}")
        else:
            print(f"   {RED}❌{RESET} {label:<45} FAILED")

    print(f"\n   {BOLD}{passed}/6 models trained successfully{RESET}")
    print(f"\n   {'─'*55}")

    # List saved files
    print(f"\n   {BOLD}📁 Files saved in models/ folder:{RESET}")
    for fname in sorted(os.listdir(MODELS_DIR)):
        fpath = os.path.join(MODELS_DIR, fname)
        size  = os.path.getsize(fpath) / 1024
        print(f"      {fname:<45} {size:>8.1f} KB")

    print(f"\n   {BOLD}Total training time: {total_elapsed}s{RESET}")

    if passed == 6:
        print(f"\n   {GREEN}{BOLD}🚀 All 6 models ready! Launch app with:{RESET}")
        print(f"      streamlit run main.py\n")
    else:
        print(f"\n   {RED}{BOLD}⚠️  {6-passed} model(s) failed. Check errors above.{RESET}\n")


if __name__ == "__main__":
    main()