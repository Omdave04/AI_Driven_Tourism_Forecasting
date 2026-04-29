
import os
import pickle
import streamlit as st

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource(show_spinner=False)
def get_models() -> dict:

    loaded = {}
    if not os.path.exists(MODELS_DIR):
        return loaded

    pkl_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl")]

    for fname in pkl_files:
        key = fname.replace(".pkl", "")
        path = os.path.join(MODELS_DIR, fname)
        try:
            with open(path, "rb") as f:
                loaded[key] = pickle.load(f)
        except Exception as e:
            print(f"[model_loader] Could not load {fname}: {e}")

    print(f"[model_loader] Loaded {len(loaded)} model files into memory.")
    return loaded


def get_model(name: str):

    return get_models().get(name, None)


def models_available() -> bool:

    if not os.path.exists(MODELS_DIR):
        return False
    return any(f.endswith(".pkl") for f in os.listdir(MODELS_DIR))


def list_models() -> list:

    return list(get_models().keys())
