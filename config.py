APP_TITLE = "AI Demand Tourism Forecasting"

# ── Secrets loader ────────────────────────────────────────────────────────────
# On Streamlit Cloud  → values come from Settings → Secrets (secrets.toml)
# Locally             → copy .streamlit/secrets.toml.example → .streamlit/secrets.toml
#                       and fill in your own keys
# NEVER commit real keys to Git.

def load_secret(section: str, key: str, fallback: str = "") -> str:
    try:
        import streamlit as st
        return st.secrets[section][key]
    except Exception:
        return fallback


# ── Firebase ──────────────────────────────────────────────────────────────────
FIREBASE_CONFIG = {
    "apiKey":            load_secret("firebase", "apiKey"),
    "authDomain":        load_secret("firebase", "authDomain"),
    "databaseURL":       load_secret("firebase", "databaseURL"),
    "projectId":         load_secret("firebase", "projectId"),
    "storageBucket":     load_secret("firebase", "storageBucket"),
    "messagingSenderId": load_secret("firebase", "messagingSenderId"),
    "appId":             load_secret("firebase", "appId"),
}

# ── API Keys ──────────────────────────────────────────────────────────────────
GROQ_API_KEY      = load_secret("api_keys", "GROQ_API_KEY")
COHERE_API_KEY    = load_secret("api_keys", "COHERE_API_KEY")
OWM_API_KEY       = load_secret("api_keys", "OWM_API_KEY")
SMTP_EMAIL        = load_secret("api_keys", "SMTP_EMAIL")
SMTP_APP_PASSWORD = load_secret("api_keys", "SMTP_APP_PASSWORD")
