import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import kpi_css, BLUE, GOLD, GREEN, RED

FAQ_CONTEXT = """
You are the AI Demand Tourism Forecasting Data Assistant — a helpful FAQ bot for the AI Demand Tourism Forecasting platform.

Platform Information:
- AI Demand Tourism Forecasting is an AI-powered Indian tourism platform with 407 unique places across 219 cities and 32 states
- It uses 6 ML models: RF Regressor (visitor prediction), XGBoost (revenue), RF Classifier (crowd levels),
  K-Means (destination clustering), Isolation Forest (anomaly detection), Cosine Similarity (recommendations)
- Two dashboards: Admin (Agency Owner) with gold theme, Tourist (User) with blue theme
- Authentication: Firebase + OTP (6-digit, 60 second expiry, max 3 attempts)

Crowd Level Thresholds (SRS-defined):
- Low:     < 138 visitors/day    → Safe, peaceful, ideal for visits
- Medium:  138–309 visitors/day  → Comfortable, minimal queues
- High:    309–814 visitors/day  → Busy, plan ahead, visit off-peak
- Extreme: > 814 visitors/day    → Very crowded, consider alternatives

Risk Score Explanation:
- Isolation Forest flags destinations with unusual visitor/AQI/revenue combinations as Anomalies (5% of data)
- Normal = typical patterns. Anomaly = unusual spike or extreme combination.
- AQI categories: Good < 50, Satisfactory 50-100, Moderate 100-200, Poor 200-300, Very Poor 300-400, Severe > 400

Cancellation Policy:
- AI Demand Tourism Forecasting is an information and planning platform — we do not process bookings directly
- For booking cancellations, contact the hotel/tour operator directly
- Platform subscription: free tier available, no cancellation fees

Password Reset:
- Click "Forgot Password?" on the login screen
- Enter your registered email address
- Firebase sends a reset link to your inbox (check spam folder)
- Link expires in 1 hour

How to Use the Platform:
- Search Packages: filter by place type, state, season, budget, accessibility
- Travel Map: enter any Indian city to see ML crowd-colored Folium map
- Trip Planner: enter city + days + budget → get day-by-day ML itinerary
- AI Chatbot: ask natural language questions about any destination
- Crowd & Risk: see confusion matrix and F1 scores for RF Classifier

For technical issues, the platform is deployed on Streamlit Cloud.
"""

def cohere_response(user_message, api_key, chat_history):
    import cohere
    co = cohere.Client(api_key)
    history = [{"role":"CHATBOT" if m["role"]=="assistant" else "USER",
                "message":m["content"]} for m in chat_history[-6:]]
    resp = co.chat(
        message=user_message,
        preamble=FAQ_CONTEXT,
        chat_history=history,
        model="command-r",
        max_tokens=300,
        temperature=0.3)
    return resp.text

def fallback_response(query):
    q = query.lower()
    if any(w in q for w in ["cancel","refund","booking"]):
        return "AI Demand Tourism Forecasting is an information platform — we don't process bookings. Contact your hotel or tour operator for cancellation. No platform fees apply."
    if any(w in q for w in ["password","reset","forgot","login","sign in"]):
        return "To reset your password: click 'Forgot Password?' on the login screen → enter your email → check inbox for Firebase reset link (valid 1 hour)."
    if any(w in q for w in ["crowd","low","medium","high","extreme"]):
        return "Crowd levels (RF Classifier):\n🟢 Low = <138 visitors (peaceful)\n🟡 Medium = 138–309 (comfortable)\n🔴 High = 309–814 (busy)\n🔴 Extreme = >814 (very crowded)"
    if any(w in q for w in ["risk","anomaly","isolation"]):
        return "Risk/Anomaly detection uses Isolation Forest ML model. It flags ~5% of destinations with unusual visitor/AQI/revenue patterns as Anomalies. Normal = expected patterns."
    if any(w in q for w in ["how","use","work","feature","platform"]):
        return "Key features:\n• Search Packages: filter by type/state/budget\n• Travel Map: city Folium map with ML crowd colors\n• Trip Planner: day-by-day ML itinerary with budget\n• AI Chatbot: ask anything about destinations\n• Crowd & Risk: see model accuracy metrics"
    if any(w in q for w in ["aqi","air","quality","pollution"]):
        return "AQI categories: Good (<50), Satisfactory (50-100), Moderate (100-200), Poor (200-300), Very Poor (300-400), Severe (>400). Check Weather & Risk page for live AQI."
    return "I can help with: cancellation policy, password reset, crowd level explanations, risk scores, AQI info, and platform usage. What would you like to know?"

def show():
    kpi_css()
    st.markdown('<div class="page-title">Data Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Cohere-powered FAQ assistant — cancellations, crowd levels, risk scores, platform help.</div>', unsafe_allow_html=True)

    # Load Cohere key from config — no UI input needed
    try:
        from config import COHERE_API_KEY as cohere_key
    except Exception:
        cohere_key = ""

    # Quick FAQ buttons
    st.markdown('<div class="section-hd">Quick Questions</div>', unsafe_allow_html=True)
    faq_cols = st.columns(3)
    faq_qs = [
        "What are the crowd level thresholds?",
        "How do I reset my password?",
        "What is an anomaly detection?",
        "How does the Trip Planner work?",
        "What does AQI mean?",
        "What is the cancellation policy?",
    ]
    for i, q in enumerate(faq_qs):
        with faq_cols[i % 3]:
            if st.button(q, key=f"faq_{i}", use_container_width=True):
                if "da_messages" not in st.session_state:
                    st.session_state.da_messages = []
                st.session_state.da_messages.append({"role":"user","content":q})
                if cohere_key:
                    try:
                        ans = cohere_response(q, cohere_key, st.session_state.da_messages[:-1])
                    except Exception:
                        ans = fallback_response(q)
                else:
                    ans = fallback_response(q)
                st.session_state.da_messages.append({"role":"assistant","content":ans})
                st.rerun()

    # Chat interface
    st.markdown('<div class="section-hd">Chat</div>', unsafe_allow_html=True)
    if "da_messages" not in st.session_state:
        st.session_state.da_messages = []

    for msg in st.session_state.da_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about the platform...")
    if user_input:
        st.session_state.da_messages.append({"role":"user","content":user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            if cohere_key:
                try:
                    response = cohere_response(user_input, cohere_key, st.session_state.da_messages[:-1])
                except Exception:
                    response = fallback_response(user_input)
            else:
                response = fallback_response(user_input)
            st.markdown(response)
        st.session_state.da_messages.append({"role":"assistant","content":response})

    if st.session_state.da_messages:
        if st.button("🗑️ Clear Chat", key="da_clear"):
            st.session_state.da_messages = []
            st.rerun()