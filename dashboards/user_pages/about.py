
import streamlit as st
from .utils import load_data


def show():
    df   = load_data()
    name = st.session_state.get("user_name", "Traveller")

    # Live user-relevant stats
    total_places  = df["Place_Name"].nunique()
    total_cities  = df["Location_City"].nunique()
    total_states  = df["Location_State"].nunique()
    avg_rating    = round(df["Google_Rating"].mean(), 1)
    easy_pct      = round(len(df[df["Accessibility"]       == "Easy"]) / len(df) * 100)
    free_pct      = round(len(df[df["Ticket_Price"]        == 0])      / len(df) * 100)
    railway_pct   = round(len(df[df["Railway_Available"]   == "Yes"])  / len(df) * 100)
    airport_pct   = round(len(df[df["Airport_Within_50km"] == "Yes"])  / len(df) * 100)
    dslr_pct      = round(len(df[df["DSLR_Allowed"]        == "Yes"])  / len(df) * 100)
    best_season   = df.groupby("Season")["Visitors_Count"].mean().idxmax()
    place_types   = df["Place_Type"].nunique()

    st.markdown("""
    <style>
    .ua-hero {
        background: linear-gradient(135deg,rgba(100,196,255,0.07),rgba(76,217,123,0.04));
        border: 1px solid rgba(100,196,255,0.18); border-radius: 18px;
        padding: 32px 36px; margin-bottom: 28px;
    }
    .ua-card {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px; padding: 24px 26px; margin-bottom: 16px;
    }
    .ua-card-title {
        font-size: 1rem; font-weight: 800; color: #e2e6f0;
        margin-bottom: 16px; display: flex; align-items: center; gap: 8px;
    }
    .ua-stat-grid {
        display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-bottom: 12px;
    }
    .ua-stat {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px; padding: 16px; text-align: center;
        transition: transform .2s, border-color .2s;
    }
    .ua-stat:hover { transform: translateY(-3px); border-color: rgba(100,196,255,0.25); }
    .ua-stat-num { font-size: 1.55rem; font-weight: 900; color: #64c4ff; }
    .ua-stat-lbl { font-size: 0.74rem; color: #5a6a8a; margin-top: 5px; font-weight: 500; }
    .feat-row {
        display: flex; align-items: flex-start; gap: 16px;
        padding: 14px 0; border-bottom: 1px solid rgba(255,255,255,0.05);
    }
    .feat-row:last-child { border-bottom: none; }
    .feat-icon {
        min-width: 44px; height: 44px; border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.3rem; flex-shrink: 0;
    }
    .feat-title { font-size: 0.95rem; font-weight: 700; color: #e2e6f0; }
    .feat-desc  { font-size: 0.82rem; color: #7a8aaa; margin-top: 4px; line-height: 1.6; }
    .pct-card {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px; padding: 14px 16px;
        transition: transform .2s, border-color .2s;
    }
    .pct-card:hover { transform: translateY(-2px); border-color: rgba(100,196,255,0.2); }
    .pct-lbl  { font-size: 0.78rem; color: #7a8aaa; font-weight: 500; margin-bottom: 5px; }
    .pct-val  { font-size: 1.2rem; font-weight: 800; color: #e2e6f0; margin-bottom: 8px; }
    .pct-bg   { height: 5px; background: rgba(255,255,255,0.07); border-radius: 3px; }
    .pct-fill { height: 5px; border-radius: 3px; }
    .tip-card {
        background: rgba(100,196,255,0.04); border: 1px solid rgba(100,196,255,0.12);
        border-left: 4px solid #64c4ff; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 10px;
    }
    .tip-title { font-size: 0.9rem; font-weight: 700; color: #e2e6f0; margin-bottom: 4px; }
    .tip-desc  { font-size: 0.82rem; color: #7a8aaa; line-height: 1.6; }
    .phase-chip {
        display: inline-block; font-size: 0.72rem; font-weight: 700;
        padding: 3px 10px; border-radius: 20px; margin-left: 8px;
    }
    .chip-soon    { background: rgba(100,196,255,0.12); color: #64c4ff; }
    .chip-planned { background: rgba(58,74,104,0.4);    color: #5a6a8a; }
    .sec-hd {
        font-size: 1rem; font-weight: 800; color: #e2e6f0; margin: 28px 0 12px 0;
    }
    </style>
    """, unsafe_allow_html=True)

    #  Hero
    st.markdown(f"""
    <div class="ua-hero">
        <div style="display:flex;align-items:center;gap:18px;margin-bottom:14px;">
            <div style="font-size:2.6rem;">✈️</div>
            <div>
                <div style="font-size:1.6rem;font-weight:900;color:#e2e6f0;line-height:1.2;">
                    Your AI Travel Companion
                </div>
                <div style="font-size:0.88rem;color:#5a6a8a;margin-top:4px;">
                    Plan smarter · Travel safer · Discover India with confidence
                </div>
            </div>
        </div>
        <div style="font-size:0.92rem;color:#8a9abc;line-height:1.85;">
            Welcome, <strong style="color:#e2e6f0;">{name}</strong>. This platform was built to take the
            guesswork out of travel planning. Whether you want to avoid tourist crowds, find hidden gems,
            or know the best time to visit — we analyse thousands of real travel records across India and
            turn them into <strong style="color:#64c4ff;">clear, actionable insights just for you.</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="ua-card"><div class="ua-card-title">🎯 What You Can Do Here</div>',
                unsafe_allow_html=True)

    features = [
        ("🗺️", "rgba(100,196,255,0.10)", "#64c4ff",
         "Explore Destinations Across India",
         f"Browse {total_places} tourist places across {total_cities} cities in {total_states} states — "
         "filtered by type, season, weather, accessibility and budget."),
        ("👥", "rgba(252,217,125,0.10)", "#fcd97d",
         "Check Crowd Levels Before You Go",
         "See predicted crowd levels — Low, Medium, High or Extreme — based on real visitor data "
         "so you always know what to expect before you leave home."),
        ("⚠️", "rgba(224,92,92,0.10)", "#e05c5c",
         "Get Risk & Safety Alerts",
         "We monitor weather risk, air quality (AQI) and destination accessibility — "
         "and surface only the alerts that matter to your specific travel plans."),
        ("📅", "rgba(76,217,123,0.10)", "#4cd97b",
         "Find the Best Time to Visit",
         f"Know exactly which month, season and day of week gives you the lowest crowds "
         f"and best conditions. Data shows {best_season} is peak — but we show you the full picture."),
        ("🔍", "rgba(168,85,247,0.10)", "#a855f7",
         "Search & Filter Packages",
         "Use smart filters — place type, state, accessibility, tourist type, free/paid entry — "
         "to find destinations that match exactly what you're looking for."),
        ("🤖", "rgba(100,196,255,0.10)", "#06b6d4",
         "AI Travel Assistant (Coming Soon)",
         "Ask anything — 'Where should I go in December with low crowds?' — and get instant "
         "AI-powered answers tailored to your preferences."),
    ]

    for icon, bg, color, title, desc in features:
        st.markdown(f"""
        <div class="feat-row">
            <div class="feat-icon" style="background:{bg};color:{color};">{icon}</div>
            <div>
                <div class="feat-title">{title}</div>
                <div class="feat-desc">{desc}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # What the Platform Covers
    st.markdown('<div class="sec-hd">What the Platform Covers</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="ua-stat-grid">
        <div class="ua-stat">
            <div class="ua-stat-num">{total_places}</div>
            <div class="ua-stat-lbl">Tourist Places to Explore</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{total_cities}</div>
            <div class="ua-stat-lbl">Cities Covered</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{place_types}</div>
            <div class="ua-stat-lbl">Place Categories</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{avg_rating} ⭐</div>
            <div class="ua-stat-lbl">Avg Google Rating</div>
        </div>
    </div>
    <div class="ua-stat-grid">
        <div class="ua-stat">
            <div class="ua-stat-num">{free_pct}%</div>
            <div class="ua-stat-lbl">Free Entry Places</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{easy_pct}%</div>
            <div class="ua-stat-lbl">Easy to Reach</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{railway_pct}%</div>
            <div class="ua-stat-lbl">Railway Connected</div>
        </div>
        <div class="ua-stat">
            <div class="ua-stat-num">{dslr_pct}%</div>
            <div class="ua-stat-lbl">Photography Allowed</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    #  Travel-Friendly % bars
    st.markdown('<div class="sec-hd">Travel-Friendly Destination Stats</div>',
                unsafe_allow_html=True)

    bars = [
        ("Free Entry",         f"{free_pct}%",    free_pct,    "#4cd97b"),
        ("Easy Accessibility", f"{easy_pct}%",    easy_pct,    "#64c4ff"),
        ("Railway Connected",  f"{railway_pct}%", railway_pct, "#a855f7"),
        ("Airport Nearby",     f"{airport_pct}%", airport_pct, "#fcd97d"),
        ("DSLR Allowed",       f"{dslr_pct}%",    dslr_pct,    "#f97316"),
    ]
    cols = st.columns(5)
    for col, (label, val, pct, color) in zip(cols, bars):
        col.markdown(f"""
        <div class="pct-card">
            <div class="pct-lbl">{label}</div>
            <div class="pct-val">{val}</div>
            <div class="pct-bg">
                <div class="pct-fill" style="width:{pct}%;background:{color};"></div>
            </div>
        </div>""", unsafe_allow_html=True)

    #  Smart Travel Tips
    st.markdown('<div class="sec-hd">Smart Travel Tips — Straight from the Data</div>',
                unsafe_allow_html=True)

    tips = [
        ("Travel in Winter for the Best Experience",
         "Winter is consistently the highest-rated and best-weather season across India. "
         "Plan visits between October and February for ideal conditions and open attractions."),
        ("Go on Weekdays to Beat the Crowds",
         "Weekends see up to 14% more visitors on average. Visiting Monday–Friday gives you "
         "noticeably quieter and more enjoyable experiences at most destinations."),
        (f"{airport_pct}% of Places Have an Airport Nearby",
         f"And {railway_pct}% are railway connected — but always verify for remote or nature-based "
         "spots which may need private transport. Our Search page shows transport details per place."),
        ("Watch the AQI for Outdoor Destinations",
         "Northern states frequently show Moderate to Poor AQI. Check our Risk Monitor before "
         "heading to any outdoor or heritage destination in those regions."),
        (f"{dslr_pct}% of Places Welcome Cameras",
         "Most destinations allow DSLR photography. Check the place details on the Search page "
         "before visiting if photography is important to your trip."),
        (f"{free_pct}% of Places Are Free to Enter",
         "National parks, temples, beaches and public monuments — over half the listed destinations "
         "cost nothing to enter. Budget travel across India is very achievable."),
    ]

    for title, desc in tips:
        st.markdown(f"""
        <div class="tip-card">
            <div class="tip-title">{title}</div>
            <div class="tip-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)

    #