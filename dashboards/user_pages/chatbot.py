import streamlit as st
import pandas as pd
import numpy as np
import os, sys, json, datetime, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import sys as sys_module, os as os_module
sys_module.path.insert(0, os_module.path.join(os_module.path.dirname(__file__), '..', '..'))
from dashboards.ml_cache import get_ml_cache as get_cache

from .utils import load_data, kpi_css, BLUE, GOLD, GREEN, RED
from sklearn.preprocessing import LabelEncoder

CHAT_DIR        = os.path.join(os.path.dirname(__file__), '..', '..', 'chat_histories')
MODELS_DIR      = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
SHARED_CHAT_CSV = os.path.join(CHAT_DIR, 'all_chats.csv')

def ensure_chat_csv():
    os.makedirs(CHAT_DIR, exist_ok=True)
    if not os.path.exists(SHARED_CHAT_CSV):
        pd.DataFrame(columns=["User_Email","Timestamp","Query","Response","Destination"]
                     ).to_csv(SHARED_CHAT_CSV, index=False)

from config import GROQ_API_KEY
GROQ_MODEL   = "llama-3.3-70b-versatile"

# ── FREE MAPPING API KEYS (paste yours below) ──────────────────────────────────
# OpenCage  → https://opencagedata.com/users/sign_up   (2,500 geocodes/day free)
# ORS       → https://openrouteservice.org/dev/#/signup (2,000 routes/day free)
OPENCAGE_API_KEY = "42cdac9792714cb2b1bcd7bc9edf1631"   # ← paste OpenCage key here
ORS_API_KEY      = "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6ImZlMDgxNmJjN2VmNzRiN2VhMTg4ZjhlNzJmYzczYjViIiwiaCI6Im11cm11cjY0In0="   # ← paste ORS key here

CLF_FEAT = ["Visitors_Count","Season_Num","Is_Weekend_Num","Avg_AQI","Avg_Rainfall_mm",
            "Zone_Enc","Weather_Type_Enc","Accessibility_Enc","Place_Type_Enc"]
RF_FEAT  = ["Season_Num","Month_Num","Day_Num","Is_Weekend_Num","Place_Age",
            "Ticket_Price","Google_Rating","Avg_Hotel_Price","Avg_Temperature",
            "Avg_AQI","Avg_Rainfall_mm","Place_Type_Enc","Zone_Enc",
            "Weather_Type_Enc","Accessibility_Enc","Tourist_Type_Enc","Airport_Num","Railway_Num"]

# ── NLP PIPELINE ──────────────────────────────────────────────────────────────

INTENT_PATTERNS = {
    "crowd":      r"\b(crowd|busy|crowded|visitors?|footfall|rush|peak|popular)\b",
    "weather":    r"\b(weather|rain|temperature|climate|monsoon|season|aqi|air quality)\b",
    "hotel":      r"\b(hotel|stay|accommodation|lodge|resort|hostel|price|cost|budget)\b",
    "transport":  r"\b(how to reach|transport|airport|railway|bus|train|flight|route)\b",
    "food":       r"\b(food|eat|restaurant|cuisine|dish|local food|street food)\b",
    "activities": r"\b(things to do|activities|attraction|sightseeing|visit|explore|adventure)\b",
    "safety":     r"\b(safe|safety|risk|danger|anomaly|warning|alert)\b",
    "similar":    r"\b(similar|like|alternative|nearby|other places|recommend)\b",
    "best_time":  r"\b(best time|when to visit|ideal time|good season|right time)\b",
    "route":      r"\b(from|to|route|travel from|go from|how to go|path|direction|reach from|trip from)\b",
    "general":    r".*",
}

STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","as","i","me","my","we",
    "our","you","your","it","its","this","that","these","those","about","tell",
    "me","please","what","how","when","where","why","which","who","give","show",
    "find","get","need","want","know","help","any","some","more","also","than",
    "and","or","but","if","so","not","no","yes","ok","okay","hi","hello"
}

def nlp_process(query: str, place_name: str = "") -> dict:
    text = query.lower().strip()
    tokens = re.findall(r"[a-zA-Z0-9']+", text)
    filtered_tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    detected_intents = []
    for intent, pattern in INTENT_PATTERNS.items():
        if intent == "general":
            continue
        if re.search(pattern, text, re.IGNORECASE):
            detected_intents.append(intent)
    if not detected_intents:
        detected_intents = ["general"]

    numbers      = re.findall(r"\b\d+(?:,\d+)?\b", query)
    is_question  = bool(re.match(r"^(what|how|when|where|why|which|who|can|is|are|do|does)", text))
    needs_facts  = any(i in detected_intents for i in ["general","activities","food","transport"])
    enriched     = f"{' '.join(filtered_tokens)}"
    if place_name:
        enriched = f"{place_name} {enriched}".strip()

    return {
        "original":       query,
        "tokens":         filtered_tokens,
        "intents":        detected_intents,
        "numbers":        numbers,
        "is_question":    is_question,
        "needs_wiki":     needs_facts or is_question,
        "enriched_query": enriched,
        "primary_intent": detected_intents[0] if detected_intents else "general",
    }

# ── PLACE NAME EXTRACTOR (CSV-aware) ──────────────────────────────────────────

def extract_place_from_query(query: str, all_places: list) -> str:
    q_lower = query.lower().strip()

    for place in all_places:
        if place.lower() == q_lower:
            return place

    for place in sorted(all_places, key=len, reverse=True):
        if place.lower() in q_lower:
            return place

    q_words    = set(re.findall(r"[a-z]+", q_lower))
    best_place = ""
    best_score = 0
    for place in all_places:
        p_words = {w for w in set(re.findall(r"[a-z]+", place.lower())) if len(w) > 1}
        if not p_words:
            continue
        overlap = len(p_words & q_words)
        score   = overlap / len(p_words)
        if score > best_score and score >= 0.5:
            best_score = score
            best_place = place

    return best_place


def extract_place_from_query_free(query: str) -> str:
    text = query.strip()
    prefixes = [
        r"^(tell me about|what about|info on|information about|details about|"
        r"show me|give me|i want to visit|i want to know about|"
        r"best time to visit|how to reach|things to do in|food in|hotels in|"
        r"places near|weather in|climate in|is it safe to visit)\s+",
    ]
    for p in prefixes:
        text = re.sub(p, "", text, flags=re.IGNORECASE).strip()

    words = text.split()
    place = " ".join(w.capitalize() for w in words[:4] if w.lower() not in STOP_WORDS)
    return place if place else text.title()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ROUTE DETECTION — COMPLETELY REWRITTEN
#  Problem before: "short rouet for ahmedabad to ujjan route" was extracting
#  "Short Rouet For Ahmedabad" as origin instead of just "Ahmedabad"
#
#  Fix: Use fuzzy city matching FIRST to pull real city names out of the query,
#  then fall back to cleaned regex extraction only if needed.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Comprehensive list of Indian cities + major global cities for fuzzy matching
KNOWN_CITIES = {
    # Gujarat
    "ahmedabad","surat","vadodara","rajkot","gandhinagar","bhavnagar","jamnagar",
    "junagadh","anand","nadiad","morbi","surendranagar","bharuch","mehsana",
    "porbandar","palanpur","navsari","valsad","amreli","botad","dahod","patan",
    # Rajasthan
    "jaipur","jodhpur","udaipur","kota","ajmer","bikaner","alwar","bharatpur",
    "sikar","pali","sri ganganagar","jaisalmer","chittorgarh","pushkar","mount abu",
    # Maharashtra
    "mumbai","pune","nagpur","nashik","aurangabad","solapur","amravati","kolhapur",
    "navi mumbai","thane","vasai","virar","malegaon","lonavala","alibag",
    # Delhi NCR
    "delhi","new delhi","noida","gurugram","gurgaon","faridabad","ghaziabad",
    # Uttar Pradesh
    "lucknow","kanpur","agra","varanasi","prayagraj","allahabad","meerut","aligarh",
    "mathura","vrindavan","bareilly","gorakhpur","moradabad","ayodhya","ujjain",
    # Madhya Pradesh
    "bhopal","indore","jabalpur","gwalior","ujjain","rewa","sagar","satna",
    "dewas","ratlam","ujjain","khajuraho",
    # Karnataka
    "bangalore","bengaluru","mysore","mysuru","hubli","dharwad","mangalore",
    "mangaluru","belgaum","belagavi","shimoga","gulbarga","hampi","coorg",
    # Tamil Nadu
    "chennai","coimbatore","madurai","tiruchirappalli","trichy","salem","tirunelveli",
    "erode","vellore","thoothukudi","ooty","kodaikanal","mahabalipuram",
    # Kerala
    "kochi","cochin","thiruvananthapuram","trivandrum","kozhikode","calicut",
    "thrissur","kollam","alappuzha","alleppey","munnar","wayanad","varkala",
    # West Bengal
    "kolkata","calcutta","howrah","durgapur","asansol","siliguri","darjeeling",
    "jalpaiguri","kharagpur","shantiniketan","digha",
    # Andhra Pradesh / Telangana
    "hyderabad","secunderabad","visakhapatnam","vizag","vijayawada","warangal",
    "tirupati","amaravati","guntur","nellore","kakinada","rajahmundry",
    # Punjab / Haryana / Himachal
    "chandigarh","amritsar","ludhiana","jalandhar","patiala","bathinda",
    "shimla","manali","dharamshala","mandi","kullu","kasauli","dalhousie",
    "mussoorie","dehradun","rishikesh","haridwar","nainital","almora",
    # Bihar / Jharkhand
    "patna","gaya","bodh gaya","muzaffarpur","bhagalpur","ranchi","dhanbad","jamshedpur",
    # Odisha
    "bhubaneswar","cuttack","puri","rourkela","sambalpur","konark",
    # Assam / Northeast
    "guwahati","dibrugarh","silchar","shillong","aizawl","imphal","gangtok",
    "itanagar","kohima","agartala","jorhat","tezpur",
    # Jammu & Kashmir / Ladakh
    "jammu","srinagar","leh","ladakh","kargil","pahalgam","gulmarg","sonamarg",
    # Goa
    "panaji","goa","margao","vasco","mapusa","calangute","baga","anjuna",
    # Other major
    "port blair","andaman","lakshadweep","daman","diu","pondicherry","puducherry",
    # International
    "paris","london","new york","tokyo","dubai","singapore","bangkok","bali",
    "sydney","rome","barcelona","amsterdam","berlin","toronto","los angeles",
    "new york city","san francisco","chicago","miami","las vegas",
    "istanbul","cairo","cape town","nairobi","rio de janeiro","buenos aires",
    "mexico city","beijing","shanghai","hong kong","seoul","taipei","kuala lumpur",
    "jakarta","manila","dhaka","karachi","lahore","colombo","kathmandu","male",
    "muscat","riyadh","abu dhabi","doha","beirut","tel aviv","athens","lisbon",
    "vienna","zurich","geneva","brussels","stockholm","oslo","copenhagen",
    "helsinki","warsaw","prague","budapest","bucharest","kyiv","moscow",
    "mecca","medina","petra","luxor","marrakech","tunis","accra","lagos",
    "johannesburg","dar es salaam","addis ababa","casablanca",
}

def _fuzzy_find_city(text_fragment: str) -> str:
    """
    Given a raw text fragment (possibly with typos like 'Ahmedabad' misspelled),
    return the best matching known city name using character-level similarity.
    Returns "" if no good match found.
    """
    frag = text_fragment.lower().strip()
    if not frag:
        return ""

    # Step 1: exact match
    if frag in KNOWN_CITIES:
        return frag.title()

    # Step 2: substring — city contained in fragment
    words = frag.split()
    for i in range(len(words), 0, -1):
        for start in range(len(words) - i + 1):
            candidate = " ".join(words[start:start+i])
            if candidate in KNOWN_CITIES:
                return candidate.title()

    # Step 3: fuzzy character overlap — handles typos like "ujjan" → "Ujjain"
    best_city  = ""
    best_score = 0.0
    for city in KNOWN_CITIES:
        city_chars  = set(city.replace(" ", ""))
        frag_chars  = set(frag.replace(" ", ""))
        if not city_chars:
            continue
        overlap = len(city_chars & frag_chars)
        # Require most chars to match AND length not too different
        ratio = overlap / max(len(city_chars), len(frag_chars))
        len_diff = abs(len(city.replace(" ","")) - len(frag.replace(" ","")))
        if ratio > best_score and ratio >= 0.75 and len_diff <= 3:
            best_score = ratio
            best_city  = city

    if best_city:
        return best_city.title()

    return ""


def extract_route_places(query: str, all_places: list) -> tuple:
    """
    Robust route detection with fuzzy city matching.

    Handles:
      - Typos: "ujjan" → Ujjain, "ahmedabad" → Ahmedabad
      - Noise words: "short rouet for ahmedabad to ujjan route" → (Ahmedabad, Ujjain)
      - "from X to Y", "X to Y route", "X to Y best transport"
      - International: "Mumbai to Paris"
      - Misspellings anywhere in the query

    Returns (origin_city, destination_city) or ("", "") if not a route query.
    """
    text = query.strip()

    # Gate 1: must contain "to"
    if not re.search(r"\bto\b", text, re.IGNORECASE):
        return "", ""

    # Gate 2: must have route context (avoid "things to do in Goa" false positives)
    is_route_context = bool(re.search(
        r"\b(from|route|direction|travel|go|reach|how to get|path|trip from|"
        r"journey|distance|drive|fly|train|bus|flight|transport|best way|"
        r"best route|best transport|by road|by air|by train|short route|"
        r"rouet|shortest|fastest|cheapest)\b",
        text, re.IGNORECASE
    ))
    if not is_route_context:
        return "", ""

    # ── STRATEGY 1: Extract "from X to Y" with noise stripping ──────────────
    # Remove leading noise: "short route for", "tell me", "find", etc.
    cleaned = re.sub(
        r"^(short\s+route\s+for|short\s+rouet\s+for|find\s+(route|path)\s+for|"
        r"route\s+for|rouet\s+for|tell\s+me\s+(the\s+)?route\s+(from|for)|"
        r"what\s+is\s+the\s+(best\s+)?route\s+(from|for)|"
        r"how\s+to\s+(go|reach|travel|get)\s+(from\s+)?|"
        r"(best\s+)?(transport|route|way)\s+(from\s+|for\s+)?)\s*",
        "", text, flags=re.IGNORECASE
    ).strip()

    # Now try "from X to Y" or "X to Y" on the cleaned string
    patterns = [
        r"^\s*from\s+([a-zA-Z][a-zA-Z\s]{1,40}?)\s+to\s+([a-zA-Z][a-zA-Z\s]{1,40}?)(?:\s+.*)?$",
        r"^\s*([a-zA-Z][a-zA-Z\s]{1,40}?)\s+to\s+([a-zA-Z][a-zA-Z\s]{1,40}?)(?:\s+.*)?$",
    ]

    TRAILING_NOISE = {
        "best","route","path","direction","transport","travel","trip","way",
        "method","road","air","train","bus","flight","how","good","option",
        "and","what","is","the","by","via","or","safe","cheap","fast","quick",
        "fastest","cheapest","safest","convenient","comfortable","direct",
        "route","rouet","short","shortest","find","get","please","me","tell",
    }

    def clean_fragment(name: str) -> str:
        words = name.strip().rstrip(".,?!").split()
        while words and words[-1].lower() in TRAILING_NOISE:
            words.pop()
        while words and words[0].lower() in TRAILING_NOISE:
            words.pop(0)
        return " ".join(words).strip()

    for pat in patterns:
        m = re.match(pat, cleaned, re.IGNORECASE)
        if m:
            raw_orig = clean_fragment(m.group(1))
            raw_dest = clean_fragment(m.group(2))

            # Fuzzy-match both fragments to known cities
            orig_city = _fuzzy_find_city(raw_orig)
            dest_city = _fuzzy_find_city(raw_dest)

            # If fuzzy fails, try exact cleaned fragment as-is
            if not orig_city:
                orig_city = raw_orig.title() if raw_orig else ""
            if not dest_city:
                dest_city = raw_dest.title() if raw_dest else ""

            if orig_city and dest_city and orig_city.lower() != dest_city.lower():
                return orig_city, dest_city

    # ── STRATEGY 2: Scan entire query for ANY two cities with "to" between ──
    # This handles: "show me short rouet for ahmedabad to ujjan route"
    # by scanning every word-pair around "to"
    words = re.findall(r"[a-zA-Z]+(?:\s+[a-zA-Z]+)?", text)
    all_words = text.lower().split()

    # Find positions of "to"
    to_positions = [i for i, w in enumerate(all_words) if w == "to"]
    for to_pos in to_positions:
        # Try 1, 2, 3 words before and after "to"
        for before_len in [3, 2, 1]:
            for after_len in [3, 2, 1]:
                start = max(0, to_pos - before_len)
                orig_frag = " ".join(all_words[start:to_pos])
                end = min(len(all_words), to_pos + 1 + after_len)
                dest_frag = " ".join(all_words[to_pos + 1:end])

                orig_city = _fuzzy_find_city(orig_frag)
                dest_city = _fuzzy_find_city(dest_frag)

                if orig_city and dest_city and orig_city.lower() != dest_city.lower():
                    return orig_city, dest_city

    return "", ""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GEOCODING — BULLETPROOF MULTI-API STRATEGY
#  Handles: any city, area, society, tourist spot, landmark, country
#  APIs tried: Nominatim → Photon → OpenCage (free) → Wikipedia REST
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VERIFIED COORDINATES — instant lookup, zero API calls, Google-Maps verified
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VERIFIED_COORDS = {
    # Gujarat cities & pilgrimage
    "ahmedabad":(23.0225,72.5714),"surat":(21.1702,72.8311),
    "vadodara":(22.3072,73.1812),"rajkot":(22.3039,70.8022),
    "gandhinagar":(23.2156,72.6369),"bhavnagar":(21.7645,72.1519),
    "jamnagar":(22.4707,70.0577),"junagadh":(21.5222,70.4579),
    "anand":(22.5645,72.9289),"mehsana":(23.5880,72.3693),
    "ambaji":(24.3333,72.8500),"somnath":(20.8880,70.4010),
    "dwarka":(22.2394,68.9678),"palitana":(21.5236,71.8197),
    "girnar":(21.5197,70.5064),"saputara":(20.5766,73.7527),
    "gir":(21.1243,70.8242),"kevadia":(21.8381,73.7172),
    "statue of unity":(21.8381,73.7197),"lothal":(22.5234,72.2510),
    "modhera":(23.5832,72.1303),"bhuj":(23.2420,69.6669),
    "mandvi":(22.8269,69.3534),"diu":(20.7144,70.9874),
    "rani ki vav":(23.8582,72.1014),"rann of kutch":(23.7337,69.7470),
    "science city ahmedabad":(23.0367,72.5549),
    "kankaria lake":(22.9918,72.6085),
    "sabarmati ashram":(23.0600,72.5800),
    "adalaj stepwell":(23.1679,72.5802),
    # Rajasthan
    "jaipur":(26.9124,75.7873),"jodhpur":(26.2389,73.0243),
    "udaipur":(24.5854,73.7125),"jaisalmer":(26.9157,70.9083),
    "pushkar":(26.4898,74.5511),"mount abu":(24.5926,72.7156),
    "chittorgarh":(24.8887,74.6269),"ranthambore":(26.0173,76.5026),
    # Maharashtra
    "mumbai":(19.0760,72.8777),"pune":(18.5204,73.8567),
    "nagpur":(21.1458,79.0882),"nashik":(19.9975,73.7898),
    "lonavala":(18.7481,73.4072),"alibag":(18.6484,72.8724),
    "ajanta caves":(20.5519,75.7033),"ellora caves":(20.0269,75.1780),
    # Delhi / UP / MP
    "delhi":(28.6139,77.2090),"new delhi":(28.6139,77.2090),
    "agra":(27.1767,78.0081),"varanasi":(25.3176,82.9739),
    "lucknow":(26.8467,80.9462),"prayagraj":(25.4358,81.8463),
    "mathura":(27.4924,77.6737),"vrindavan":(27.5796,77.6964),
    "khajuraho":(24.8524,79.9199),"bhopal":(23.2599,77.4126),
    "indore":(22.7196,75.8577),"ujjain":(23.1765,75.7885),
    "gwalior":(26.2183,78.1828),
    # Karnataka / Tamil Nadu / Kerala
    "bengaluru":(12.9716,77.5946),"bangalore":(12.9716,77.5946),
    "mysore":(12.2958,76.6394),"hampi":(15.3350,76.4600),
    "coorg":(12.3375,75.8069),"mangalore":(12.8698,74.8426),
    "chennai":(13.0827,80.2707),"madurai":(9.9252,78.1198),
    "ooty":(11.4102,76.6950),"kodaikanal":(10.2381,77.4892),
    "meenakshi temple":(9.9195,78.1193),
    "kochi":(9.9312,76.2673),"munnar":(10.0889,77.0595),
    "alleppey":(9.4981,76.3388),"varkala":(8.7378,76.7164),
    "thiruvananthapuram":(8.5241,76.9366),
    # West Bengal / Odisha / Andhra
    "kolkata":(22.5726,88.3639),"darjeeling":(27.0360,88.2627),
    "puri":(19.8134,85.8315),"konark":(19.8876,86.0946),
    "bhubaneswar":(20.2961,85.8245),
    "hyderabad":(17.3850,78.4867),"visakhapatnam":(17.6868,83.2185),
    "tirupati":(13.6288,79.4192),
    # Punjab / Himachal / Uttarakhand
    "amritsar":(31.6340,74.8723),"golden temple":(31.6200,74.8765),
    "chandigarh":(30.7333,76.7794),"shimla":(31.1048,77.1734),
    "manali":(32.2396,77.1887),"dharamshala":(32.2190,76.3234),
    "dalhousie":(32.5356,75.9820),"kasauli":(30.9007,76.9698),
    "mussoorie":(30.4598,78.0664),"dehradun":(30.3165,78.0322),
    "rishikesh":(30.0869,78.2676),"haridwar":(29.9457,78.1642),
    "nainital":(29.3803,79.4636),
    # Goa / Andaman
    "panaji":(15.4909,73.8278),"goa":(15.2993,74.1240),
    "calangute":(15.5440,73.7552),"baga":(15.5561,73.7517),
    # Jammu & Kashmir / Ladakh
    "srinagar":(34.0837,74.7973),"leh":(34.1526,77.5771),
    "ladakh":(34.1526,77.5771),"pahalgam":(34.0161,75.3150),
    "gulmarg":(34.0484,74.3805),"sonamarg":(34.3026,75.2938),
    # Northeast
    "gangtok":(27.3389,88.6065),"shillong":(25.5788,91.8933),
    "guwahati":(26.1445,91.7362),"kaziranga":(26.6772,93.3700),
    "tawang":(27.5859,91.8648),
    # Bihar
    "patna":(25.5941,85.1376),"bodh gaya":(24.6961,84.9911),
    # Key monuments / landmarks
    "taj mahal":(27.1751,78.0421),"agra fort":(27.1800,78.0216),
    "india gate":(28.6129,77.2295),
    "gateway of india":(18.9220,72.8347),
    "akshardham":(28.6127,77.2773),
    "hawa mahal":(26.9239,75.8267),
    "qutub minar":(28.5245,77.1855),
    "red fort":(28.6562,77.2410),
    "mysore palace":(12.3052,76.6552),
}

def _is_india(loc_lower: str) -> bool:
    """Return True if location string appears to be in India.
    Handles: city names, state names, society/area/locality keywords,
             Indian pincodes (6-digit), and common address suffixes.
    """
    # Direct India keywords
    INDIA_WORDS = {
        # Address-type words common in Indian addresses
        "nagar","colony","society","chowk","chokdi","wadi","pura","gaon",
        "taluka","tehsil","mandal","ward","sector","phase","plot","flat",
        "township","enclave","vihar","kunj","marg","road","street","lane",
        "bazaar","bazar","market","gali","mohalla","peth","wada","pada",
        "nagara","pur","puram","palli","patna","khand","vatika","residency",
        "heights","garden","park","layout","extension","annex","block",
        # State names
        "gujarat","rajasthan","maharashtra","karnataka","tamilnadu",
        "tamil","kerala","punjab","haryana","india","bharat","indian",
        "uttarakhand","himachal","jharkhand","chhattisgarh","telangana",
        "andhra","odisha","assam","manipur","meghalaya","mizoram","nagaland",
        "tripura","sikkim","arunachal","goa","bihar","up","mp","wb","ap",
    }
    GLOBAL_EXCL = {
        "paris","london","new york","tokyo","dubai","singapore","bangkok",
        "sydney","rome","barcelona","amsterdam","berlin","toronto",
        "los angeles","san francisco","chicago","miami","las vegas",
        "istanbul","cairo","cape town","beijing","shanghai","hong kong",
        "seoul","kuala lumpur","jakarta","karachi","lahore","colombo",
        "kathmandu","muscat","riyadh","abu dhabi","doha","athens",
        "lisbon","vienna","zurich","geneva","brussels","stockholm",
        "oslo","copenhagen","moscow","nairobi","rio de janeiro",
    }
    words = set(loc_lower.split())
    # Check 6-digit pincode (all Indian pincodes are 6 digits)
    if re.search(r'\b[1-9][0-9]{5}\b', loc_lower):
        return True
    if words & INDIA_WORDS:
        return True
    if any(c in loc_lower for c in GLOBAL_EXCL):
        return False
    india_cities = {c for c in KNOWN_CITIES if c not in GLOBAL_EXCL}
    return any(c == loc_lower or c in loc_lower for c in india_cities)


@st.cache_data(ttl=86400, show_spinner=False)
def geocode_any(location: str) -> tuple:
    """
    Google Maps-level geocoder for ANY Indian address:
    city / town / village / society / area / locality / landmark / pincode

    Pipeline:
      M1 — VERIFIED_COORDS    instant dict for 250+ verified places
      M2 — Address parser      splits "Bodakdev, Ahmedabad" → structured query
      M3 — OpenCage API        commercial-grade, best for societies & localities
      M4 — Nominatim (OSM)     structured + free-text, score-ranked
      M5 — Photon              different OSM index
      M6 — Wikipedia REST      final safety net for named places
    """
    import requests
    HEADERS = {"User-Agent": "ATDF-GeoAny/4.0 (atdf@gmail.com)"}

    loc = location.strip().rstrip(".,?!")
    if not loc:
        return 0.0, 0.0
    loc_lower = loc.lower()

    # ── M1: Hardcoded verified coords (instant, zero API calls) ──────────────
    if loc_lower in VERIFIED_COORDS:
        return VERIFIED_COORDS[loc_lower]

    india = _is_india(loc_lower)

    # ── Address parser: extract city/state context from compound queries ──────
    # Handles: "Bodakdev Ahmedabad", "Satellite Area, Ahmedabad, Gujarat",
    #          "Vastrapur Lake Ahmedabad", "Connaught Place Delhi", etc.
    CITY_LIST = sorted(VERIFIED_COORDS.keys(), key=len, reverse=True)
    STATE_MAP  = {
        "gujarat":["ahmedabad","surat","vadodara","rajkot","gandhinagar"],
        "rajasthan":["jaipur","jodhpur","udaipur","jaisalmer"],
        "maharashtra":["mumbai","pune","nagpur","nashik"],
        "karnataka":["bangalore","bengaluru","mysore"],
        "tamilnadu":["chennai","madurai","coimbatore"],
        "kerala":["kochi","thiruvananthapuram","kozhikode"],
        "delhi":["delhi","new delhi"],
        "up":["lucknow","agra","varanasi","kanpur"],
        "mp":["bhopal","indore","gwalior"],
        "westbengal":["kolkata"],
        "telangana":["hyderabad"],
        "andhra":["visakhapatnam","vijayawada"],
        "punjab":["amritsar","chandigarh","ludhiana"],
        "himachal":["shimla","manali","dharamshala"],
        "uttarakhand":["dehradun","haridwar","rishikesh"],
        "goa":["panaji","goa"],
        "jharkhand":["ranchi","jamshedpur"],
        "odisha":["bhubaneswar","puri"],
        "assam":["guwahati"],
        "jk":["srinagar","jammu","leh"],
    }

    # Detect if loc contains a known city name as context
    detected_city  = ""
    detected_state = ""
    for city in CITY_LIST:
        if city in loc_lower and city != loc_lower:
            detected_city = city
            break
    for state, cities in STATE_MAP.items():
        if state in loc_lower or any(c in loc_lower for c in cities):
            detected_state = state
            if not detected_city:
                for c in cities:
                    if c in loc_lower:
                        detected_city = c
                        break
            break

    # Build the locality part (remove the city/state suffix for cleaner search)
    locality = loc
    if detected_city and detected_city in loc_lower:
        # Keep full string for API — just note the city for structured queries
        pass

    # ── M2 + M3: OpenCage — best for society/area/locality level ────────────
    # Sends both structured (with city context) and free-text queries
    if OPENCAGE_API_KEY:
        oc_queries = []

        # Structured query first if we detected a city context
        if detected_city:
            oc_queries.append(f"{loc}, {detected_city.title()}, India")
        if india:
            oc_queries.append(f"{loc}, India")
        oc_queries.append(loc)

        for q in list(dict.fromkeys(oc_queries)):   # dedupe
            try:
                params = {
                    "q":              q,
                    "key":            OPENCAGE_API_KEY,
                    "limit":          5,
                    "no_annotations": 1,
                    "language":       "en",
                    "min_confidence": 3,   # 1-10; 3+ filters junk results
                }
                if india:
                    params["countrycode"] = "in"
                r = requests.get(
                    "https://api.opencagedata.com/geocode/v1/json",
                    params=params, timeout=8,
                )
                if r.status_code == 200:
                    results = r.json().get("results", [])
                    # Pick highest-confidence result that contains India
                    for res in results:
                        comp = res.get("components", {})
                        country = comp.get("country_code", "").lower()
                        conf    = res.get("confidence", 0)
                        # For India queries accept only Indian results
                        if india and country not in ("in", ""):
                            continue
                        if conf >= 3:
                            geo = res["geometry"]
                            return float(geo["lat"]), float(geo["lng"])
                    # Fallback: take first result regardless of confidence
                    if results:
                        geo = results[0]["geometry"]
                        return float(geo["lat"]), float(geo["lng"])
            except Exception:
                pass

    # ── M4: Nominatim structured + free-text ─────────────────────────────────
    # For society/area queries, Nominatim works best with structured params
    nom_queries = []
    if detected_city:
        nom_queries.append({
            "q": loc,
            "city": detected_city.title(),
            "country": "India",
            "format": "json", "limit": 5,
            "addressdetails": 1, "accept-language": "en",
        })
    if india:
        nom_queries.append({
            "q": f"{loc}, India",
            "format": "json", "limit": 5,
            "addressdetails": 1, "accept-language": "en",
        })
    nom_queries.append({
        "q": loc,
        "format": "json", "limit": 5,
        "addressdetails": 1, "accept-language": "en",
    })

    query_words = {w.lower() for w in loc.split() if len(w) > 2}
    for params in nom_queries:
        try:
            r = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params=params, headers=HEADERS, timeout=8,
            )
            if r.status_code == 200:
                results = r.json()
                if results:
                    best, best_score = None, -1
                    for res in results:
                        disp  = res.get("display_name", "").lower()
                        score = sum(1 for w in query_words if w in disp)
                        # Bonus score if result is in India
                        if "india" in disp:
                            score += 1
                        # Bonus if detected city matches result
                        if detected_city and detected_city in disp:
                            score += 2
                        if score > best_score:
                            best_score, best = score, res
                    if best:
                        return float(best["lat"]), float(best["lon"])
        except Exception:
            pass

    # ── M5: Photon — different OSM index ─────────────────────────────────────
    photon_queries = []
    if detected_city:
        photon_queries.append(f"{loc} {detected_city} India")
    photon_queries.append(f"{loc} India" if india else loc)

    for pq in photon_queries:
        try:
            r = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": pq, "limit": 3, "lang": "en"},
                headers=HEADERS, timeout=8,
            )
            if r.status_code == 200:
                features = r.json().get("features", [])
                for feat in features:
                    props = feat.get("properties", {})
                    country = props.get("country", "").lower()
                    # For India queries, skip non-India results
                    if india and "india" not in country and country:
                        continue
                    c = feat["geometry"]["coordinates"]
                    return float(c[1]), float(c[0])
        except Exception:
            pass

    # ── M6: Wikipedia REST — for named places/landmarks ───────────────────────
    wiki_variants = [loc]
    if detected_city:
        wiki_variants.append(f"{loc} {detected_city}")
    wiki_variants += [f"{loc} India", f"{loc}, India"]

    for variant in wiki_variants:
        try:
            r = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/"
                f"{variant.strip().replace(' ','_')}",
                headers=HEADERS, timeout=6,
            )
            if r.status_code == 200:
                coord = r.json().get("coordinates", {})
                lat, lon = coord.get("lat", 0), coord.get("lon", 0)
                if lat and lon:
                    return float(lat), float(lon)
        except Exception:
            pass

    return 0.0, 0.0


@st.cache_data(ttl=86400, show_spinner=False)
def geocode_place(place_name: str) -> tuple:
    """
    Multi-strategy geocoder for named places (tourist spots, landmarks, cities).
    Wraps geocode_any with additional Wikipedia OpenSearch fallback.
    """
    import requests

    HEADERS = {"User-Agent": "ATDF-RouteBot/2.0"}

    # Try geocode_any first (handles most cases)
    lat, lon = geocode_any(place_name)
    if lat and lon:
        return lat, lon

    # Wikipedia OpenSearch → resolve best title → get coordinates
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": place_name,
                    "limit": 5, "namespace": 0, "format": "json"},
            headers=HEADERS, timeout=6
        )
        if r.status_code == 200:
            titles = r.json()[1] if len(r.json()) > 1 else []
            for title in titles[:3]:
                try:
                    enc = title.strip().replace(" ", "_")
                    r2  = requests.get(
                        f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc}",
                        headers=HEADERS, timeout=5
                    )
                    if r2.status_code == 200:
                        coord = r2.json().get("coordinates", {})
                        lat, lon = coord.get("lat", 0), coord.get("lon", 0)
                        if lat and lon:
                            return float(lat), float(lon)
                except Exception:
                    pass
    except Exception:
        pass

    return 0.0, 0.0


@st.cache_data(ttl=3600, show_spinner=False)
def get_osrm_route(orig_lat: float, orig_lon: float,
                   dest_lat: float, dest_lon: float) -> dict:
    """
    COMBINATION router: ORS (accurate) → OSRM (free fallback)

    Method A — OpenRouteService (ORS):
      • Uses a richer OSM road graph than OSRM — better for India's
        state highways, toll roads, NH bypasses
      • Returns actual turn-by-turn step count
      • FREE: 2,000 routes/day — sign up at openrouteservice.org/dev

    Method B — OSRM (fallback, unlimited, no key):
      • Public server, always available
      • Good enough for major cities and highways

    Why both?  ORS gives Google Maps-level road accuracy for India;
    OSRM ensures the map never breaks even without a key.
    """
    import requests

    # ── METHOD A: OpenRouteService ────────────────────────────────────────────
    if ORS_API_KEY:
        try:
            r = requests.post(
                "https://api.openrouteservice.org/v2/directions/driving-car/geojson",
                json={"coordinates": [[orig_lon, orig_lat], [dest_lon, dest_lat]],
                      "instructions": True, "units": "km"},
                headers={"Authorization": ORS_API_KEY,
                         "Content-Type": "application/json"},
                timeout=12,
            )
            if r.status_code == 200:
                feat    = r.json()["features"][0]
                props   = feat["properties"]["summary"]
                coords  = [[c[1], c[0]] for c in feat["geometry"]["coordinates"]]
                dist_km = round(props["distance"], 1)
                hrs     = props["duration"] / 3600
                segs    = feat["properties"].get("segments", [])
                steps   = sum(len(s.get("steps", [])) for s in segs)
                return {
                    "coords":       coords,
                    "distance_km":  dist_km,
                    "duration_min": round(hrs * 1.2, 1),
                    "duration_max": round(hrs * 1.5, 1),
                    "duration_hr":  round(hrs * 1.35, 1),
                    "steps":        steps,
                    "source":       "ORS ✓",
                }
        except Exception:
            pass

    # ── METHOD B: OSRM fallback — always free, no key needed ─────────────────
    try:
        r = requests.get(
            f"http://router.project-osrm.org/route/v1/driving/"
            f"{orig_lon},{orig_lat};{dest_lon},{dest_lat}"
            f"?overview=full&geometries=geojson&steps=false",
            timeout=12,
        )
        if r.status_code == 200:
            data = r.json()
            if data.get("code") == "Ok" and data.get("routes"):
                route   = data["routes"][0]
                coords  = [[c[1], c[0]] for c in route["geometry"]["coordinates"]]
                dist_km = round(route["distance"] / 1000, 1)
                hrs     = route["duration"] / 3600
                return {
                    "coords":       coords,
                    "distance_km":  dist_km,
                    "duration_min": round(hrs * 1.3, 1),
                    "duration_max": round(hrs * 1.6, 1),
                    "duration_hr":  round(hrs * 1.4, 1),
                    "steps":        0,
                    "source":       "OSRM",
                }
    except Exception:
        pass

    return None


def render_route_map(origin: str, destination: str, df: pd.DataFrame):
    """
    Render Folium route map between any two places.
    Uses geocode_any() which now handles cities, areas, tourist spots, countries.
    """
    try:
        import folium
        from streamlit_folium import st_folium

        st.markdown(
            f'<div style="font-size:0.88rem;font-weight:700;color:#e2e6f0;'
            f'margin:14px 0 8px 0;">🗺️ Route: {origin} → {destination}</div>',
            unsafe_allow_html=True
        )

        user_loc = st.session_state.get("user_live_location")
        GPS_KEYWORDS = {
            "my location", "current location", "here", "me",
            "my place", "from here", "i am here", "my current location",
            "present location", "where i am", "my position"
        }
        use_gps_origin = bool(
            user_loc and origin.lower().strip() in GPS_KEYWORDS
        )

        orig_lat, orig_lon = 0.0, 0.0
        dest_lat, dest_lon = 0.0, 0.0

        if use_gps_origin:
            orig_lat, orig_lon = user_loc["lat"], user_loc["lon"]
        else:
            # Try CSV dataset first
            orig_row = df[df["Place_Name"].str.lower() == origin.lower()].head(1)
            if len(orig_row):
                orig_lat = float(orig_row.iloc[0].get("Latitude", 0) or 0)
                orig_lon = float(orig_row.iloc[0].get("Longitude", 0) or 0)

            # Use bulletproof geocoder
            if not (orig_lat and orig_lon):
                orig_lat, orig_lon = geocode_any(origin)

            # GPS fallback only if all geocoding fails
            if not (orig_lat and orig_lon) and user_loc:
                orig_lat, orig_lon = user_loc["lat"], user_loc["lon"]
                use_gps_origin = True

        # Destination geocoding
        dest_row = df[df["Place_Name"].str.lower() == destination.lower()].head(1)
        if len(dest_row):
            dest_lat = float(dest_row.iloc[0].get("Latitude", 0) or 0)
            dest_lon = float(dest_row.iloc[0].get("Longitude", 0) or 0)
        if not (dest_lat and dest_lon):
            dest_lat, dest_lon = geocode_any(destination)

        if not (orig_lat and orig_lon and dest_lat and dest_lon):
            st.warning(
                f"⚠️ Could not locate: **{origin}** or **{destination}**. "
                f"Try using the full city name (e.g. 'Ujjain' instead of 'Ujjan')."
            )
            return

        # Get OSRM route
        route_data = get_osrm_route(orig_lat, orig_lon, dest_lat, dest_lon)

        # Auto-zoom from haversine distance
        import math
        def _hav(la1, lo1, la2, lo2):
            R = 6371
            dlat = math.radians(la2 - la1)
            dlon = math.radians(lo2 - lo1)
            a = math.sin(dlat/2)**2 + math.cos(math.radians(la1)) * math.cos(math.radians(la2)) * math.sin(dlon/2)**2
            return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

        dist_km = _hav(orig_lat, orig_lon, dest_lat, dest_lon)
        if dist_km < 20:       auto_zoom = 12
        elif dist_km < 50:     auto_zoom = 10
        elif dist_km < 150:    auto_zoom = 9
        elif dist_km < 400:    auto_zoom = 8
        elif dist_km < 800:    auto_zoom = 7
        elif dist_km < 2000:   auto_zoom = 5
        elif dist_km < 5000:   auto_zoom = 4
        else:                  auto_zoom = 3

        mid_lat = (orig_lat + dest_lat) / 2
        mid_lon = (orig_lon + dest_lon) / 2

        m = folium.Map(location=[mid_lat, mid_lon], zoom_start=auto_zoom, tiles=None)

        # ── 4 tile layers: Street / Light / Dark / Satellite ─────────────────
        folium.TileLayer(
            "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr='© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
            name="🗺️ Street", max_zoom=19,
        ).add_to(m)
        folium.TileLayer(
            "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
            attr='© OSM © CARTO', name="☀️ Light", max_zoom=20,
        ).add_to(m)
        folium.TileLayer(
            "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
            attr='© OSM © CARTO', name="🌙 Dark", max_zoom=20,
        ).add_to(m)
        folium.TileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles © Esri", name="🛰️ Satellite", max_zoom=20,
        ).add_to(m)
        folium.LayerControl(position="topright", collapsed=False).add_to(m)

        m.fit_bounds(
            [[min(orig_lat, dest_lat), min(orig_lon, dest_lon)],
             [max(orig_lat, dest_lat), max(orig_lon, dest_lon)]],
            padding=[40, 40]
        )

        # Origin marker
        folium.Marker(
            location=[orig_lat, orig_lon],
            popup=folium.Popup(
                f"<div style='font-family:sans-serif;'>"
                f"<b style='color:#4cd97b;'>🟢 Origin</b><br>"
                f"<b>{origin}</b></div>", max_width=200),
            tooltip=f"🟢 Start: {origin}",
            icon=folium.Icon(color="green", icon="play", prefix="fa")
        ).add_to(m)

        # Destination marker
        folium.Marker(
            location=[dest_lat, dest_lon],
            popup=folium.Popup(
                f"<div style='font-family:sans-serif;'>"
                f"<b style='color:#e05c5c;'>🔴 Destination</b><br>"
                f"<b>{destination}</b></div>", max_width=200),
            tooltip=f"🔴 End: {destination}",
            icon=folium.Icon(color="red", icon="flag", prefix="fa")
        ).add_to(m)

        # User live location dot
        if user_loc and not use_gps_origin:
            ulat, ulon = user_loc["lat"], user_loc["lon"]
            folium.Marker(
                location=[ulat, ulon],
                tooltip="📍 You are here",
                popup=folium.Popup("<b>📍 Your Location</b>", max_width=150),
                icon=folium.DivIcon(
                    html="""
                    <div style="position:relative;width:20px;height:20px;">
                      <div style="position:absolute;width:20px;height:20px;
                        border-radius:50%;background:#4cd97b;opacity:0.3;
                        animation:rpulse 1.5s infinite;"></div>
                      <div style="position:absolute;top:4px;left:4px;
                        width:12px;height:12px;border-radius:50%;
                        background:#4cd97b;border:2px solid #fff;"></div>
                    </div>
                    <style>
                      @keyframes rpulse {
                        0%{transform:scale(1);opacity:0.3}
                        70%{transform:scale(2.2);opacity:0}
                        100%{transform:scale(1);opacity:0}
                      }
                    </style>""",
                    icon_size=(20, 20), icon_anchor=(10, 10)
                )
            ).add_to(m)

        # Route polyline or dashed fallback
        if route_data and route_data["coords"]:
            folium.PolyLine(
                locations=route_data["coords"],
                color="#1a6eff", weight=6, opacity=0.4,
            ).add_to(m)
            folium.PolyLine(
                locations=route_data["coords"],
                color="#64c4ff", weight=3, opacity=0.95,
                tooltip=f"🛣️ {route_data['distance_km']} km  |  {route_data['duration_min']}-{route_data['duration_max']} hrs by road"
            ).add_to(m)
        else:
            folium.PolyLine(
                locations=[[orig_lat, orig_lon], [dest_lat, dest_lon]],
                color="#fcd97d", weight=2, opacity=0.7,
                dash_array="10",
                tooltip="✈️ No road route — approximate straight-line path"
            ).add_to(m)

        # Mid-point distance badge
        if route_data:
            folium.Marker(
                location=[mid_lat, mid_lon],
                icon=folium.DivIcon(
                    html=f"""<div style="
                        background:rgba(10,22,40,0.92);
                        border:1px solid rgba(100,196,255,0.4);
                        border-radius:8px;padding:5px 10px;
                        font-size:11px;color:#e2e6f0;
                        white-space:nowrap;font-weight:600;">
                        🛣️ {route_data['distance_km']} km &nbsp;|&nbsp;
                        ⏱️ {route_data['duration_min']}-{route_data['duration_max']} hrs
                    </div>""",
                    icon_size=(200, 36),
                    icon_anchor=(100, 18),
                )
            ).add_to(m)

        st_folium(m, use_container_width=True, height=420, returned_objects=[])

        # Info card below map
        if route_data:
            steps_badge = (
                f'<span style="background:rgba(168,85,247,0.1);color:#a855f7;'
                f'padding:2px 10px;border-radius:20px;font-size:0.78rem;">'
                f'🔀 {route_data["steps"]} turns</span> '
            ) if route_data.get("steps") else ""
            src_badge = (
                f'<span style="background:rgba(76,217,123,0.1);color:#4cd97b;'
                f'padding:2px 10px;border-radius:20px;font-size:0.78rem;">'
                f'📡 {route_data.get("source","OSRM")}</span>'
            )
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.03);'
                f'border:1px solid rgba(255,255,255,0.07);border-radius:12px;'
                f'padding:14px 18px;margin:8px 0;display:flex;gap:20px;flex-wrap:wrap;">'
                f'<span style="color:#4cd97b;font-size:0.82rem;">🟢 {origin}</span>'
                f'<span style="color:#5a6a8a;font-size:0.82rem;">→</span>'
                f'<span style="color:#e05c5c;font-size:0.82rem;">🔴 {destination}</span>'
                f'<span style="background:rgba(100,196,255,0.1);color:#64c4ff;'
                f'padding:2px 10px;border-radius:20px;font-size:0.78rem;">'
                f'🛣️ {route_data["distance_km"]} km</span>'
                f'<span style="background:rgba(252,217,125,0.1);color:#fcd97d;'
                f'padding:2px 10px;border-radius:20px;font-size:0.78rem;">'
                f'⏱️ {route_data["duration_min"]}–{route_data["duration_max"]} hrs (est.)</span>'
                f'{steps_badge}{src_badge}'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            # For intercontinental or no road routes, still show distance
            air_dist = round(dist_km, 1)
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.03);'
                f'border:1px solid rgba(255,255,255,0.07);border-radius:12px;'
                f'padding:14px 18px;margin:8px 0;display:flex;gap:20px;flex-wrap:wrap;">'
                f'<span style="color:#4cd97b;font-size:0.82rem;">🟢 {origin}</span>'
                f'<span style="color:#5a6a8a;font-size:0.82rem;">→</span>'
                f'<span style="color:#e05c5c;font-size:0.82rem;">🔴 {destination}</span>'
                f'<span style="background:rgba(252,217,125,0.1);color:#fcd97d;'
                f'padding:2px 10px;border-radius:20px;font-size:0.78rem;">'
                f'✈️ {air_dist} km (straight line — no road route available)</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        # Origin + Destination images
        st.markdown(
            '<div style="font-size:0.82rem;font-weight:700;color:#e2e6f0;'
            'margin:14px 0 8px 0;">📸 Origin &amp; Destination</div>',
            unsafe_allow_html=True
        )
        col_orig, col_dest = st.columns(2, gap="small")

        no_img_svg = (
            "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
            "width='400' height='180'%3E%3Crect width='400' height='180' "
            "fill='%230d1b2e'/%3E%3Ctext x='50%25' y='45%25' text-anchor='middle' "
            "font-size='30' fill='%23334155'%3E%F0%9F%8F%9B%3C/text%3E"
            "%3Ctext x='50%25' y='70%25' text-anchor='middle' font-size='12' "
            "fill='%23475569' font-family='sans-serif'%3EImage unavailable%3C/text%3E%3C/svg%3E"
        )

        def _place_image_card(col, place_name: str, label: str, border_color: str):
            p_row   = df[df["Place_Name"].str.lower() == place_name.lower()].head(1)
            p_state = str(p_row.iloc[0].get("Location_State","")) if len(p_row) else ""
            img_url = fetch_place_image(place_name, state=p_state)
            with col:
                if img_url:
                    st.markdown(
                        f'<div style="border-radius:10px;overflow:hidden;'
                        f'border:1px solid {border_color}44;">'
                        f'<img src="{img_url}" '
                        f'onerror="this.onerror=null;this.src=\'{no_img_svg}\';" '
                        f'style="width:100%;height:180px;object-fit:cover;display:block;" '
                        f'alt="{place_name}"/>'
                        f'<div style="padding:8px 12px;background:rgba(0,0,0,0.3);">'
                        f'<span style="font-size:0.75rem;font-weight:700;'
                        f'color:{border_color};">{label}</span> '
                        f'<span style="font-size:0.8rem;color:#e2e6f0;font-weight:600;">'
                        f'{place_name}</span>'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div style="border-radius:10px;overflow:hidden;'
                        f'border:1px solid {border_color}44;height:180px;'
                        f'background:#0d1b2e;display:flex;align-items:center;'
                        f'justify-content:center;flex-direction:column;">'
                        f'<div style="font-size:2rem;">🏛️</div>'
                        f'<div style="font-size:0.8rem;color:#e2e6f0;margin-top:6px;">'
                        f'{place_name}</div>'
                        f'<div style="font-size:0.7rem;color:#3a4a68;margin-top:4px;">'
                        f'Image not available</div></div>',
                        unsafe_allow_html=True
                    )

        _place_image_card(col_orig, origin,      "🟢 Origin",      "#4cd97b")
        _place_image_card(col_dest, destination,  "🔴 Destination", "#e05c5c")

    except Exception as e:
        st.info(f"Route map unavailable: {e}")


# ── WIKIPEDIA / IMAGE HELPERS ─────────────────────────────────────────────────

PEXELS_API_KEY = "DhmS8B9jf2huwH8QbfQh6socBQQrs8r568FeYCw1yeThuhqZ2DLOg87m"

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_place_image(place_name: str, state: str = "", place_type: str = "") -> str:
    import requests

    HEADERS  = {"User-Agent": "ATDF-PlaceBot/2.0"}
    WIKI_API = "https://en.wikipedia.org/w/api.php"
    COMMONS  = "https://commons.wikimedia.org/w/api.php"

    state_c = state.strip()      if state      and state      not in ("", "—") else ""
    type_c  = place_type.strip() if place_type and place_type not in ("", "—") else ""

    _BAD = re.compile(
        r"(flag|logo|icon|coat|emblem|seal|locator|stub|map|"
        r"commons-logo|wikimedia|symbol|pictogram|\.svg|\.gif)",
        re.IGNORECASE,
    )
    def _ok(url: str) -> bool:
        return bool(url) and not _BAD.search(url)

    def _up(url: str) -> str:
        return re.sub(r"/\d+px-", "/800px-", url)

    # 1. Pexels
    if PEXELS_API_KEY and PEXELS_API_KEY != "YOUR_PEXELS_API_KEY":
        pexels_queries = [place_name]
        if state_c:
            pexels_queries.append(f"{place_name} {state_c}")
        pexels_queries += [f"{place_name} tourism", f"{place_name} landmark"]

        for q in pexels_queries:
            try:
                r = requests.get(
                    "https://api.pexels.com/v1/search",
                    headers={"Authorization": PEXELS_API_KEY},
                    params={"query": q, "per_page": 5, "orientation": "landscape"},
                    timeout=7,
                )
                if r.status_code == 200:
                    for photo in r.json().get("photos", []):
                        src = photo.get("src") or {}
                        url = src.get("large2x") or src.get("large") or src.get("original", "")
                        if url:
                            return url
            except Exception:
                pass

    def _wiki_rest(title: str) -> str:
        try:
            enc = title.strip().replace(" ", "_")
            r = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc}",
                headers=HEADERS, timeout=6,
            )
            if r.status_code == 200:
                data = r.json()
                if data.get("type") == "disambiguation":
                    return ""
                url = (data.get("originalimage") or {}).get("source", "") or \
                      (data.get("thumbnail")     or {}).get("source", "")
                if _ok(url):
                    return _up(url)
        except Exception:
            pass
        return ""

    def _wiki_pageimages(title: str) -> str:
        try:
            r = requests.get(
                WIKI_API,
                params={"action": "query", "titles": title,
                        "prop": "pageimages", "pithumbsize": 800,
                        "pilimit": 1, "format": "json"},
                headers=HEADERS, timeout=6,
            )
            if r.status_code == 200:
                for page in r.json().get("query", {}).get("pages", {}).values():
                    url = (page.get("thumbnail") or {}).get("source", "")
                    if _ok(url):
                        return _up(url)
        except Exception:
            pass
        return ""

    def _wiki_try(title: str) -> str:
        return _wiki_rest(title) or _wiki_pageimages(title)

    def _opensearch(q: str, limit: int = 5) -> list:
        try:
            r = requests.get(
                WIKI_API,
                params={"action": "opensearch", "search": q,
                        "limit": limit, "namespace": 0, "format": "json"},
                headers=HEADERS, timeout=6,
            )
            if r.status_code == 200:
                res = r.json()
                return res[1] if len(res) > 1 else []
        except Exception:
            pass
        return []

    wiki_queries = [place_name]
    if state_c:
        wiki_queries.append(f"{place_name} {state_c}")
    wiki_queries.append(f"{place_name} India")
    wiki_queries.append(f"{place_name} tourism")
    wiki_queries.append(f"{place_name} landmark")
    if type_c:
        wiki_queries.append(f"{place_name} {type_c}")

    seen = set()
    for q in wiki_queries:
        for title in _opensearch(q, limit=5):
            key = title.lower()
            if key in seen:
                continue
            seen.add(key)
            img = _wiki_try(title)
            if img:
                return img

    # Wikimedia Commons last resort
    commons_queries = [
        f"{place_name} {state_c} tourism landscape".strip(),
        f"{place_name} tourism travel",
    ]
    for cq in commons_queries:
        try:
            r = requests.get(
                COMMONS,
                params={"action": "query", "generator": "search",
                        "gsrnamespace": 6, "gsrsearch": cq,
                        "gsrlimit": 15, "prop": "imageinfo",
                        "iiprop": "url|mime", "iiurlwidth": 800, "format": "json"},
                headers=HEADERS, timeout=8,
            )
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                for page in sorted(pages.values(),
                                   key=lambda p: p.get("pageid", 0), reverse=True):
                    ii   = (page.get("imageinfo") or [{}])[0]
                    mime = ii.get("mime", "")
                    url  = ii.get("thumburl", "") or ii.get("url", "")
                    if mime.startswith("image/") and "svg" not in mime and _ok(url):
                        return url
        except Exception:
            pass

    return ""


@st.cache_data(ttl=3600, show_spinner=False)
def wiki_summary(place_name: str, sentences: int = 5) -> str:
    try:
        import wikipedia
        wikipedia.set_lang("en")
        summary = wikipedia.summary(place_name, sentences=sentences, auto_suggest=True)
        bullets = [s.strip() for s in summary.split(".") if len(s.strip()) > 20][:sentences]
        return "\n".join([f"• {b}." for b in bullets])
    except Exception:
        return ""


# ── ML HELPERS ────────────────────────────────────────────────────────────────

def encode_row(row):
    SEASON_MAP  = {"Winter":0,"Spring":1,"Summer":2,"Monsoon":3,"Autumn":4,"Fall":4}
    MONTH_ORDER = ['January','February','March','April','May','June',
                   'July','August','September','October','November','December']
    DAY_MAP     = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,
                   "Friday":4,"Saturday":5,"Sunday":6}
    out = dict(row)
    out["Season_Num"]     = SEASON_MAP.get(str(row.get("Season","")),2)
    out["Month_Num"]      = {m:i+1 for i,m in enumerate(MONTH_ORDER)}.get(str(row.get("Month","")),6)
    out["Day_Num"]        = DAY_MAP.get(str(row.get("Day_of_Week","")),0)
    out["Is_Weekend_Num"] = 1 if row.get("Is_Weekend")=="Yes" else 0
    out["Airport_Num"]    = 1 if row.get("Airport_Within_50km")=="Yes" else 0
    out["Railway_Num"]    = 1 if row.get("Railway_Available")=="Yes" else 0
    out["Place_Age"]      = 2025 - int(row.get("Establishment_Year",1990) or 1990)
    for col in ["Place_Type","Zone","Weather_Type","Tourist_Type","Accessibility","Location_State"]:
        out[f"{col}_Enc"] = 0
    return out


def build_ml_context(place_name: str, df: pd.DataFrame) -> dict:
    ctx = {
        "crowd":      "Medium",
        "visitors":   200,
        "risk":       "✅ Normal",
        "similar":    [],
        "nearby":     [],
        "place_data": {},
        "in_dataset": False,
    }

    row = df[df["Place_Name"] == place_name].head(1)
    if not len(row):
        return ctx

    ctx["in_dataset"] = True
    r   = row.iloc[0]
    enc = encode_row(r.to_dict())

    try:
        from ml_models.rf_classifier import predict_crowd_level, predict_crowd_proba
        ctx["crowd"]       = predict_crowd_level(enc)
        ctx["crowd_proba"] = predict_crowd_proba(enc)
    except Exception:
        pass

    try:
        from ml_models.rf_regressor import predict_visitors
        ctx["visitors"] = int(predict_visitors(enc))
    except Exception:
        pass

    try:
        from ml_models.isolation_forest import check_anomaly
        res = check_anomaly({
            "Visitors_Count": float(r.get("Visitors_Count", 200)),
            "Revenue":        float(r.get("Revenue", 0)),
            "Ticket_Price":   float(r.get("Ticket_Price", 0)),
            "Avg_AQI":        float(r.get("Avg_AQI", 100)),
            "Avg_Rainfall_mm":float(r.get("Avg_Rainfall_mm", 50)),
            "Avg_Temperature":float(r.get("Avg_Temperature", 28)),
            "Google_Rating":  float(r.get("Google_Rating", 4.3)),
        })
        ctx["risk"] = res["label"]
    except Exception:
        pass

    try:
        from ml_models.cosine_similarity import get_similar_places, get_nearby_places
        sims = get_similar_places(place_name, top_n=4)
        if len(sims):
            ctx["similar"] = sims[["Place_Name","Location_State","Similarity_Score"]].to_dict("records")
        lat = float(r.get("Latitude", 0)); lon = float(r.get("Longitude", 0))
        if lat and lon:
            nearby = get_nearby_places(lat, lon, radius_km=50, top_n=5)
            if len(nearby):
                ctx["nearby"] = nearby[["Place_Name","Location_State","Distance_km"]].to_dict("records")
    except Exception:
        pass

    ctx["place_data"] = {
        "state":       str(r.get("Location_State", "—")),
        "type":        str(r.get("Place_Type", "—")),
        "best_time":   str(r.get("Best_Time_to_Visit", "—")),
        "hotel_price": float(r.get("Avg_Hotel_Price", 0) or 0),
        "aqi_bucket":  str(r.get("AQI_Bucket", "—")),
        "rating":      float(r.get("Google_Rating", 4.3) or 4.3),
        "ticket":      float(r.get("Ticket_Price", 0) or 0),
        "best_tod":    str(r.get("Best_Time_of_Day", "—")),
        "lat":         float(r.get("Latitude", 0) or 0),
        "lon":         float(r.get("Longitude", 0) or 0),
    }
    return ctx


# ── CHAT PERSISTENCE ──────────────────────────────────────────────────────────

def save_chat(user_email, query, response, destination):
    row = {
        "User_Email":  user_email,
        "Timestamp":   datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Query":       query,
        "Response":    response[:300] + ("..." if len(response) > 300 else ""),
        "Destination": destination,
    }
    try:
        ensure_chat_csv()
        existing = pd.read_csv(SHARED_CHAT_CSV)
        updated  = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
        updated.to_csv(SHARED_CHAT_CSV, index=False)
    except Exception:
        pass


def load_chat_history(user_email: str) -> list:
    if not os.path.exists(SHARED_CHAT_CSV):
        return []
    try:
        hist = pd.read_csv(SHARED_CHAT_CSV)
        if hist.empty or "User_Email" not in hist.columns:
            return []
        hist = hist[hist["User_Email"].str.strip().str.lower() == user_email.strip().lower()]
        if hist.empty:
            return []
        hist = hist.sort_values("Timestamp", ascending=True)
        messages = []
        for _, r in hist.iterrows():
            messages.append({"role": "user",      "content": str(r.get("Query",    ""))})
            messages.append({"role": "assistant",  "content": str(r.get("Response",""))})
        return messages
    except Exception:
        return []


# ── GROQ RESPONSE ─────────────────────────────────────────────────────────────

def groq_response(query, place_name, ctx, api_key, wiki_summary="", nlp_meta=None):
    from groq import Groq
    client = Groq(api_key=api_key)

    nlp_meta    = nlp_meta or {}
    intents_str = ", ".join(nlp_meta.get("intents", ["general"]))
    tokens_str  = " | ".join(nlp_meta.get("tokens", []))
    in_dataset  = ctx.get("in_dataset", False)

    if in_dataset:
        similar_str = "\n".join([
            f"  - {s['Place_Name']} ({s['Location_State']}) — {s['Similarity_Score']:.1f}% similar"
            for s in ctx.get("similar", [])
        ]) or "  - No similar places found"

        nearby_str = "\n".join([
            f"  - {n['Place_Name']} ({n['Location_State']}) — {n['Distance_km']:.1f} km"
            for n in ctx.get("nearby", [])
        ]) or "  - No nearby places found"

        pd_str = json.dumps(ctx.get("place_data", {}), indent=2)

        ml_section = f"""
═══════════════════════════════════════════
ML MODEL OUTPUTS for {place_name}  [IN DATASET ✅]
═══════════════════════════════════════════
• RF Classifier   → Crowd Level   : {ctx['crowd']}
• RF Regressor    → Est. Visitors : {ctx['visitors']:,} visitors/day
• Isolation Forest → Risk Flag    : {ctx['risk']}
• Place Details:
{pd_str}

SIMILAR PLACES (Cosine Similarity):
{similar_str}

NEARBY PLACES within 50km (Haversine):
{nearby_str}
"""
        instructions = """
RESPONSE INSTRUCTIONS
═══════════════════════════════════════════
1. Tailor answer to PRIMARY INTENT from NLP.
2. Lead with the most relevant ML insight.
3. Always show crowd level with emoji: 🟢 Low | 🟡 Medium | 🔴 High | 🔴 Extreme
4. If Isolation Forest flags Anomaly, warn clearly.
5. Keep response concise (max 250 words).
"""
    else:
        ml_section = f"""
═══════════════════════════════════════════
ML MODEL OUTPUTS  [NOT IN DATASET ⚠️]
═══════════════════════════════════════════
This place is outside the Indian tourism dataset.
Answer entirely from your own knowledge + Wikipedia.
Do NOT mention crowd level predictions or ML models.
"""
        instructions = """
RESPONSE INSTRUCTIONS
═══════════════════════════════════════════
1. Answer from your own knowledge + Wikipedia.
2. Give a rich, helpful travel overview: best time, weather, activities, food, transport, safety, budget.
3. Be warm, conversational, and informative.
4. Keep response concise (max 300 words).
"""

    system = f"""You are AI Turium, an expert global travel assistant.

NLP ANALYSIS:
Detected Intents  : {intents_str}
Key Tokens        : {tokens_str}
Primary Intent    : {nlp_meta.get('primary_intent','general')}
{ml_section}
WIKIPEDIA KNOWLEDGE:
{wiki_summary or 'Not available — answer from your own knowledge.'}

{instructions}"""

    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": query},
        ],
        max_tokens=500,
        temperature=0.7,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            yield delta


# ── CACHED COORDINATE LOOKUP ──────────────────────────────────────────────────

@st.cache_data(ttl=86400, show_spinner=False)
def _get_wiki_coords(place_name: str) -> tuple:
    lat, lon = geocode_place(place_name)
    if lat and lon:
        return lat, lon
    return 20.5937, 78.9629


# ── RENDER PLACE IMAGE + MINI MAP ─────────────────────────────────────────────

def render_place_visual(place_name: str, df: pd.DataFrame, ctx: dict):
    try:
        import folium
        from streamlit_folium import st_folium
        CROWD_FOLIUM = {"Low":"green","Medium":"orange","High":"red","Extreme":"darkred"}

        in_dataset = ctx.get("in_dataset", False)
        pd_        = ctx.get("place_data", {})

        lat = pd_.get("lat", 0)
        lon = pd_.get("lon", 0)

        if not (lat and lon):
            lat, lon = _get_wiki_coords(place_name)

        st.markdown(
            f'<div style="font-size:0.88rem;font-weight:700;color:#e2e6f0;'
            f'margin:14px 0 8px 0;">📸 {place_name} — Photo & Location</div>',
            unsafe_allow_html=True
        )

        col_img, col_map = st.columns([1, 1.6], gap="small")

        with col_img:
            img_url = fetch_place_image(
                place_name,
                state      = pd_.get("state", ""),
                place_type = pd_.get("type",  ""),
            )

            crowd   = ctx.get("crowd", "Medium")
            cc      = {"Low":"#4cd97b","Medium":"#fcd97d",
                       "High":"#e05c5c","Extreme":"#a855f7"}.get(crowd, "#64c4ff")

            no_img_placeholder = (
                "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
                "width='400' height='210'%3E%3Crect width='400' height='210' "
                "fill='%230d1b2e'/%3E%3Ctext x='50%25' y='45%25' text-anchor='middle' "
                "font-size='36' fill='%23334155'%3E%F0%9F%8F%9B%3C/text%3E"
                "%3Ctext x='50%25' y='68%25' text-anchor='middle' font-size='13' "
                "fill='%23475569' font-family='sans-serif'%3EImage unavailable%3C/text%3E%3C/svg%3E"
            )

            place_type  = pd_.get('type', '—')
            place_state = pd_.get('state', '—')

            if img_url:
                if in_dataset:
                    crowd_badge = (
                        f'<span style="background:{cc}22;color:{cc};padding:2px 8px;'
                        f'border-radius:20px;font-size:0.72rem;font-weight:700;">&#128101; {crowd}</span>'
                    )
                    rating_badge = (
                        f'<span style="background:rgba(252,217,125,0.1);color:#fcd97d;'
                        f'padding:2px 8px;border-radius:20px;font-size:0.72rem;">'
                        f'&#11088; {pd_.get("rating", 4.3):.1f}</span>'
                    )
                else:
                    crowd_badge  = '<span style="background:rgba(100,196,255,0.15);color:#64c4ff;padding:2px 8px;border-radius:20px;font-size:0.72rem;">&#127760; Global</span>'
                    rating_badge = ""

                img_html = (
                    f'<div style="border-radius:12px;overflow:hidden;'
                    f'border:1px solid rgba(255,255,255,0.08);background:rgba(255,255,255,0.03);">'
                    f'<img src="{img_url}" '
                    f'onerror="this.onerror=null;this.src=\'{no_img_placeholder}\';" '
                    f'style="width:100%;height:210px;object-fit:cover;display:block;" alt="{place_name}"/>'
                    f'<div style="padding:10px 12px;">'
                    f'<div style="font-size:0.82rem;font-weight:700;color:#e2e6f0;">{place_name}</div>'
                    f'<div style="font-size:0.74rem;color:#5a6a8a;margin-top:2px;">{place_type} &middot; {place_state}</div>'
                    f'<div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;">'
                    f'{crowd_badge}{rating_badge}'
                    f'</div></div></div>'
                )
                st.markdown(img_html, unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div style="border-radius:12px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);background:rgba(255,255,255,0.03);">'
                    f'<div style="height:210px;background:#0d1b2e;display:flex;flex-direction:column;'
                    f'align-items:center;justify-content:center;text-align:center;padding:20px;">'
                    f'<div style="font-size:2.5rem;margin-bottom:10px;">&#127963;</div>'
                    f'<div style="font-size:0.85rem;font-weight:700;color:#e2e6f0;">{place_name}</div>'
                    f'<div style="font-size:0.72rem;color:#3a4a68;margin-top:8px;">Image not available</div>'
                    f'</div>'
                    f'<div style="padding:10px 12px;">'
                    f'<div style="font-size:0.82rem;font-weight:700;color:#e2e6f0;">{place_name}</div>'
                    f'<div style="font-size:0.74rem;color:#5a6a8a;margin-top:2px;">{place_type} &middot; {place_state}</div>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

        with col_map:
            try:
                m = folium.Map(
                    location=[lat, lon], zoom_start=10, tiles=None
                )
                folium.TileLayer(
                    "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
                    attr='© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
                    name="🗺️ Street", max_zoom=19,
                ).add_to(m)
                folium.TileLayer(
                    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Tiles © Esri", name="🛰️ Satellite", max_zoom=20,
                ).add_to(m)
                folium.TileLayer(
                    "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
                    attr='© OSM © CARTO', name="🌙 Dark", max_zoom=20,
                ).add_to(m)
                folium.LayerControl(position="topright", collapsed=True).add_to(m)

                crowd = ctx.get("crowd", "Medium")
                popup_html = (
                    f"<b>{place_name}</b><br>"
                    f"Type: {pd_.get('type','—')}<br>"
                    f"RF Crowd: <b>{crowd}</b><br>"
                    f"⭐ {pd_.get('rating',4.3):.1f} | "
                    f"🎟️ ₹{pd_.get('ticket',0):.0f}<br>"
                    f"Best Time: {pd_.get('best_time','—')}"
                ) if in_dataset else f"<b>{place_name}</b>"

                folium.Marker(
                    location=[lat, lon],
                    popup=folium.Popup(popup_html, max_width=220),
                    tooltip=f"📍 {place_name}" + (f" — {crowd} crowd" if in_dataset else ""),
                    icon=folium.Icon(color="blue", icon="star", prefix="fa")
                ).add_to(m)

                user_loc = st.session_state.get("user_live_location")
                if user_loc:
                    ulat, ulon = user_loc["lat"], user_loc["lon"]
                    folium.Marker(
                        location=[ulat, ulon],
                        tooltip="📍 You are here",
                        popup=folium.Popup("<b>📍 Your Location</b>", max_width=150),
                        icon=folium.DivIcon(
                            html="""
                            <div style="position:relative;width:20px;height:20px;">
                              <div style="position:absolute;width:20px;height:20px;
                                border-radius:50%;background:#4cd97b;opacity:0.3;
                                animation:pulse 1.5s infinite;"></div>
                              <div style="position:absolute;top:4px;left:4px;
                                width:12px;height:12px;border-radius:50%;
                                background:#4cd97b;border:2px solid #fff;"></div>
                            </div>
                            <style>
                              @keyframes pulse {
                                0%{transform:scale(1);opacity:0.3}
                                70%{transform:scale(2.2);opacity:0}
                                100%{transform:scale(1);opacity:0}
                              }
                            </style>""",
                            icon_size=(20, 20), icon_anchor=(10, 10)
                        )
                    ).add_to(m)

                    try:
                        user_route = get_osrm_route(ulat, ulon, lat, lon)
                        if user_route and user_route["coords"]:
                            folium.PolyLine(
                                locations=user_route["coords"],
                                color="#1aff6e", weight=5, opacity=0.35,
                            ).add_to(m)
                            folium.PolyLine(
                                locations=user_route["coords"],
                                color="#4cd97b", weight=2.5, opacity=0.9,
                                tooltip=(
                                    f"📍 From your location: "
                                    f"{user_route['distance_km']} km  |  "
                                    f"{user_route['duration_min']}–{user_route['duration_max']} hrs"
                                )
                            ).add_to(m)
                            m.fit_bounds(
                                [[min(ulat, lat), min(ulon, lon)],
                                 [max(ulat, lat), max(ulon, lon)]],
                                padding=[30, 30]
                            )
                    except Exception:
                        pass

                if in_dataset:
                    for s in ctx.get("similar", []):
                        sim_row = df[df["Place_Name"] == s["Place_Name"]].head(1)
                        if not len(sim_row):
                            continue
                        slat = float(sim_row.iloc[0].get("Latitude", 0) or 0)
                        slon = float(sim_row.iloc[0].get("Longitude", 0) or 0)
                        if slat and slon:
                            folium.CircleMarker(
                                location=[slat, slon], radius=8,
                                color="#fcd97d", fill=True,
                                fill_color="#fcd97d", fill_opacity=0.85,
                                popup=folium.Popup(
                                    f"<b>{s['Place_Name']}</b><br>"
                                    f"{s.get('Location_State','')}<br>"
                                    f"Similarity: {s.get('Similarity_Score',0):.1f}%",
                                    max_width=180
                                ),
                                tooltip=f"🌟 Similar: {s['Place_Name']}"
                            ).add_to(m)

                    for n in ctx.get("nearby", []):
                        nb_row = df[df["Place_Name"] == n["Place_Name"]].head(1)
                        if not len(nb_row):
                            continue
                        nlat = float(nb_row.iloc[0].get("Latitude", 0) or 0)
                        nlon = float(nb_row.iloc[0].get("Longitude", 0) or 0)
                        if nlat and nlon:
                            nc = CROWD_FOLIUM.get(str(n.get("RF_Crowd","Medium")), "cadetblue")
                            folium.CircleMarker(
                                location=[nlat, nlon], radius=6,
                                color=nc, fill=True,
                                fill_color=nc, fill_opacity=0.75,
                                popup=f"{n['Place_Name']} — {n.get('Distance_km',0):.1f} km away",
                                tooltip=f"📍 {n['Place_Name']}"
                            ).add_to(m)

                    legend = """
                    <div style="position:fixed;bottom:16px;left:16px;z-index:1000;
                        background:rgba(10,22,40,0.88);
                        border:1px solid rgba(255,255,255,0.12);
                        border-radius:8px;padding:8px 12px;
                        font-size:11px;color:#e2e6f0;line-height:1.8;">
                        <b>Map Legend</b><br>
                        🔵 Searched place<br>
                        🟢 You are here<br>
                        🟡 Similar places<br>
                        🟢/🔴 Nearby (by crowd)
                    </div>"""
                    m.get_root().html.add_child(folium.Element(legend))

                st_folium(m, use_container_width=True, height=260, returned_objects=[])

            except Exception as e:
                st.info(f"Map unavailable: {e}")

    except Exception as e:
        st.info(f"Visual unavailable: {e}")


# ── MAIN SHOW FUNCTION ────────────────────────────────────────────────────────

def show():
    df         = load_data()
    kpi_css()
    user_email = st.session_state.get("user_email", "user@example.com")

    st.markdown('<div class="page-title">AI Travel Chatbot</div>', unsafe_allow_html=True)

    if "user_live_location" not in st.session_state:
        try:
            from streamlit_geolocation import streamlit_geolocation
            geo = streamlit_geolocation()
            if geo and geo.get("latitude") and geo.get("longitude"):
                st.session_state["user_live_location"] = {
                    "lat": float(geo["latitude"]),
                    "lon": float(geo["longitude"]),
                }
        except Exception:
            pass

    groq_key = GROQ_API_KEY

    all_places = sorted(df["Place_Name"].dropna().unique().tolist()) if "Place_Name" in df.columns else []

    msg_key = f"messages_{user_email}"
    if msg_key not in st.session_state:
        st.session_state[msg_key] = load_chat_history(user_email)
    if "messages" not in st.session_state or st.session_state.get("msg_owner") != user_email:
        st.session_state.messages   = st.session_state[msg_key]
        st.session_state.msg_owner = user_email

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask anything about any place — Taj Mahal, Eiffel Tower, Maldives, Ladakh…")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        nlp_meta = nlp_process(query)

        # ── ROUTE DETECTION — runs with new fuzzy city matcher ────────────
        route_origin, route_dest = extract_route_places(query, all_places)
        is_route_query = bool(route_origin and route_dest)

        if is_route_query:
            csv_match  = ""
            place_name = route_dest
        else:
            csv_match = extract_place_from_query(query, all_places)

        if csv_match:
            place_name = csv_match
            st.session_state["cb_last_place"] = csv_match
        elif not is_route_query:
            place_name = extract_place_from_query_free(query)
            if not place_name:
                place_name = st.session_state.get("cb_last_place", "India")

        in_csv = bool(csv_match)
        badge_color = "#4cd97b" if in_csv else "#fcd97d"
        badge_label = "📊 In Dataset" if in_csv else "🌐 Global Search"

        if is_route_query:
            st.markdown(
                f'<div style="font-size:0.78rem;color:#5a6a8a;margin:-6px 0 10px 48px;">'
                f'🗺️ Route detected: <b style="color:#4cd97b;">{route_origin}</b>'
                f' <span style="color:#5a6a8a;">→</span> '
                f'<b style="color:#e05c5c;">{route_dest}</b> &nbsp;'
                f'<span style="background:rgba(100,196,255,0.15);color:#64c4ff;'
                f'padding:1px 8px;border-radius:20px;font-size:0.72rem;">🛣️ Route Mode</span>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="font-size:0.78rem;color:#5a6a8a;margin:-6px 0 10px 48px;">'
                f'📍 Destination: <b style="color:#64c4ff;">{place_name}</b> &nbsp;'
                f'<span style="background:{badge_color}22;color:{badge_color};'
                f'padding:1px 8px;border-radius:20px;font-size:0.72rem;">{badge_label}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        import concurrent.futures

        ctx  = {}
        wiki = ""

        def _run_ml():
            if is_route_query:
                return {"in_dataset": False, "crowd": "Medium", "visitors": 0,
                        "risk": "✅ Normal", "similar": [], "nearby": [], "place_data": {}}
            return build_ml_context(place_name, df)

        def _run_wiki():
            return wiki_summary(place_name) if nlp_meta.get("needs_wiki", True) else ""

        def _run_image():
            if is_route_query:
                return
            fetch_place_image(place_name)

        with st.spinner("🔍 Thinking..."):
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                f_ml    = executor.submit(_run_ml)
                f_wiki  = executor.submit(_run_wiki)
                f_image = executor.submit(_run_image)
                ctx  = f_ml.result()
                wiki = f_wiki.result()
                f_image.result()

        with st.chat_message("assistant"):
            if groq_key and groq_key.startswith("gsk_"):
                try:
                    response = st.write_stream(
                        groq_response(
                            query, place_name, ctx, groq_key,
                            wiki_summary=wiki,
                            nlp_meta=nlp_meta,
                        )
                    )
                except Exception:
                    response = fallback_response(place_name, ctx, wiki)
                    st.markdown(response)
            else:
                response = fallback_response(place_name, ctx, wiki)
                st.markdown(response)

            if ctx.get("in_dataset") and not is_route_query:
                crowd  = ctx.get("crowd", "Medium")
                cc     = {"Low":"#4cd97b","Medium":"#fcd97d",
                          "High":"#e05c5c","Extreme":"#a855f7"}.get(crowd, BLUE)
                risk   = ctx.get("risk", "✅ Normal")
                riskc  = RED if "Anomaly" in risk else GREEN
                pd_    = ctx.get("place_data", {})

                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
                    border-radius:12px;padding:14px 18px;margin:10px 0;display:flex;gap:16px;flex-wrap:wrap;">
                    <span style="background:{cc}22;color:{cc};padding:4px 10px;
                        border-radius:20px;font-size:0.8rem;font-weight:700;">
                        👥 RF Crowd: {crowd}</span>
                    <span style="background:rgba(100,196,255,0.1);color:#64c4ff;padding:4px 10px;
                        border-radius:20px;font-size:0.8rem;">
                        📈 RF Visitors: {ctx.get('visitors',0):,}</span>
                    <span style="background:{riskc}22;color:{riskc};padding:4px 10px;
                        border-radius:20px;font-size:0.8rem;">
                        ⚠️ {risk}</span>
                    <span style="background:rgba(252,217,125,0.1);color:#fcd97d;padding:4px 10px;
                        border-radius:20px;font-size:0.8rem;">
                        ⭐ Rating: {pd_.get('rating',4.3):.1f}</span>
                    <span style="background:rgba(76,217,123,0.1);color:#4cd97b;padding:4px 10px;
                        border-radius:20px;font-size:0.8rem;">
                        📅 {pd_.get('best_time','—')}</span>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div style="font-size:0.75rem;color:#3a4a68;margin:6px 0 10px 0;">'
                    '🌐 This destination is outside the Indian tourism dataset — '
                    'response powered by Groq LLM + Wikipedia.</div>',
                    unsafe_allow_html=True
                )

            if is_route_query:
                render_route_map(route_origin, route_dest, df)
            else:
                render_place_visual(place_name, df, ctx)

        st.session_state.messages.append({"role": "assistant", "content": response})
        save_chat(user_email, query, response, place_name)


# ── FALLBACK ──────────────────────────────────────────────────────────────────

def fallback_response(place_name: str, ctx: dict, wiki: str) -> str:
    in_dataset = ctx.get("in_dataset", False)
    wiki_str   = f"\n\n**📖 About {place_name}:**\n{wiki}" if wiki else ""

    if not in_dataset:
        return (
            f"**{place_name}** — Travel Overview\n"
            f"{wiki_str}\n\n"
            f"This destination is outside our Indian tourism dataset. "
            f"Please check Wikipedia or official tourism sites for detailed info."
        )

    crowd    = ctx.get("crowd", "Medium")
    visitors = ctx.get("visitors", 200)
    risk     = ctx.get("risk", "✅ Normal")
    pd_      = ctx.get("place_data", {})
    emoji    = {"Low":"🟢","Medium":"🟡","High":"🔴","Extreme":"🔴"}.get(crowd,"🟡")

    similar_str = ""
    if ctx.get("similar"):
        similar_str = "\n\n**🔗 Similar Destinations:**\n"
        for s in ctx["similar"][:3]:
            similar_str += f"• {s['Place_Name']} ({s['Location_State']}) — {s['Similarity_Score']:.1f}% match\n"

    nearby_str = ""
    if ctx.get("nearby"):
        nearby_str = "\n\n**📍 Nearby Places (within 50km):**\n"
        for n in ctx["nearby"][:4]:
            nearby_str += f"• {n['Place_Name']} — {n['Distance_km']:.1f} km\n"

    return (
        f"**{place_name}** — AI-powered travel summary:\n"
        f"{wiki_str}\n\n"
        f"**Crowd Level:** {emoji} **{crowd}** (Predicted: {visitors:,} visitors/day)\n"
        f"**Risk Flag:** {risk}\n"
        f"**Best Time:** {pd_.get('best_time','—')}\n"
        f"**Best Time of Day:** {pd_.get('best_tod','—')}\n"
        f"**Avg Hotel Price:** ₹{pd_.get('hotel_price',0):.0f}/night\n"
        f"**Ticket Price:** ₹{pd_.get('ticket',0):.0f}\n"
        f"**🌬️ AQI Category:** {pd_.get('aqi_bucket','—')}\n"
        f"**⭐ Google Rating:** {pd_.get('rating',4.3):.1f}/5.0"
        f"{similar_str}{nearby_str}"
    )


# ── OVERPASS ──────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def chatbot_overpass(lat: float, lon: float, radius_m: int = 2000):
    import requests
    try:
        q = f"""[out:json][timeout:8];
        (node["tourism"="hotel"](around:{radius_m},{lat},{lon});
         node["amenity"="restaurant"](around:{radius_m},{lat},{lon});
        );out body;"""
        r = requests.post("https://overpass-api.de/api/interpreter",
                          data={"data": q}, timeout=10)
        if r.status_code == 200:
            rows = []
            for el in r.json().get("elements", [])[:20]:
                t    = el.get("tags", {})
                name = t.get("name", "")
                if not name:
                    continue
                cat = "Hotel" if t.get("tourism") == "hotel" else "Restaurant"
                rows.append({"name": name, "cat": cat,
                             "lat":  el.get("lat", lat),
                             "lon":  el.get("lon", lon)})
            return rows
    except Exception:
        pass
    return []