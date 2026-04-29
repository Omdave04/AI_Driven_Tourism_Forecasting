import re
import streamlit as st
import time


SESSION_DEFAULTS = {
    "logged_in":        False,
    "user_email":       None,
    "user_name":        None,
    "user_role":        None,
    "agency_name":      None,
    "id_token":         None,
    "local_id":         None,
    "waiting_verify":   False,
    "verify_email":     None,
    "verify_password":  None,
}


def init_session():
    for key, value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def logout():
    for key, value in SESSION_DEFAULTS.items():
        st.session_state[key] = value
    # Clear persisted login from URL
    st.query_params.clear()


def valid_email(email: str) -> bool:
    return bool(re.match(r"[^@]+@[^@]+\.[^@]+", email))


def set_user_session(user_dict: dict, id_token: str, local_id: str):
    st.session_state.logged_in   = True
    st.session_state.id_token    = id_token
    st.session_state.local_id    = local_id
    st.session_state.user_email  = user_dict.get("email", "")
    st.session_state.user_name   = user_dict.get("full_name", "User")
    st.session_state.user_role   = user_dict.get("role", "user")
    st.session_state.agency_name = user_dict.get("agency_name", "")
    # Persist login identity in URL so refresh restores the session
    st.query_params["uid"]  = local_id
    st.query_params["role"] = user_dict.get("role", "user")


def restore_session_from_params(db_fb):
    """
    Called once at app startup before rendering anything.
    If ?uid=...&role=... are present in the URL (from a previous login),
    re-fetches the user profile from Firebase and rebuilds session_state.
    This keeps the user logged in after a browser refresh.
    Returns True if session was successfully restored.
    """
    if st.session_state.logged_in:
        return True  # already logged in, nothing to do

    uid  = st.query_params.get("uid",  None)
    role = st.query_params.get("role", None)

    if not uid or not role:
        return False  # no saved session in URL

    try:
        profile = db_fb.child("users").child(uid).get().val()
        if not profile:
            return False
        st.session_state.logged_in   = True
        st.session_state.local_id    = uid
        st.session_state.user_email  = profile.get("email", "")
        st.session_state.user_name   = profile.get("full_name", "User")
        st.session_state.user_role   = profile.get("role", role)
        st.session_state.agency_name = profile.get("agency_name", "")
        st.session_state.id_token    = None  # Firebase tokens expire in 1h
        return True
    except Exception:
        return False


def check_email_verified(auth_fb, id_token: str) -> bool:
    try:
        info = auth_fb.get_account_info(id_token)
        return info["users"][0]["emailVerified"]
    except Exception:
        return False


def auto_login_after_verify(auth_fb, db_fb):
    email    = st.session_state.verify_email
    password = st.session_state.verify_password

    if not email or not password:
        return False

    try:
        user     = auth_fb.sign_in_with_email_and_password(email, password)
        id_token = user["idToken"]
        return check_email_verified(auth_fb, id_token)
    except Exception:
        return False