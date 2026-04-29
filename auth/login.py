import streamlit as st
import time
from auth.auth_utils import valid_email, set_user_session
from auth.smtp_utils import generate_otp, verify_otp, send_otp_email


# Firebase

def firebase_login(auth_fb, db_fb, email, password):
    try:
        user     = auth_fb.sign_in_with_email_and_password(email, password)
        id_token = user["idToken"]
        local_id = user["localId"]
        info        = auth_fb.get_account_info(id_token)
        is_verified = info["users"][0]["emailVerified"]
        if not is_verified:
            return False, "wrong_pass", "Please verify your email before logging in.", None, None
        profile = db_fb.child("users").child(local_id).get().val()
        if not profile:
            return False, "error", "Profile not found. Please sign up again.", None, None
        return True, "ok", "", profile, {"id_token": id_token, "local_id": local_id}
    except Exception as e:
        msg = str(e)
        if "INVALID_PASSWORD"          in msg: return False, "wrong_pass", "Incorrect password.",           None, None
        if "INVALID_LOGIN_CREDENTIALS" in msg: return False, "wrong_pass", "Invalid email or password.",    None, None
        if "EMAIL_NOT_FOUND"           in msg: return False, "error",      "No account with this email.",   None, None
        if "TOO_MANY_ATTEMPTS"         in msg: return False, "error",      "Too many attempts. Try later.", None, None
        return False, "error", f"Login error: {msg}", None, None


def firebase_reset(auth_fb, email):
    try:
        auth_fb.send_password_reset_email(email)
        return True, "Reset link sent! Check your inbox."
    except Exception as e:
        return False, f"Could not send reset email: {str(e)}"


# OTP session

def init_otp_state():
    defaults = {
        "otp_stage":      False,
        "otp_hash":       None,
        "otp_timestamp":  None,
        "otp_attempts":   0,
        "otp_profile":    None,
        "otp_tokens":     None,
        "otp_email":      None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def clear_otp_state():
    for k in ["otp_hash", "otp_timestamp", "otp_attempts",
              "otp_profile", "otp_tokens", "otp_email"]:
        st.session_state[k] = None
    st.session_state.otp_stage    = False
    st.session_state.otp_attempts = 0


#button style

LINK_BTN_STYLE = """
<style>
div[data-testid="stButton"]:last-of-type {
    display: flex;
    justify-content: center;
}
div[data-testid="stButton"]:last-of-type > button {
    white-space: nowrap !important;
    width: auto !important;
    background: transparent !important;
    color: #6b7a99 !important;
    border: none !important;
    font-weight: 400 !important;
    font-size: 0.9rem !important;
    padding: 4px 8px !important;
    box-shadow: none !important;
    transform: none !important;
}
div[data-testid="stButton"]:last-of-type > button:hover {
    color: #64c4ff !important;
    text-decoration: none !important;
    background: transparent !important;
    box-shadow: none !important;
    transform: none !important;
}
</style>
"""



def show_login(auth_fb, db_fb):
    init_otp_state()

    if st.session_state.otp_stage:
        show_otp_screen(auth_fb, db_fb)
    else:
        show_login_form(auth_fb, db_fb)


# Login form

def show_login_form(auth_fb, db_fb):
    st.write("")

    with st.form(key="login_form"):
        email    = st.text_input("Email Address", placeholder="you@example.com", key="l_email")
        password = st.text_input("Password", placeholder="Your password", key="l_pass", type="password")
        st.write("")
        submitted = st.form_submit_button("Sign In", use_container_width=True)

    if submitted:
        if not email or not password:
            st.error("Please enter both email and password.")
            return
        if not valid_email(email):
            st.error("Please enter a valid email address.")
            return

        # Switch to OTP stage IMMEDIATELY before Firebase call
        # Store email so OTP screen can show "sent to ****@gmail.com"
        st.session_state.otp_stage = True
        st.session_state.otp_email = email
        st.rerun()

    # Forgot password
    if st.session_state.login_attempts >= 1:
        st.write("")
        st.warning("Forgot your password?")
        reset_email = st.text_input("Email for password reset", placeholder="you@example.com", key="reset_email")
        if st.button("Send Reset Link", key="btn_reset", use_container_width=True):
            if not reset_email:
                st.error("Please enter your email.")
            elif not valid_email(reset_email):
                st.error("Please enter a valid email.")
            else:
                with st.spinner("Sending..."):
                    ok, msg = firebase_reset(auth_fb, reset_email)
                st.success(msg) if ok else st.error(msg)

    st.write("")
    st.markdown(LINK_BTN_STYLE, unsafe_allow_html=True)
    if st.button("Don't have an account? Register here", key="btn_go_signup"):
        st.session_state.auth_screen    = "signup"
        st.session_state.login_attempts = 0
        st.rerun()


# OTP screen

def show_otp_screen(auth_fb, db_fb):
    email = st.session_state.otp_email or ""

    # If OTP not yet generated, do Firebase verify + send OTP
    if st.session_state.otp_hash is None:
        # Retrieve password from previous form — stored via session before rerun
        password = st.session_state.get("l_pass", "") or st.session_state.get("cached_pass", "")

        with st.spinner("Sending OTP to your email..."):
            # We need password — ask user to re-enter if session lost it
            if not password:
                # Fallback: show a mini password entry just to complete Firebase auth
                st.info(f"📧 Sending OTP to **{email}**")
                pw = st.text_input("Confirm your password to send OTP",
                                   type="password", key="otp_pw_confirm")
                if st.button("Send OTP", use_container_width=True, key="btn_send_otp"):
                    do_firebase_and_send_otp(auth_fb, db_fb, email, pw)
                st.write("")
                if st.button("← Back to Login", key="btn_back_early"):
                    clear_otp_state()
                    st.rerun()
                return
            else:
                do_firebase_and_send_otp(auth_fb, db_fb, email, password)
                return
    #OTP UI
    masked = email[:2] + "****@" + email.split("@")[-1] if "@" in email else email

    st.write("")
    st.success(f"📧 OTP sent to **{masked}** — check your inbox or spam.")
    st.write("")

    with st.form(key="otp_form"):
        entered_otp = st.text_input(
            "Enter 6-digit OTP",
            placeholder="e.g. 482931",
            max_chars=6,
            key="otp_input"
        )
        st.write("")
        col1, col2 = st.columns(2)
        with col1:
            verify_btn = st.form_submit_button("Verify OTP", use_container_width=True)
        with col2:
            resend_btn = st.form_submit_button("Resend OTP", use_container_width=True)

    # Verify
    if verify_btn:
        if not entered_otp:
            st.error("Please enter the OTP.")
        elif st.session_state.otp_attempts >= 3:
            st.error("Too many wrong attempts. Please sign in again.")
            time.sleep(1)
            clear_otp_state()
            st.rerun()
        else:
            ok, reason = verify_otp(
                entered_otp,
                st.session_state.otp_hash,
                st.session_state.otp_timestamp,
            )
            if ok:
                profile = st.session_state.otp_profile
                tokens  = st.session_state.otp_tokens
                set_user_session(profile, tokens["id_token"], tokens["local_id"])
                clear_otp_state()
                st.success(f"Welcome back, {profile.get('full_name', '')}!")
                st.rerun()
            else:
                st.session_state.otp_attempts += 1
                left = 3 - st.session_state.otp_attempts
                if left <= 0:
                    st.error("Too many wrong attempts. Please sign in again.")
                    time.sleep(1)
                    clear_otp_state()
                    st.rerun()
                else:
                    st.error(f"{reason} ({left} attempt(s) left)")

    # Resend
    if resend_btn:
        profile   = st.session_state.otp_profile
        full_name = profile.get("full_name", "User") if profile else "User"
        plain_otp, hashed_otp, timestamp = generate_otp()
        sent, err = send_otp_email(email, full_name, plain_otp)
        if sent:
            st.session_state.otp_hash      = hashed_otp
            st.session_state.otp_timestamp = timestamp
            st.session_state.otp_attempts  = 0
            st.success("New OTP sent! Check your inbox.")
        else:
            st.error(f"Could not resend OTP: {err}")


    st.write("")
    st.markdown(LINK_BTN_STYLE, unsafe_allow_html=True)
    if st.button("← Back to Login", key="btn_back_login"):
        clear_otp_state()
        st.rerun()


#Firebase verify + OTP send

def do_firebase_and_send_otp(auth_fb, db_fb, email, password):
    ok, reason, msg, profile, tokens = firebase_login(auth_fb, db_fb, email, password)

    if not ok:
        if reason == "wrong_pass":
            st.session_state.login_attempts += 1
        st.session_state.otp_stage = False   # kick back to login
        st.session_state.otp_email = None
        st.error(msg)
        time.sleep(1)
        st.rerun()
        return

    # Credentials OK — generate & send OTP
    plain_otp, hashed_otp, timestamp = generate_otp()
    full_name = profile.get("full_name", "User")
    sent, err = send_otp_email(email, full_name, plain_otp)

    if not sent:
        st.session_state.otp_stage = False
        st.session_state.otp_email = None
        st.error(f"Could not send OTP email: {err}")
        time.sleep(1)
        st.rerun()
        return

    st.session_state.otp_hash      = hashed_otp
    st.session_state.otp_timestamp = timestamp
    st.session_state.otp_attempts  = 0
    st.session_state.otp_profile   = profile
    st.session_state.otp_tokens    = tokens
    st.rerun()