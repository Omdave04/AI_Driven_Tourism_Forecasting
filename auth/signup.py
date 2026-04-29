import streamlit as st
from auth.auth_utils import valid_email
from auth.smtp_utils import send_welcome_email
from datetime import date
import time


def firebase_signup(auth_fb, db_fb, full_name, email, password, role, agency_name, phone, dob):
    try:
        user     = auth_fb.create_user_with_email_and_password(email, password)
        id_token = user["idToken"]
        uid      = user["localId"]
        auth_fb.send_email_verification(id_token)
        db_fb.child("users").child(uid).set({
            "full_name":     full_name,
            "email":         email,
            "role":          role,
            "agency_name":   agency_name if role == "agency_owner" else "",
            "phone":         phone,
            "date_of_birth": str(dob),
        })
        return True, "Account created!"
    except Exception as e:
        msg = str(e)
        if "EMAIL_EXISTS"  in msg: return False, "This email is already registered."
        if "WEAK_PASSWORD" in msg: return False, "Password must be at least 6 characters."
        if "INVALID_EMAIL" in msg: return False, "Please enter a valid email address."
        return False, f"Signup error: {msg}"


def show_signup(auth_fb, db_fb):
    if st.session_state.get("waiting_verify"):
        show_waiting_screen(auth_fb, db_fb)
        return

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        full_name = st.text_input("Full Name", placeholder="Your full name", key="s_name")
    with col2:
        phone = st.text_input("Phone / WhatsApp", placeholder="+91 XXXXX XXXXX", key="s_phone")

    email = st.text_input("Email Address", placeholder="you@example.com", key="s_email")

    col3, col4 = st.columns(2)
    with col3:
        password = st.text_input("Password", placeholder="Min 6 characters", type="password", key="s_pass")
    with col4:
        confirm  = st.text_input("Confirm Password", placeholder="Repeat password", type="password", key="s_conf")

    dob = st.date_input(
        "Date of Birth",
        min_value=date(1940, 1, 1),
        max_value=date.today(),
        value=None,
        key="s_dob",
    )
    role = st.selectbox("Register As",
                        ["user", "agency_owner"],
                        placeholder="Select your role",
                        index=None,
                        format_func=lambda x: "Tourist / User" if x == "user" else "Travel Agency Owner",
                        key="s_role")
    agency_name = ""
    if role == "agency_owner":
        agency_name = st.text_input("Agency Name", placeholder="Name of your Travels", key="s_agency")

    st.write("")
    with st.form(key="signup_form"):
        submitted = st.form_submit_button("Create Account", use_container_width=True)

    if submitted:
        if not all([full_name, email, password, confirm, phone]):
            st.error("Please fill in all required fields.")
        elif not valid_email(email):
            st.error("Please enter a valid email address.")
        elif len(password) < 6:
            st.error("Password must be at least 6 characters.")
        elif password != confirm:
            st.error("Passwords do not match.")
        elif role == "agency_owner" and not agency_name:
            st.error("Please enter your agency name.")
        else:
            with st.spinner("Creating your account..."):
                ok, msg = firebase_signup(auth_fb, db_fb, full_name, email, password, role, agency_name, phone, dob)
            if ok:
                st.session_state.waiting_verify  = True
                st.session_state.verify_email    = email
                st.session_state.verify_password = password
                st.session_state.verify_name     = full_name   # ← stored for welcome email
                st.rerun()
            else:
                st.error(msg)

    st.write("")
    st.markdown("""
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
    """, unsafe_allow_html=True)
    if st.button("Already have an account? Sign In", key="btn_go_login"):
        st.session_state.auth_screen = "login"
        st.rerun()


def show_waiting_screen(auth_fb, db_fb):
    from auth.auth_utils import auto_login_after_verify
    st.title("✉️ Verify Your Email")
    st.write("Please open your email (Inbox/Spam) and click the verification link.")
    st.write("")
    with st.spinner("Waiting for email verification..."):
        for _ in range(20):
            time.sleep(3)
            verified = auto_login_after_verify(auth_fb, db_fb)
            if verified:
                # ── Welcome email sent HERE — only after verification confirmed ──
                email     = st.session_state.get("verify_email", "")
                full_name = st.session_state.get("verify_name", "User")
                if email:
                    send_welcome_email(email, full_name)

                st.session_state.waiting_verify  = False
                st.session_state.verify_email    = None
                st.session_state.verify_password = None
                st.session_state.verify_name     = None
                st.session_state.logged_in       = False
                st.session_state.auth_screen     = "login"
                st.success("Email verified! Please sign in.")
                time.sleep(1)
                st.rerun()
                return
    st.rerun()