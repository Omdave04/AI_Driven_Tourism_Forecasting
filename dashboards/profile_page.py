import streamlit as st
import base64
import io
from PIL import Image
from auth.auth_utils import logout


def process_photo(file) -> str | None:

    try:
        img = Image.open(file).convert("RGB")
        img.thumbnail((300, 300), Image.LANCZOS)   # max 300x300, keeps aspect
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"
    except Exception as e:
        st.error(f"Image processing failed: {e}")
        return None


def show_profile_page(db_fb):
    uid       = st.session_state.local_id
    role      = st.session_state.user_role
    is_agency = role == "agency_owner"
    accent    = "#fcd97d" if is_agency else "#64c4ff"
    accent_bg = "rgba(252,217,125,0.10)" if is_agency else "rgba(100,196,255,0.10)"
    role_label = "Agency Owner" if is_agency else "Tourist"

    st.markdown(f"""
    <style>
    .info-card{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:12px;padding:20px 24px;margin-bottom:16px;}}
    .info-row{{display:flex;justify-content:space-between;align-items:center;
        padding:10px 0;border-bottom:1px solid rgba(255,255,255,0.05);}}
    .info-row:last-child{{border-bottom:none;}}
    .info-label{{font-size:0.8rem;color:#5a6a8a;font-weight:500;}}
    .info-value{{font-size:0.92rem;color:#e2e6f0;font-weight:600;}}
    .profile-avatar{{width:80px;height:80px;border-radius:50%;
        background:linear-gradient(135deg,{accent},#3aa0e8);
        display:flex;align-items:center;justify-content:center;
        font-size:1.9rem;font-weight:900;color:#0a1020;
        border:3px solid {accent};box-shadow:0 0 18px rgba(100,196,255,0.2);}}
    .profile-photo{{width:80px;height:80px;border-radius:50%;object-fit:cover;
        border:3px solid {accent};box-shadow:0 0 18px rgba(100,196,255,0.2);}}
    .photo-section{{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
        border-radius:12px;padding:20px 24px;margin-bottom:20px;}}
    .photo-hint{{font-size:0.78rem;color:#5a6a8a;margin-top:6px;}}
    </style>
    """, unsafe_allow_html=True)

    try:
        profile = db_fb.child("users").child(uid).get().val() or {}
    except:
        profile = {}

    phone     = profile.get("phone", "—")
    dob       = profile.get("date_of_birth", "—")
    agency    = profile.get("agency_name", "—")
    photo_b64 = profile.get("photo_b64", None)
    initials  = "".join(w[0].upper() for w in st.session_state.user_name.split()[:2])


    avatar_html = (
        f'<img src="{photo_b64}" class="profile-photo">'
        if photo_b64 else
        f'<div class="profile-avatar">{initials}</div>'
    )
    col_av, col_info = st.columns([1, 4])
    with col_av:
        st.markdown(avatar_html, unsafe_allow_html=True)
    with col_info:
        st.markdown(f"""
        <div style="font-size:1.4rem;font-weight:800;color:#e2e6f0;">{st.session_state.user_name}</div>
        <div style="font-size:0.85rem;color:#5a6a8a;margin-top:2px;">{st.session_state.user_email}</div>
        <span style="display:inline-block;margin-top:8px;padding:4px 14px;border-radius:20px;
            font-size:0.74rem;font-weight:700;background:{accent_bg};color:{accent};">{role_label}</span>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    #  Personal Info
    st.markdown('<div class="page-title">Personal Information</div>', unsafe_allow_html=True)

    rows = [
        ("Full Name",        st.session_state.user_name),
        ("Email Address",    st.session_state.user_email),
        ("Phone / WhatsApp", phone),
        ("Date of Birth",    dob),
        ("Role",             role_label),
    ]
    if is_agency:
        rows.append(("Agency Name", agency))

    html = '<div class="info-card">'
    for label, value in rows:
        html += f'<div class="info-row"><span class="info-label">{label}</span><span class="info-value">{value}</span></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

    # includes photo upload
    st.markdown('<div class="page-title" style="margin-top:24px;">Edit Profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Update your details and photo, then click Save Changes.</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Profile Photo (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
        key="photo_uploader",
        accept_multiple_files=False,
    )

    with st.form("edit_profile_form"):
        c1, c2 = st.columns(2)
        with c1:
            new_name  = st.text_input("Full Name",            value=st.session_state.user_name)
        with c2:
            new_phone = st.text_input("Phone / WhatsApp",     value="" if phone == "—" else phone)
        new_dob = st.text_input("Date of Birth (YYYY-MM-DD)", value="" if dob == "—" else dob)
        if is_agency:
            new_agency = st.text_input("Agency Name",         value="" if agency == "—" else agency)
        st.markdown("<br>", unsafe_allow_html=True)
        save = st.form_submit_button("Save Changes", use_container_width=True)

    if save:
        update = {"full_name": new_name, "phone": new_phone, "date_of_birth": new_dob}
        if is_agency:
            update["agency_name"] = new_agency
        # process photo if provided
        if uploaded:
            b64 = process_photo(uploaded)
            if b64:
                update["photo_b64"] = b64
        try:
            db_fb.child("users").child(uid).update(update)
            st.session_state.user_name = new_name
            if is_agency:
                st.session_state.agency_name = new_agency
            st.success("Profile updated successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Could not save: {e}")


def show_settings_page():
    st.markdown('<div class="page-title">Account Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Manage your account preferences and notifications.</div>', unsafe_allow_html=True)

    st.markdown("#### Change Password")
    with st.form("change_password_form"):
        new_pass     = st.text_input("New Password",     type="password", placeholder="Min 6 characters")
        confirm_pass = st.text_input("Confirm Password", type="password", placeholder="Repeat new password")
        change_btn   = st.form_submit_button("Update Password", use_container_width=True)

    if change_btn:
        if not new_pass or not confirm_pass:
            st.error("Please fill in both fields.")
        elif len(new_pass) < 6:
            st.error("Password must be at least 6 characters.")
        elif new_pass != confirm_pass:
            st.error("Passwords do not match.")
        else:
            st.info("To change your password, please log out and use 'Forgot Password' on the login page.")

    st.markdown("<br>", unsafe_allow_html=True)


    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Session")
    st.markdown("""
    <div style="background:rgba(224,92,92,0.07);border:1px solid rgba(224,92,92,0.18);
        border-radius:12px;padding:16px 20px;margin-bottom:16px;">
        <div style="font-size:0.9rem;font-weight:600;color:#e05c5c;margin-bottom:4px;">End Session</div>
        <div style="font-size:0.82rem;color:#7a8aaa;">Clicking logout will immediately end your current session and return you to the login screen.</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""<style>
    div[data-testid="stButton"].logout-btn > button {
        background: linear-gradient(135deg,#e05c5c,#c0392b) !important;
        color: #fff !important; border: none !important;
        font-weight: 700 !important; border-radius: 8px !important; text-decoration: none !important;
    }
    div[data-testid="stButton"].logout-btn > button:hover {
        opacity: 0.88 !important;
        box-shadow: 0 5px 18px rgba(224,92,92,0.35) !important;
        transform: translateY(-1px) !important;
    }
    </style>""", unsafe_allow_html=True)
    if st.button("Logout Now", use_container_width=True, key="btn_settings_logout"):
        logout()
        st.rerun()