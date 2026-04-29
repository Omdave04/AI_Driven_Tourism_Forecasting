import smtplib
import random
import hashlib
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

#  Gmail SMTP Config read from config.py - which reads from st.secrets
from config import SMTP_EMAIL as SMTP_SENDER_EMAIL, SMTP_APP_PASSWORD

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT   = 587
APP_NAME    = "AI Demand Tourism Forecasting"


# Email layout

def build_email_template(content_html: str) -> str:
    """
    Universal email shell — white card on light grey background.
    Looks stunning in Gmail, Outlook, Apple Mail, dark mode & light mode.
    The blue gradient header + white card + subtle shadow = 'whoa' moment.
    """
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="color-scheme" content="light dark">
</head>
<body style="margin:0; padding:0; background-color:#f0f4f8;
             font-family: 'Times New Roman', Times, serif;">

  <!-- Outer wrapper -->
  <table width="100%" cellpadding="0" cellspacing="0" border="0"
         style="background-color:#f0f4f8; padding: 40px 16px;">
    <tr>
      <td align="center">

        <!-- Card -->
        <table width="560" cellpadding="0" cellspacing="0" border="0"
               style="max-width:560px; width:100%;
                      background:#ffffff;
                      border-radius: 16px;
                      box-shadow: 0 4px 24px rgba(0,0,0,0.10);
                      overflow:hidden;">

          <!-- Header gradient bar -->
          <tr>
            <td style="background: linear-gradient(135deg, #1a56db 0%, #0ea5e9 100%);
                        padding: 32px 36px 28px 36px; text-align:center;">
              <p style="margin:0; font-size:13px; color:rgba(255,255,255,0.75);
                         letter-spacing:2px; text-transform:uppercase;
                         font-weight:600;">✈️ &nbsp; AI Demand Tourism Forecasting</p>

            </td>
          </tr>

          <!-- Body content -->
          <tr>
            <td style="padding: 36px 36px 28px 36px; color:#1e293b;">
              {content_html}
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="background:#f8fafc; padding: 20px 36px;
                        border-top: 1px solid #e2e8f0; text-align:center;">
              <p style="margin:0; font-size:12px; color:#94a3b8; line-height:1.6;">
                 {APP_NAME} <br> This is an automated message, please do not reply.<br>
              </p>
            </td>
          </tr>

        </table>
        <!-- End card -->

      </td>
    </tr>
  </table>

</body>
</html>
"""


# email
def send_email(to_email: str, subject: str, html_body: str) -> tuple[bool, str]:
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"{APP_NAME} <{SMTP_SENDER_EMAIL}>"
        msg["To"]      = to_email
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(SMTP_SENDER_EMAIL, SMTP_APP_PASSWORD)
            server.sendmail(SMTP_SENDER_EMAIL, to_email, msg.as_string())

        return True, "ok"
    except Exception as e:
        return False, str(e)


#Welcome Email

def send_welcome_email(to_email: str, full_name: str) -> tuple[bool, str]:
    subject = f"Welcome to {APP_NAME}, {full_name}!"

    content = f"""
      <h1 style="margin:0 0 8px 0; font-size:26px; font-weight:700; color:#1a56db;">
        Welcome aboard! 
      </h1>
      <p style="margin:0 0 24px 0; font-size:15px; color:#64748b;">
        Your account is all set, {full_name}.
      </p>

      <p style="font-size:15px; color:#334155; line-height:1.7; margin:0 0 24px 0;">
        We're thrilled to have you join <strong>{APP_NAME}</strong> 
        your smart travel companion powered by AI.
        Here's what you can do right now:
      </p>

      <!-- Feature list -->
      <table width="100%" cellpadding="0" cellspacing="0" border="0"
             style="margin-bottom:28px;">
        {"".join([f'''
        <tr>
          <td style="padding: 10px 0; border-bottom:1px solid #f1f5f9;">
            <span style="font-size:20px;">{icon}</span>
            &nbsp;
            <span style="font-size:14px; color:#334155;">{text}</span>
          </td>
        </tr>''' for icon, text in [
            ("🗺️", "Explore <strong>live crowd maps</strong> & travel forecasts"),
            ("🔔", "Set <strong>smart alerts</strong> for your favourite destinations"),
            ("🤖", "Chat with our <strong>AI travel assistant</strong>"),
            ("📊", "View <strong>real-time risk</strong> & transport data"),
            ("💰", "Estimate your <strong>trip budget</strong> instantly"),
        ]])}
      </table>

      <p style="font-size:14px; color:#94a3b8; margin:0;">
        Safe travels &amp; happy exploring! <br>
        <strong style="color:#1a56db;">Team {APP_NAME}</strong>
      </p>
    """

    return send_email(to_email, subject, build_email_template(content))


# OTP Email

def send_otp_email(to_email: str, full_name: str, plain_otp: str) -> tuple[bool, str]:
    subject = f"{APP_NAME} — Your Login OTP"

    content = f"""
      <h1 style="margin:0 0 8px 0; font-size:26px; font-weight:700; color:#1a56db;">
        Login Verification 🔐
      </h1>
      <p style="margin:0 0 24px 0; font-size:15px; color:#64748b;">
        Hi {full_name}, here is your one-time password.
      </p>

      <p style="font-size:15px; color:#334155; line-height:1.7; margin:0 0 20px 0;">
        Use the OTP below to complete your sign-in to <strong>{APP_NAME}</strong>:
      </p>

      <!-- OTP single box -->
      <div style="text-align:center; margin: 28px 0;">
        <span style="display:inline-block; padding:14px 40px;
              background:#f0f7ff; border:2px solid #1a56db; border-radius:12px;
              font-size:32px; font-weight:800; color:#1a56db;
              letter-spacing:10px;">
          {plain_otp}
        </span>
      </div>

      <!-- Timer warning -->
      <table width="100%" cellpadding="0" cellspacing="0" border="0"
             style="margin: 24px 0;">
        <tr>
          <td style="background:#fff7ed; border-left:4px solid #f97316;
                      border-radius:8px; padding:14px 18px;">
            <p style="margin:0; font-size:14px; color:#9a3412;">
               &nbsp;<strong>Valid for 60 seconds only.</strong>
              Do not share this OTP with anyone.
            </p>
          </td>
        </tr>
      </table>

      <!-- Security note -->
      <table width="100%" cellpadding="0" cellspacing="0" border="0">
        <tr>
          <td style="background:#f0fdf4; border-left:4px solid #22c55e;
                      border-radius:8px; padding:14px 18px;">
            <p style="margin:0; font-size:13px; color:#15803d;">
               &nbsp;If you initiated this login, proceed with the OTP above.
            </p>
          </td>
        </tr>
      </table>

      <p style="font-size:13px; color:#94a3b8; margin:28px 0 0 0;">
        Team <strong style="color:#1a56db;">{APP_NAME}</strong>
      </p>
    """

    return send_email(to_email, subject, build_email_template(content))

# OTP generation and verification
def generate_otp() -> tuple[str, str, float]:
    plain_otp  = str(random.randint(100000, 999999))
    hashed_otp = hashlib.sha256(plain_otp.encode()).hexdigest()
    timestamp  = time.time()
    return plain_otp, hashed_otp, timestamp


def verify_otp(entered_otp: str, stored_hash: str, stored_timestamp: float,
               expiry_seconds: int = 60) -> tuple[bool, str]:
    if time.time() - stored_timestamp > expiry_seconds:
        return False, "OTP has expired. Please request a new one."
    entered_hash = hashlib.sha256(entered_otp.encode()).hexdigest()
    if entered_hash != stored_hash:
        return False, "Incorrect OTP. Please try again."
    return True, "ok"

# 3. Trip Planner Email from trip_planner.py

def send_trip_itinerary_email(to_email: str, content_html: str,
                               dest_city: str, num_days: int) -> tuple[bool, str]:
    """
    Sends the full trip itinerary HTML email.
    content_html = inner body HTML built by build_email_html() in trip_planner.py.
    It is wrapped in build_email_template() here before sending.
    """
    subject = f"Your {num_days}-Day {dest_city} Trip Plan — {APP_NAME}"
    return send_email(to_email, subject, build_email_template(content_html))