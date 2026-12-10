"""Login, register and remember-me for StudyBuddy, using Supabase Auth."""
import os

import streamlit as st
from streamlit_cookies_controller import CookieController

COOKIE = "studybuddy_session"
COOKIE_DAYS = 30
MIN_PASSWORD = 8


def _setting(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def _client():
    # One client per browser session. Never share one client between users.
    if "sb_client" not in st.session_state:
        from supabase import create_client

        url, key = _setting("SUPABASE_URL"), _setting("SUPABASE_KEY")
        if not url or not key:
            st.error("Login is not set up. Add SUPABASE_URL and SUPABASE_KEY.")
            st.stop()
        st.session_state.sb_client = create_client(url, key)
    return st.session_state.sb_client


def _remember(controller, session):
    controller.set(COOKIE, session.refresh_token, max_age=COOKIE_DAYS * 24 * 3600)


def _clean_error(e):
    msg = str(e)
    low = msg.lower()
    if "invalid login" in low:
        return "Wrong email or password."
    if "already registered" in low or "already been registered" in low:
        return "This email already has an account. Please sign in."
    if "email not confirmed" in low:
        return "Please confirm your email first. Check your inbox."
    if "rate limit" in low or "too many" in low:
        return "Too many attempts. Please wait a few minutes and try again."
    return msg[:200]


def _login_page(sb, controller):
    st.title("StudyBuddy")
    st.markdown('<p class="hint">Sign in to ask questions, practice quizzes and revise.</p>', unsafe_allow_html=True)
    tab_in, tab_up = st.tabs(["Sign in", "Create account"])

    with tab_in:
        with st.form("signin_form"):
            email = st.text_input("Email", key="si_email")
            password = st.text_input("Password", type="password", key="si_pw")
            go = st.form_submit_button("Sign in", use_container_width=True)
        if go:
            try:
                res = sb.auth.sign_in_with_password({"email": email.strip(), "password": password})
                _remember(controller, res.session)
                st.session_state.user = res.user
                st.session_state.pop("skip_cookie", None)
                st.rerun()
            except Exception as e:
                st.error(_clean_error(e))

    with tab_up:
        with st.form("signup_form"):
            email = st.text_input("Email", key="su_email")
            password = st.text_input("Password (at least 8 characters)", type="password", key="su_pw")
            again = st.text_input("Repeat password", type="password", key="su_pw2")
            go = st.form_submit_button("Create account", use_container_width=True)
        if go:
            if len(password) < MIN_PASSWORD:
                st.error(f"Use a password with at least {MIN_PASSWORD} characters.")
            elif password != again:
                st.error("The two passwords do not match.")
            else:
                try:
                    res = sb.auth.sign_up({"email": email.strip(), "password": password})
                    if res.session:
                        _remember(controller, res.session)
                        st.session_state.user = res.user
                        st.session_state.pop("skip_cookie", None)
                        st.rerun()
                    else:
                        st.success("Account created. Check your email and click the confirmation link, then sign in.")
                except Exception as e:
                    st.error(_clean_error(e))


def require_login():
    """Call near the top of app.py. Returns the signed-in user, or shows the login page and stops."""
    controller = CookieController()
    st.session_state["_cookies"] = controller

    if st.session_state.get("user"):
        return st.session_state.user

    sb = _client()
    saved = controller.get(COOKIE)
    if saved and not st.session_state.get("skip_cookie"):
        try:
            res = sb.auth.refresh_session(saved)
            if res and res.session and res.user:
                _remember(controller, res.session)  # refresh tokens rotate, so save the new one
                st.session_state.user = res.user
                return res.user
        except Exception:
            controller.remove(COOKIE)
        st.session_state.skip_cookie = True

    _login_page(sb, controller)
    st.stop()


def logout():
    try:
        _client().auth.sign_out()
    except Exception:
        pass
    controller = st.session_state.get("_cookies")
    if controller:
        controller.remove(COOKIE)
    for key in list(st.session_state.keys()):
        if key != "_cookies":
            del st.session_state[key]
    st.session_state.skip_cookie = True
    st.rerun()
