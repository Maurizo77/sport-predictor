"""Temporary subscriber-access switch for the hosted app."""

from datetime import date, datetime
import os
from zoneinfo import ZoneInfo

import streamlit as st

# Temporary public access while hosted OIDC settings are being prepared.
# Set this to True to restore the subscriber check after [auth] and
# [SUBSCRIBERS] have been added to the hosting provider's Secrets.
SUBSCRIBER_ACCESS_ENABLED = False


def require_active_subscriber(allow_local_dev=False):
    """Allow signed-in emails with an active expiry date in Streamlit secrets."""
    if allow_local_dev and os.environ.get("APP_LOCAL_DEV_BYPASS") == "1":
        return "local developer"
    if not SUBSCRIBER_ACCESS_ENABLED:
        return "public access temporarily enabled"

    try:
        auth_configured = bool(st.secrets.get("auth"))
        subscriptions = st.secrets.get("SUBSCRIBERS", {})
    except Exception:
        auth_configured = False
        subscriptions = {}

    if not auth_configured or not hasattr(st, "login") or not hasattr(st, "user"):
        st.title("Sports Predictor")
        st.error("Subscriber access is not configured for this app. Please contact the app administrator.")
        st.stop()

    if not st.user.is_logged_in:
        st.title("Sports Predictor")
        st.write("Sign in with the email address attached to your active subscription.")
        if st.button("Sign in"):
            st.login()
        st.stop()

    user_info = st.user.to_dict() if hasattr(st.user, "to_dict") else dict(st.user)
    email = str(user_info.get("email", "")).strip().casefold()
    verified = str(user_info.get("email_verified", "")).strip().casefold() in {"true", "1"}
    normalized_subscriptions = {
        str(address).strip().casefold(): expiry_date
        for address, expiry_date in subscriptions.items()
    }
    expiry = normalized_subscriptions.get(email)
    try:
        today = datetime.now(ZoneInfo("Africa/Lagos")).date()
    except Exception:
        today = date.today()

    active = False
    if expiry is not None and bool(verified):
        expiry_text = str(expiry).strip().casefold()
        if expiry_text in {"lifetime", "never"}:
            active = True
        else:
            try:
                active = date.fromisoformat(expiry_text) >= today
            except ValueError:
                active = False

    if not email or not active:
        st.title("Subscription required")
        st.info("This email does not have an active subscription. Contact the app administrator if you believe this is an error.")
        if st.button("Sign out"):
            st.logout()
        st.stop()

    st.sidebar.caption("Signed in: " + email)
    if st.sidebar.button("Sign out"):
        st.logout()
    return email
