import os

import streamlit as st
from european_view import LEAGUES, show_european_basketball

from football_predictions_view import (
    show_football_feedback,
    show_football_predictions,
    show_pool_draws,
    show_pool_draw_results,
)
from pick_review import NBA
from pick_review_view import show_pick_review
from results_view import show_results
from picks_view import show_basketball_picks
from subscriber_access import require_active_subscriber

DEVELOPER = "ENGR Maurizo"
APP_NAME = "Sports Predictor"

BASE = os.path.dirname(os.path.abspath(__file__))
REVIEW_HISTORY_DIR = os.environ.get("PICK_REVIEW_HISTORY_DIR") or BASE

st.set_page_config(page_title=APP_NAME + " by " + DEVELOPER, page_icon="🏆")
require_active_subscriber()
st.title("🏆 " + APP_NAME)
st.caption("Basketball and football predictions. Built by " + DEVELOPER + ".")


def basketball_view():
    tab_picks, tab_results, tab_review = st.tabs(["Today's picks", "Results", "Review picks"])

    with tab_picks:
        show_basketball_picks(BASE)

    with tab_results:
        show_results(BASE)

    with tab_review:
        show_pick_review(REVIEW_HISTORY_DIR, NBA, session_only=True)


def football_view():
    tab_pool, tab_picks, tab_results, tab_review = st.tabs(
        ["Pool draws", "Global picks", "Results", "Review picks"]
    )
    with tab_pool:
        show_pool_draws(BASE)
    with tab_picks:
        show_football_predictions(BASE)
    with tab_results:
        show_football_feedback(BASE)
        show_pool_draw_results(BASE)
    with tab_review:
        show_pick_review(REVIEW_HISTORY_DIR, "Football", session_only=True)


sport = st.radio("Sport", ["Basketball (NBA)", *LEAGUES, "Football"], horizontal=True)
if sport == "Basketball (NBA)":
    basketball_view()
elif sport in LEAGUES:
    show_european_basketball(BASE, sport)
else:
    football_view()

st.divider()
st.caption("© 2026 " + DEVELOPER + ". All rights reserved.")
st.caption("Predictions are statistical estimates, not guarantees.")
