import os

import pandas as pd
import streamlit as st

from football_predictions_view import (
    show_football_feedback,
    show_football_predictions,
    show_pool_draws,
    show_pool_draw_results,
)
from pick_review import NBA
from pick_review_view import show_pick_review
from results_view import show_results
from team_names import full
from subscriber_access import require_active_subscriber

DEVELOPER = "ENGR Maurizo"
APP_NAME = "Sports Predictor"

BASE = os.path.dirname(os.path.abspath(__file__))
REVIEW_HISTORY_DIR = os.environ.get("PICK_REVIEW_HISTORY_DIR") or BASE

st.set_page_config(page_title=APP_NAME + " by " + DEVELOPER, page_icon="🏆")
require_active_subscriber()
st.title("🏆 " + APP_NAME)
st.caption("NBA and football predictions. Built by " + DEVELOPER + ".")


def basketball_view():
    tab_picks, tab_results, tab_review = st.tabs(["Today's picks", "Results", "Review picks"])

    with tab_picks:
        log_path = os.path.join(BASE, "predictions_log.csv")
        if os.path.exists(log_path):
            log = pd.read_csv(log_path, dtype={"GAME_ID": str})
            latest = log[log["DATE"] == log["DATE"].max()].copy()
            latest["Game"] = latest["AWAY"].map(full) + " @ " + latest["HOME"].map(full)
            latest["Pick"] = latest["PICK"].map(full)
            latest["Confidence %"] = (
                latest["HOME_WIN_PROB"].apply(lambda p: max(p, 1 - p)) * 100
            ).round(0)
            latest["Predicted total"] = latest["PRED_TOTAL"]
            st.caption("Latest saved predictions, for " + str(log["DATE"].max()))
            st.dataframe(
                latest[["Game", "Pick", "Confidence %", "Predicted total"]],
                hide_index=True,
            )
        else:
            st.info("No predictions saved yet.")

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


sport = st.radio("Sport", ["Basketball (NBA)", "Football"], horizontal=True)
if sport == "Basketball (NBA)":
    basketball_view()
else:
    football_view()

st.divider()
st.caption("© 2026 " + DEVELOPER + ". All rights reserved.")
st.caption("Predictions are statistical estimates, not guarantees.")
