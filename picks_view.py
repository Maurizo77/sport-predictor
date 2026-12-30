import os

import pandas as pd
import streamlit as st

from team_names import full
from event_time import NIGERIA_TIMEZONE

MIN_TOTAL_GAMES = 50
MIN_TOTAL_RATE = 0.70


def total_line_comparison(projection, line, errors):
    """Replay prior forecast errors around today's projection at the offered line."""
    gap = round(projection - line, 1)
    comparison = {"Line": line, "Model − line": gap, "Past games": len(errors)}
    if len(errors) < MIN_TOTAL_GAMES:
        return {**comparison, "Selection": "Insufficient history"}
    totals = (projection + errors).round(1)
    over = (totals > line).mean()
    under = (totals < line).mean()
    selection = "Pass"
    if over >= MIN_TOTAL_RATE:
        selection = f"Over {line:.1f}"
    elif under >= MIN_TOTAL_RATE:
        selection = f"Under {line:.1f}"
    return {
        **comparison, "Over": f"{over:.1%}", "Under": f"{under:.1%}",
        "Push": f"{(totals == line).mean():.1%}", "Selection": selection,
    }


def show_total_lines(base, latest):
    kickoff = pd.to_datetime(
        latest["Event time (WAT)"].str.replace(" WAT", "", regex=False),
        format="%Y-%m-%d %H:%M", errors="coerce",
    )
    now = pd.Timestamp.now(tz=NIGERIA_TIMEZONE).tz_localize(None)
    upcoming = latest.loc[kickoff > now].copy()
    if upcoming.empty:
        st.info("No upcoming NBA games with a confirmed start time in the latest forecast.")
        return
    results_path = os.path.join(base, "results_log.csv")
    try:
        results = pd.read_csv(results_path, dtype={"GAME_ID": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        results = pd.DataFrame()
    required = {"DATE", "MODEL_VERSION", "GAME_ID", "REAL_TOTAL", "PRED_TOTAL"}
    if required.issubset(results.columns):
        results = results.drop_duplicates("GAME_ID", keep="last").copy()
        results["DATE"] = pd.to_datetime(results["DATE"], errors="coerce")
        results["Error"] = (
            pd.to_numeric(results["REAL_TOTAL"], errors="coerce")
            - pd.to_numeric(results["PRED_TOTAL"], errors="coerce")
        )
    else:
        results = pd.DataFrame(columns=["MODEL_VERSION", "Error"])
        results["DATE"] = pd.Series(dtype="datetime64[ns]")
    st.subheader("Compare NBA totals with your site's lines")
    st.caption(
        "Enter the full-game points line for each game. The comparison applies earlier errors "
        f"from the same model to today's projection. A selection requires at least {MIN_TOTAL_GAMES} games "
        f"and {MIN_TOTAL_RATE:.0%} on one side. A push means the total equals the line."
    )
    table = upcoming[["Game", "Event time (WAT)", "Predicted total"]].copy()
    table["Market line"] = float("nan")
    edited = st.data_editor(
        table, hide_index=True, disabled=["Game", "Event time (WAT)", "Predicted total"],
        column_config={"Market line": st.column_config.NumberColumn(
            min_value=0.5, max_value=500.0, step=0.5, format="%.1f"
        )},
        key="nba_lines_" + "_".join(upcoming["GAME_ID"]), use_container_width=True,
    )
    comparisons = []
    for index, line in edited["Market line"].dropna().items():
        if line % 0.5:
            st.warning("Enter a whole or half-point NBA total.")
            continue
        game = upcoming.loc[index]
        projection = pd.to_numeric(game["PRED_TOTAL"], errors="coerce")
        if pd.isna(projection):
            continue
        prior = results["DATE"] < pd.Timestamp(game["DATE"])
        errors = results.loc[prior & results["MODEL_VERSION"].eq(game.get("MODEL_VERSION")), "Error"].dropna()
        comparisons.append({
            "Game": game["Game"], "Predicted total": projection,
            **total_line_comparison(projection, line, errors),
        })
    if comparisons:
        st.dataframe(pd.DataFrame(comparisons), hide_index=True, use_container_width=True)


def show_basketball_picks(base):
    log_path = os.path.join(base, "predictions_log.csv")
    if not os.path.exists(log_path):
        st.info("No predictions saved yet.")
        return

    log = pd.read_csv(log_path, dtype={"GAME_ID": str})
    latest = log[log["DATE"] == log["DATE"].max()].copy()
    latest = latest.drop_duplicates("GAME_ID", keep="last").reset_index(drop=True)

    injuries = None
    injuries_path = os.path.join(base, "injuries_log.csv")
    if os.path.exists(injuries_path):
        injuries = pd.read_csv(injuries_path)
        if injuries.empty:
            injuries = None

    latest["Game"] = latest["AWAY"].map(full) + " @ " + latest["HOME"].map(full)
    if "EVENT_TIME_WAT" not in latest:
        latest["EVENT_TIME_WAT"] = "Time unavailable"
    latest["Event time (WAT)"] = latest["EVENT_TIME_WAT"].fillna("Time unavailable")
    latest["Pick"] = latest["PICK"].map(full)
    latest["Confidence %"] = (
        latest["HOME_WIN_PROB"].apply(lambda p: max(p, 1 - p)) * 100
    ).round(0)
    latest["Predicted total"] = latest["PRED_TOTAL"]
    columns = ["Game", "Event time (WAT)", "Pick", "Confidence %", "Predicted total"]

    st.caption("Latest saved predictions, for " + str(log["DATE"].max()))
    st.dataframe(
        latest[columns],
        hide_index=True,
        use_container_width=True,
        column_config={
            "Confidence %": st.column_config.NumberColumn(format="%.0f%%"),
            "Predicted total": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    show_total_lines(base, latest)

    if injuries is not None:
        st.subheader("Injury report for these teams")
        st.caption(
            "Source: ESPN's free injury feed (unofficial), fetched "
            + str(injuries["FETCHED"].iloc[0])
            + ". A heads-up, not a guarantee: statuses can lag behind the latest news, "
            "and the list doesn't say who the key players are."
        )
        names = set(latest["AWAY"].map(full)) | set(latest["HOME"].map(full))
        view = injuries[injuries["TEAM"].isin(names)].sort_values(["TEAM", "STATUS"])
        with st.expander("Injury report details"):
            st.dataframe(
                view[["TEAM", "PLAYER", "POSITION", "STATUS", "PROBLEM", "RETURN", "NOTE"]],
                hide_index=True,
                use_container_width=True,
            )
