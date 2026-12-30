import os

import pandas as pd
import streamlit as st

from predict_europe import LEAGUES


def show_european_basketball(base, league):
    path = os.path.join(base, f"{LEAGUES[league]}_basketball_picks.csv")
    if not os.path.isfile(path):
        st.info("No saved forecasts available.")
        return
    log = pd.read_csv(path)
    started = pd.to_datetime(log.start, utc=True) <= pd.Timestamp.now(tz="UTC")
    upcoming = log[~started & log.winner.isna()]
    picks_tab, results_tab = st.tabs(["Upcoming picks", "Results"])
    with picks_tab:
        if upcoming.empty:
            st.info("No upcoming forecasts saved.")
        else:
            table = upcoming[["tipoff", "away_name", "home_name", "pick", "confidence", "projected_total"]].copy()
            table.confidence = table.confidence.map("{:.1%}".format)
            table.columns = ["Tipoff", "Away", "Home", "Pick", "Win chance", "Projected total"]
            st.dataframe(table, hide_index=True)
    with results_tab:
        show_european_results(log[started | log.winner.notna()])


def show_european_results(games):
    st.caption("Final scores appear after the next results update.")
    if games.empty:
        st.info("No games have started yet.")
        return
    settled = games[games.winner.notna()]
    if not settled.empty:
        wins = (settled.pick == settled.winner).sum()
        st.metric("Accuracy", f"{wins / len(settled):.1%}", f"{wins} correct of {len(settled)}",
                  delta_color="off")
    table = games.sort_values("start", ascending=False).copy()
    table["Result"] = (table.pick == table.winner).map({True: "Correct", False: "Wrong"})
    table.loc[table.winner.isna(), "Result"] = "Pending"
    table["Win chance"] = table.confidence.map("{:.1%}".format)
    table["Actual total"] = pd.Series(index=table.index, dtype="Int64")
    table["Final score"] = ""
    if {"home_score", "away_score"}.issubset(table.columns):
        scored = table.home_score.notna() & table.away_score.notna()
        home = table.loc[scored, "home_score"].astype(int)
        away = table.loc[scored, "away_score"].astype(int)
        table.loc[scored, "Final score"] = away.astype(str) + "–" + home.astype(str)
        table.loc[scored, "Actual total"] = away + home
    table["Total error"] = (table["Actual total"] - table.projected_total).abs().round(1)
    table = table.rename(columns={"tipoff": "Tipoff", "away_name": "Away", "home_name": "Home",
                                  "pick": "Pick", "winner": "Winner", "projected_total": "Projected total"})
    st.dataframe(table[["Tipoff", "Away", "Home", "Pick", "Win chance", "Winner", "Result",
                        "Final score", "Projected total", "Actual total", "Total error"]], hide_index=True)
