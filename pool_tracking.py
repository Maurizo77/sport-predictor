"""Archive and score weekly football pool draw forecasts."""

import os
import tempfile

import pandas as pd


HISTORY_FILE = "pool_prediction_history.csv"
RESULTS_FILE = "pool_draw_results.csv"
GAMES_FILE = "football_games.csv"


def score_pool_predictions(base):
    """Attach settled scores to archived pool rows using fixture dates and teams."""
    history_path = os.path.join(base, HISTORY_FILE)
    games_path = os.path.join(base, GAMES_FILE)
    if not os.path.exists(history_path) or not os.path.exists(games_path):
        return pd.DataFrame()

    history = pd.read_csv(history_path, encoding="utf-8-sig")
    games = pd.read_csv(games_path, encoding="utf-8-sig")
    required_history = {"COUPON_ID", "PREDICTED_AT", "FIXTURE_DATE", "DRAW_PICK", "MODEL", "HomeTeam", "AwayTeam"}
    required_games = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    if not required_history.issubset(history.columns) or not required_games.issubset(games.columns):
        return pd.DataFrame()

    history["FIXTURE_DATE"] = pd.to_datetime(history["FIXTURE_DATE"], errors="coerce")
    history["DRAW_PICK"] = history["DRAW_PICK"].astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})
    history["MODEL"] = pd.to_numeric(history["MODEL"], errors="coerce")
    games["RESULT_DATE"] = pd.to_datetime(games["Date"], dayfirst=True, format="mixed", errors="coerce")
    games["FTHG"] = pd.to_numeric(games["FTHG"], errors="coerce")
    games["FTAG"] = pd.to_numeric(games["FTAG"], errors="coerce")
    games = games.dropna(subset=["RESULT_DATE", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    games = games.sort_values("RESULT_DATE")

    home_goals = []
    away_goals = []
    result_dates = []
    for row in history.itertuples():
        candidates = games[
            games["HomeTeam"].astype(str).eq(str(row.HomeTeam))
            & games["AwayTeam"].astype(str).eq(str(row.AwayTeam))
        ]
        predicted_at = pd.to_datetime(str(row.PREDICTED_AT).replace(" WAT", ""), errors="coerce")
        if pd.notna(row.FIXTURE_DATE):
            expected_date = row.FIXTURE_DATE.normalize()
            exact = candidates[candidates["RESULT_DATE"].dt.normalize().eq(expected_date)]
            if not exact.empty:
                candidates = exact
            else:
                earliest = expected_date - pd.Timedelta(days=2)
                if pd.notna(predicted_at):
                    earliest = max(earliest, predicted_at.normalize())
                latest = max(
                    expected_date + pd.Timedelta(days=14),
                    (predicted_at.normalize() + pd.Timedelta(days=14))
                    if pd.notna(predicted_at) else expected_date + pd.Timedelta(days=14),
                )
                candidates = candidates[candidates["RESULT_DATE"].between(earliest, latest)]
                if not candidates.empty:
                    candidates = candidates.assign(
                        _DATE_DISTANCE=(candidates["RESULT_DATE"].dt.normalize() - expected_date).abs()
                    ).sort_values("_DATE_DISTANCE")
        elif pd.notna(predicted_at):
            candidates = candidates[candidates["RESULT_DATE"].between(
                predicted_at.normalize(), predicted_at.normalize() + pd.Timedelta(days=28)
            )]
        if candidates.empty:
            home_goals.append(pd.NA)
            away_goals.append(pd.NA)
            result_dates.append(pd.NaT)
        else:
            actual = candidates.iloc[0]
            home_goals.append(int(actual["FTHG"]))
            away_goals.append(int(actual["FTAG"]))
            result_dates.append(actual["RESULT_DATE"])

    history["RESULT_DATE"] = result_dates
    history["ACTUAL_HOME_GOALS"] = home_goals
    history["ACTUAL_AWAY_GOALS"] = away_goals
    settled = history["ACTUAL_HOME_GOALS"].notna() & history["ACTUAL_AWAY_GOALS"].notna()
    history["DRAW_HIT"] = pd.Series(pd.NA, index=history.index, dtype="boolean")
    history.loc[settled, "DRAW_HIT"] = (
        history.loc[settled, "ACTUAL_HOME_GOALS"] == history.loc[settled, "ACTUAL_AWAY_GOALS"]
    )
    history["RESULT_STATUS"] = settled.map({True: "Completed", False: "Pending"})

    results_path = os.path.join(base, RESULTS_FILE)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=base, suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = temporary.name
    try:
        history.to_csv(temporary_path, index=False)
        os.replace(temporary_path, results_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
    return history
