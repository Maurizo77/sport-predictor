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
    excluded = []
    for row in history.itertuples():
        candidates = games[
            games["HomeTeam"].astype(str).eq(str(row.HomeTeam))
            & games["AwayTeam"].astype(str).eq(str(row.AwayTeam))
        ]
        predicted_at = pd.to_datetime(str(row.PREDICTED_AT).replace(" WAT", ""), errors="coerce")
        coupon = pd.to_datetime(row.COUPON_ID, errors="coerce")
        expected = row.FIXTURE_DATE if pd.notna(row.FIXTURE_DATE) else coupon
        # A missing kickoff date must never let a later coupon settle this one.
        invalid = pd.isna(coupon) or pd.isna(predicted_at) or abs((expected - coupon).days) > 2
        excluded.append(invalid)
        if invalid:
            candidates = candidates.iloc[:0]
        else:
            earliest = max(coupon - pd.Timedelta(days=2), predicted_at.normalize())
            latest = coupon + pd.Timedelta(days=2)
            candidates = candidates[candidates["RESULT_DATE"].between(earliest, latest)]
            if pd.notna(row.FIXTURE_DATE):
                candidates = candidates[candidates["RESULT_DATE"].eq(expected)]
            if len(candidates) != 1:
                candidates = candidates.iloc[:0]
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
    matched = history["RESULT_DATE"].notna()
    duplicate = matched & history.duplicated(["HomeTeam", "AwayTeam", "RESULT_DATE"], keep=False)
    history.loc[duplicate, ["RESULT_DATE", "ACTUAL_HOME_GOALS", "ACTUAL_AWAY_GOALS"]] = pd.NA
    excluded = pd.Series(excluded, index=history.index) | duplicate
    # An archived coupon repeated under a different week is not an open forecast.
    for _, group in history.groupby("COUPON_ID"):
        if group["RESULT_DATE"].notna().any():
            continue
        pairs = set(zip(group["HomeTeam"], group["AwayTeam"]))
        for _, completed in history.loc[matched & ~duplicate].groupby("COUPON_ID"):
            if pairs == set(zip(completed["HomeTeam"], completed["AwayTeam"])):
                excluded.loc[group.index] = True
                break
    settled = history["ACTUAL_HOME_GOALS"].notna() & history["ACTUAL_AWAY_GOALS"].notna()
    history["DRAW_HIT"] = pd.Series(pd.NA, index=history.index, dtype="boolean")
    history.loc[settled, "DRAW_HIT"] = (
        history.loc[settled, "ACTUAL_HOME_GOALS"] == history.loc[settled, "ACTUAL_AWAY_GOALS"]
    )
    history["RESULT_STATUS"] = settled.map({True: "Completed", False: "Pending"})
    history.loc[excluded, "RESULT_STATUS"] = "Excluded"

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
