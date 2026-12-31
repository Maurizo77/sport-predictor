import os

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "nba_games.csv")
CACHE_NAME = "nba_models.joblib"
CACHE_VERSION = 2
MODEL_VERSION = "nba-logistic-boosted-form-elo-v2"


def prepare_games(history_path=DATA_FILE):
    data = pd.read_csv(history_path)
    data["GAME_DATE"] = pd.to_datetime(data["GAME_DATE"])
    data = data.sort_values(["TEAM_ID", "GAME_DATE"])

    data["IS_HOME"] = data["MATCHUP"].str.contains("vs.", regex=False)
    data["WIN"] = (data["WL"] == "W").astype(int)
    data["PTS_AGAINST"] = data["PTS"] - data["PLUS_MINUS"]
    data["POSS"] = data["FGA"] + 0.44 * data["FTA"] - data["OREB"] + data["TOV"]
    data["REST_DAYS"] = (
        data.groupby("TEAM_ID")["GAME_DATE"].diff().dt.days.clip(upper=7)
    )

    def rolling(column, window, min_periods, shift):
        return data.groupby("TEAM_ID")[column].transform(
            lambda series: series.shift(shift).rolling(window, min_periods=min_periods).mean()
        )

    def add_features(shift, tag):
        data["FORM_WIN" + tag] = rolling("WIN", 10, 10, shift)
        data["FORM_MARGIN" + tag] = rolling("PLUS_MINUS", 10, 10, shift)
        data["LONG_MARGIN" + tag] = rolling("PLUS_MINUS", 30, 10, shift)
        data["AVG_PTS" + tag] = rolling("PTS", 10, 5, shift)
        data["AVG_PTS_AGAINST" + tag] = rolling("PTS_AGAINST", 10, 5, shift)
        data["AVG_POSS" + tag] = rolling("POSS", 10, 5, shift)

    add_features(1, "")
    add_features(0, "_NOW")

    stats = [
        "FORM_WIN", "FORM_MARGIN", "LONG_MARGIN", "AVG_PTS",
        "AVG_PTS_AGAINST", "AVG_POSS",
    ]
    cols = stats + ["REST_DAYS"]
    home_rows = data[data["IS_HOME"]][
        ["GAME_ID", "GAME_DATE", "TEAM_ID", "WIN", "PTS"] + cols
    ]
    away_rows = data[~data["IS_HOME"]][["GAME_ID", "TEAM_ID", "PTS"] + cols]
    games = home_rows.merge(away_rows, on="GAME_ID", suffixes=("_HOME", "_AWAY"))
    games = games.sort_values("GAME_DATE")

    ratings = {}
    elo_diff = []
    for game in games.itertuples():
        rating_home = ratings.get(game.TEAM_ID_HOME, 1500)
        rating_away = ratings.get(game.TEAM_ID_AWAY, 1500)
        elo_diff.append((rating_home - rating_away) / 100)
        expected = 1 / (1 + 10 ** ((rating_away - rating_home - 100) / 400))
        change = 20 * (game.WIN - expected)
        ratings[game.TEAM_ID_HOME] = rating_home + change
        ratings[game.TEAM_ID_AWAY] = rating_away - change
    games["ELO_DIFF"] = elo_diff

    games = games.dropna()
    games["TOTAL"] = games["PTS_HOME"] + games["PTS_AWAY"]
    win_names = ["FORM_WIN", "FORM_MARGIN", "LONG_MARGIN", "REST_DAYS"]
    total_names = ["AVG_PTS", "AVG_PTS_AGAINST", "AVG_POSS", "REST_DAYS"]
    win_features = [n + s for n in win_names for s in ["_HOME", "_AWAY"]] + ["ELO_DIFF"]
    total_features = [n + s for n in total_names for s in ["_HOME", "_AWAY"]]

    return data, games, ratings, stats, win_features, total_features


def fit_winners(games, win_features):
    return VotingClassifier(
        estimators=[
            ("logistic", LogisticRegression(max_iter=1000)),
            ("boosted", HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=8,
                min_samples_leaf=45,
                l2_regularization=8,
                random_state=42,
            )),
        ],
        voting="soft",
    ).fit(games[win_features], games["WIN"])


def train_models(history_path=DATA_FILE):
    data, games, ratings, stats, win_features, total_features = prepare_games(history_path)
    win_model = fit_winners(games, win_features)
    total_model = LinearRegression().fit(games[total_features], games["TOTAL"])
    latest = data.groupby("TEAM_ID").tail(1).set_index("TEAM_ABBREVIATION")

    return {
        "data_up_to": data["GAME_DATE"].max().date().isoformat(),
        "stats": stats,
        "win_features": win_features,
        "total_features": total_features,
        "ratings": ratings,
        "latest": latest,
        "win_model": win_model,
        "total_model": total_model,
    }


def fixture_features(trained, home, away, fixture_date):
    latest = trained["latest"]
    h = latest.loc[home]
    a = latest.loc[away]
    row = {}
    for column in trained["stats"]:
        row[column + "_HOME"] = h[column + "_NOW"]
        row[column + "_AWAY"] = a[column + "_NOW"]
    row["REST_DAYS_HOME"] = min((fixture_date - h["GAME_DATE"]).days, 7)
    row["REST_DAYS_AWAY"] = min((fixture_date - a["GAME_DATE"]).days, 7)
    ratings = trained["ratings"]
    row["ELO_DIFF"] = (
        ratings.get(h["TEAM_ID"], 1500) - ratings.get(a["TEAM_ID"], 1500)
    ) / 100
    return row
