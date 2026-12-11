import os

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_NAME = "football_training.joblib"
CACHE_VERSION = 4
MODEL_VERSION = "football-poisson-form-elo-v1-flex-count-lines"

FORM_TARGETS = {
    "GF": ("FTHG", "FTAG"), "GA": ("FTAG", "FTHG"),
    "SF": ("HST", "AST"), "SA": ("AST", "HST"),
    "SH": ("HS", "AS"), "SHA": ("AS", "HS"),
    "CF": ("HC", "AC"), "CA": ("AC", "HC"),
    "YF": ("HY", "AY"), "YA": ("AY", "HY"),
    "RF": ("HR", "AR"), "RA": ("AR", "HR"),
    "HTF": ("HTHG", "HTAG"), "HTA": ("HTAG", "HTHG"),
    "FOULS_FOR": ("HF", "AF"), "FOULS_AGAINST": ("AF", "HF"),
    "OFFSIDES_FOR": ("HO", "AO"), "OFFSIDES_AGAINST": ("AO", "HO"),
}

data_path = os.path.join(BASE, "football_games.csv")


def train_pipeline(history_path=data_path):
    matches = pd.read_csv(history_path)
    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")
    matches = matches.dropna(subset=["FTHG", "FTAG"])
    matches = matches.sort_values("Date").reset_index(drop=True)
    matches["MATCH_ID"] = matches.index

    def margin_factor(goal_diff):
        if goal_diff <= 1:
            return 1.0
        if goal_diff == 2:
            return 1.5
        return (11 + goal_diff) / 8

    ratings = {}
    elo_diff = []
    for row in matches.itertuples():
        rating_home = ratings.get(row.HomeTeam, 1500)
        rating_away = ratings.get(row.AwayTeam, 1500)
        elo_diff.append((rating_home - rating_away) / 100)
        expected = 1 / (1 + 10 ** ((rating_away - rating_home - 70) / 400))
        if row.FTHG > row.FTAG:
            result = 1.0
        elif row.FTHG == row.FTAG:
            result = 0.5
        else:
            result = 0.0
        change = 20 * margin_factor(abs(row.FTHG - row.FTAG)) * (result - expected)
        ratings[row.HomeTeam] = rating_home + change
        ratings[row.AwayTeam] = rating_away - change
    matches["ELO_DIFF"] = elo_diff

    stats = []
    available_form_targets = {}
    for form_stat, (home_target, away_target) in FORM_TARGETS.items():
        if home_target not in matches.columns or away_target not in matches.columns:
            continue
        home_values = pd.to_numeric(matches[home_target], errors="coerce")
        away_values = pd.to_numeric(matches[away_target], errors="coerce")
        if min(home_values.notna().sum(), away_values.notna().sum()) < 500:
            continue
        stats.append(form_stat)
        available_form_targets[form_stat] = (home_values, away_values)
    if not stats:
        raise ValueError("No historical match statistics are available for team form.")

    home = matches[["MATCH_ID", "Date", "HomeTeam"]].rename(columns={"HomeTeam": "TEAM"}).copy()
    away = matches[["MATCH_ID", "Date", "AwayTeam"]].rename(columns={"AwayTeam": "TEAM"}).copy()
    for form_stat, (home_values, away_values) in available_form_targets.items():
        home[form_stat] = home_values.to_numpy()
        away[form_stat] = away_values.to_numpy()

    teams = pd.concat([home, away]).sort_values(["TEAM", "Date"])
    for col in stats:
        teams[col + "_AVG"] = teams.groupby("TEAM")[col].transform(
            lambda series: series.shift(1).rolling(10, min_periods=5).mean()
        )

    form_cols = [col + "_AVG" for col in stats]
    home_form = teams[["MATCH_ID", "TEAM"] + form_cols].rename(
        columns={"TEAM": "HomeTeam", **{col + "_AVG": "H_" + col for col in stats}}
    )
    away_form = teams[["MATCH_ID", "TEAM"] + form_cols].rename(
        columns={"TEAM": "AwayTeam", **{col + "_AVG": "A_" + col for col in stats}}
    )
    matches = matches.merge(home_form, on=["MATCH_ID", "HomeTeam"])
    matches = matches.merge(away_form, on=["MATCH_ID", "AwayTeam"])

    features = ["H_" + col for col in stats] + ["A_" + col for col in stats] + ["ELO_DIFF"]
    train = matches.dropna(subset=features + ["FTHG", "FTAG"])
    home_model = PoissonRegressor(alpha=0.0001, max_iter=1000)
    home_model.fit(train[features], train["FTHG"])
    away_model = PoissonRegressor(alpha=0.0001, max_iter=1000)
    away_model.fit(train[features], train["FTAG"])

    # Auxiliary match-stat estimates use only pre-match form/Elo features and
    # completed historical targets; bookmaker prices do not enter these models.
    auxiliary_models = {}
    auxiliary_targets = (
        "HC", "AC", "HTHG", "HTAG", "HY", "AY", "HR", "AR", "HS", "AS",
        "HST", "AST", "HF", "AF", "HO", "AO",
    )
    for target in auxiliary_targets:
        if target not in matches.columns:
            continue
        target_values = pd.to_numeric(matches[target], errors="coerce")
        available = (
            target_values.notna() & (target_values >= 0)
            & matches[features].notna().all(axis=1)
        )
        auxiliary_train = matches.loc[available].copy()
        auxiliary_train["_AUX_TARGET"] = target_values.loc[available]
        if len(auxiliary_train) < 500:
            print("Not enough completed data to train the", target, "estimate.")
            continue
        auxiliary_model = PoissonRegressor(alpha=0.01, max_iter=1000)
        auxiliary_model.fit(auxiliary_train[features], auxiliary_train["_AUX_TARGET"])
        auxiliary_models[target] = auxiliary_model

    recent = teams.groupby("TEAM").tail(10)
    latest_form = recent.groupby("TEAM")[stats].mean()
    latest_form = latest_form[recent.groupby("TEAM").size() >= 5]
    return {
        "history_end": matches["Date"].max().date().isoformat(),
        "league_codes": matches["LEAGUE"].unique().tolist(),
        "stats": stats,
        "features": features,
        "ratings": ratings,
        "latest_form": latest_form,
        "home_model": home_model,
        "away_model": away_model,
        "auxiliary_models": auxiliary_models,
    }


def fixture_features(trained, home, away):
    form = trained["latest_form"]
    row = {"H_" + stat: form.loc[home, stat] for stat in trained["stats"]}
    row.update({"A_" + stat: form.loc[away, stat] for stat in trained["stats"]})
    ratings = trained["ratings"]
    row["ELO_DIFF"] = (ratings.get(home, 1500) - ratings.get(away, 1500)) / 100
    return row


def goal_score_grid(lam_home, lam_away):
    goals = np.arange(0, 11)
    return (
        poisson.pmf(goals, lam_home[:, None])[:, :, None]
        * poisson.pmf(goals, lam_away[:, None])[:, None, :]
    )


def outcome_probabilities(grid):
    goals = np.arange(grid.shape[1])
    i = goals[:, None]
    j = goals[None, :]

    p_home = (grid * (i > j)).sum(axis=(1, 2))
    p_draw = (grid * (i == j)).sum(axis=(1, 2))
    p_away = (grid * (i < j)).sum(axis=(1, 2))
    norm = p_home + p_draw + p_away
    return p_home / norm, p_draw / norm, p_away / norm
