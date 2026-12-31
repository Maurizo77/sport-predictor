import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_NAME = "football_training.joblib"
CACHE_VERSION = 5
MODEL_VERSION = "football-poisson-goals-shots-dixon-coles-v2"
CORE_GOAL_STATS = ("GF", "GA")
SHOT_STATS = ("SF", "SA", "SH", "SHA")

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


def _prepare_matches(history_path):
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
    return matches, features, teams, stats, ratings


def train_pipeline(history_path=data_path):
    matches, features, teams, stats, ratings = _prepare_matches(history_path)
    core_features = [
        feature for feature in features
        if feature == "ELO_DIFF" or feature[2:] in CORE_GOAL_STATS
    ]
    shot_features = [
        feature for feature in features
        if feature == "ELO_DIFF" or feature[2:] in CORE_GOAL_STATS + SHOT_STATS
    ]
    core_goal_model = _fit_goals(matches.dropna(subset=core_features), core_features)
    shot_train = matches.dropna(subset=shot_features)
    shot_goal_model = None
    if shot_features != core_features and not shot_train.empty:
        shot_goal_model = _fit_goals(shot_train, shot_features)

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
    recent_by_team = recent.groupby("TEAM")[stats]
    latest_form = recent_by_team.mean()
    # Use the same minimum amount of recent goal and shot data as in training.
    goal_stats = [stat for stat in stats if stat in CORE_GOAL_STATS + SHOT_STATS]
    latest_form[goal_stats] = latest_form[goal_stats].where(
        recent_by_team.count()[goal_stats].ge(5)
    )
    latest_form = latest_form.dropna(subset=list(CORE_GOAL_STATS))
    return {
        "history_end": matches["Date"].max().date().isoformat(),
        "league_codes": matches["LEAGUE"].unique().tolist(),
        "stats": stats,
        "features": features,
        "ratings": ratings,
        "latest_form": latest_form,
        "core_goal_model": core_goal_model,
        "shot_goal_model": shot_goal_model,
        "auxiliary_models": auxiliary_models,
    }


def _fit_goals(train, features, half_life_days=None):
    frame = train[features]
    weights = None
    if half_life_days is not None:
        age = (train["Date"].max() - train["Date"]).dt.days
        weights = np.exp2(-age / half_life_days)
    home = PoissonRegressor(alpha=0.0001, max_iter=1000).fit(frame, train["FTHG"], sample_weight=weights)
    away = PoissonRegressor(alpha=0.0001, max_iter=1000).fit(frame, train["FTAG"], sample_weight=weights)
    low_scores = train["FTHG"].le(1) & train["FTAG"].le(1)
    if not low_scores.any():
        return {"features": features, "home": home, "away": away, "rho": 0.0}
    h, a = home.predict(frame.loc[low_scores]), away.predict(frame.loc[low_scores])
    home_scored = train.loc[low_scores, "FTHG"].eq(1).to_numpy()
    away_scored = train.loc[low_scores, "FTAG"].eq(1).to_numpy()
    coefficients = np.select(
        [~home_scored & ~away_scored, ~home_scored, ~away_scored],
        [-h * a, h, a],
        default=-1,
    )

    def loss(rho):
        terms = np.log1p(_bounded_rho(h, a, rho) * coefficients)
        return -np.average(terms, weights=None if weights is None else weights[low_scores])

    rho = minimize_scalar(loss, bounds=(-0.25, 0.25), method="bounded").x
    return {"features": features, "home": home, "away": away, "rho": rho}


def predict_goals(trained, frame):
    """Predict from shot form where available and from goals and Elo elsewhere."""
    core = trained["core_goal_model"]
    shots = trained["shot_goal_model"]
    has_shots = (
        frame[shots["features"]].notna().all(axis=1).to_numpy()
        if shots is not None else np.zeros(len(frame), dtype=bool)
    )
    home = np.empty(len(frame))
    away = np.empty(len(frame))
    rho = np.empty(len(frame))
    for model, mask in ((core, ~has_shots), (shots, has_shots)):
        if mask.any():
            inputs = frame.loc[mask, model["features"]]
            home[mask] = model["home"].predict(inputs)
            away[mask] = model["away"].predict(inputs)
            rho[mask] = model["rho"]
    return home, away, rho


def fixture_features(trained, home, away):
    form = trained["latest_form"]
    row = {"H_" + stat: form.loc[home, stat] for stat in trained["stats"]}
    row.update({"A_" + stat: form.loc[away, stat] for stat in trained["stats"]})
    ratings = trained["ratings"]
    row["ELO_DIFF"] = (ratings.get(home, 1500) - ratings.get(away, 1500)) / 100
    return row


def _bounded_rho(lam_home, lam_away, rho):
    # Keep each adjusted cell strictly positive, even for extreme goal rates.
    return np.clip(
        rho, -0.99 / np.maximum(lam_home, lam_away),
        np.minimum(0.99 / (lam_home * lam_away), 0.99),
    )


def goal_score_grid(lam_home, lam_away, rho=0.0):
    goals = np.arange(0, 11)
    grid = (
        poisson.pmf(goals, lam_home[:, None])[:, :, None]
        * poisson.pmf(goals, lam_away[:, None])[:, None, :]
    )
    rho = _bounded_rho(lam_home, lam_away, rho)
    grid[:, 0, 0] *= 1 - lam_home * lam_away * rho
    grid[:, 0, 1] *= 1 + lam_home * rho
    grid[:, 1, 0] *= 1 + lam_away * rho
    grid[:, 1, 1] *= 1 - rho
    return grid


def outcome_probabilities(grid):
    goals = np.arange(grid.shape[1])
    i = goals[:, None]
    j = goals[None, :]

    p_home = (grid * (i > j)).sum(axis=(1, 2))
    p_draw = (grid * (i == j)).sum(axis=(1, 2))
    p_away = (grid * (i < j)).sum(axis=(1, 2))
    norm = p_home + p_draw + p_away
    return p_home / norm, p_draw / norm, p_away / norm
