"""Review submitted match-result picks with the existing local models."""

import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

import football_model
import nba_model
from model_cache import load_model_cache, save_model_cache
from team_names import NAMES, full
from ucl_fixtures import resolve_team_name


NBA = "Basketball (NBA)"
KEEP_MARGIN = 0.05
MATCHUP = re.compile(r"\s+(vs?\.?|versus|@|[-–—])\s+", re.IGNORECASE)
PICK_LINE = re.compile(r"^(?:pick|prediction|selection)\s*:\s*(.+)$", re.IGNORECASE)


def fixture_lines(text, default_date):
    """Parse checked text as date | matchup | optional pick."""
    entries, errors = [], []
    for line_number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        pick_line = PICK_LINE.fullmatch(raw.strip())
        if pick_line and entries and not entries[-1]["pick"]:
            entries[-1]["pick"] = pick_line[1]
            continue
        parts = [part.strip() for part in raw.split("|")]
        fixture_date = default_date
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[0]):
            try:
                fixture_date = date.fromisoformat(parts.pop(0))
            except ValueError:
                errors.append(f"Line {line_number}: enter a valid date.")
                continue
        matchup = MATCHUP.split(parts[0], maxsplit=1) if parts else []
        if len(parts) > 2 or len(matchup) != 3 or not (matchup[0] and matchup[2]):
            errors.append(f"Line {line_number}: use Home vs Away | Pick.")
            continue
        home, separator, away = matchup
        if separator == "@":
            home, away = away, home
        entries.append(dict(date=fixture_date, home=home.strip(), away=away.strip(),
                            pick=parts[1] if len(parts) == 2 else ""))
    return entries, errors


def review_history_path(base, sport):
    default_path = nba_model.DATA_FILE if sport == NBA else football_model.data_path
    return Path(base) / Path(default_path).name


def load_review_model(sport, base=None):
    if sport == NBA:
        module, train = nba_model, nba_model.train_models
    else:
        module, train = football_model, football_model.train_pipeline
    source = review_history_path(base if base is not None else Path(__file__).parent, sport)
    trained = load_model_cache(module.CACHE_NAME, source, module.CACHE_VERSION)
    if trained is None:
        trained = train(source)
        save_model_cache(module.CACHE_NAME, source, module.CACHE_VERSION, trained)
    return trained


def _nba_team(name, teams):
    names = {alias: code for code, label in NAMES.items() if code in teams
             for alias in (code, label, label.split()[-1])}
    alias = resolve_team_name(name, names)
    return names.get(alias)


def review_fixture(sport, entry, trained):
    basketball = sport == NBA
    history_end = trained["data_up_to" if basketball else "history_end"]
    fixture_date = entry["date"]
    if fixture_date <= date.fromisoformat(history_end):
        raise ValueError(f"Use a fixture after {history_end}, the latest date in the model history.")
    teams = trained["latest" if basketball else "latest_form"].index
    resolve = _nba_team if basketball else resolve_team_name
    home, away = (resolve(entry[side], teams) for side in ("home", "away"))
    if home is None or away is None or home == away:
        raise ValueError("Check the home and away names. Both teams need separate entries in the model history.")

    labels = {"H": full(home) if basketball else home, "A": full(away) if basketball else away}
    if basketball:
        features = nba_model.fixture_features(trained, home, away, pd.Timestamp(fixture_date))
        frame = pd.DataFrame([features])
        if frame.isna().any(axis=None):
            raise ValueError("The model needs more recent team statistics for this fixture.")
        p_home = float(trained["win_model"].predict_proba(frame[trained["win_features"]])[0, 1])
        probabilities = {"H": p_home, "A": 1 - p_home}
        points = trained["total_model"].predict(frame[trained["total_features"]])[0]
        evidence = (
            f"Projected combined points {points:.1f}. Last 10 games, average scoring margin "
            f"{features['FORM_MARGIN_HOME']:+.1f} home and {features['FORM_MARGIN_AWAY']:+.1f} away."
        )
        version = nba_model.MODEL_VERSION
    else:
        features = football_model.fixture_features(trained, home, away)
        frame = pd.DataFrame([features], columns=trained["features"])
        if frame[trained["core_goal_model"]["features"]].isna().any(axis=None):
            raise ValueError("The model needs more recent team statistics for this fixture.")
        home_goals, away_goals, rho = football_model.predict_goals(trained, frame)
        grid = football_model.goal_score_grid(home_goals, away_goals, rho)
        probabilities = {key: float(value[0]) for key, value in zip(
            ("H", "D", "A"), football_model.outcome_probabilities(grid)
        )}
        labels["D"] = "Draw"
        evidence = f"Expected goals {home_goals[0]:.2f} home and {away_goals[0]:.2f} away."
        version = football_model.MODEL_VERSION

    model_pick = max(probabilities, key=probabilities.get)
    submitted = entry["pick"]
    original = None
    if submitted:
        original = {
            "1": "H", "home": "H", "home win": "H",
            "2": "A", "away": "A", "away win": "A",
            "x": "D", "draw": "D",
        }.get(submitted.casefold())
        if original is None:
            selected = resolve(submitted, teams)
            original = {home: "H", away: "A"}.get(selected)
        if original not in probabilities:
            raise ValueError("Use a team name, Home, Away, or Draw for football.")

    recommendation, decision = None, "No pick supplied"
    reason = evidence
    if original:
        gap = probabilities[model_pick] - probabilities[original]
        recommendation = original if gap <= KEEP_MARGIN else model_pick
        decision = "Keep" if original == recommendation else "Change"
        if original == model_pick:
            reason = f"{labels[original]} is the most likely outcome at {probabilities[original]:.1%}. {evidence}"
        else:
            reason = (
                f"{labels[original]} {probabilities[original]:.1%}, "
                f"compared with {labels[model_pick]} {probabilities[model_pick]:.1%}. "
                f"Gap {gap * 100:.1f} percentage points. {evidence}"
            )
    return {
        "sport": sport, "date": fixture_date.isoformat(), "home": home, "away": away,
        "fixture": f"{labels['H']} vs {labels['A']}", "submitted": submitted,
        "original": original, "recommendation": recommendation, "decision": decision,
        "model_pick": model_pick, "probabilities": probabilities, "labels": labels,
        "reason": reason, "history_end": history_end, "model_version": version,
    }


def save_reviews(database, reviews):
    saved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY, saved TEXT, payload TEXT)"
        )
        connection.executemany(
            "INSERT INTO reviews (saved, payload) VALUES (?, ?)",
            [(saved, json.dumps(review)) for review in reviews],
        )


def load_reviews(database, sport):
    if not Path(database).is_file():
        return []
    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute("SELECT saved, payload FROM reviews ORDER BY id DESC").fetchall()
    return [dict(review, saved=saved) for saved, payload in rows
            if (review := json.loads(payload))["sport"] == sport]


def completed_outcomes(base, sport):
    """Match against completed history by exact home, away and fixture date."""
    if sport == NBA:
        games = pd.read_csv(Path(base) / "nba_games.csv", usecols=["GAME_DATE", "MATCHUP", "WL"])
        home_games = games.loc[games["WL"].isin(["W", "L"])]
        teams = home_games["MATCHUP"].str.extract(r"^(\w+) vs\. (\w+)$").dropna()
        return {(home_games.at[idx, "GAME_DATE"], home, away):
                "H" if home_games.at[idx, "WL"] == "W" else "A"
                for idx, (home, away) in teams.iterrows()}
    games = pd.read_csv(Path(base) / "football_games.csv", usecols=["Date", "HomeTeam", "AwayTeam", "FTR"])
    games = games[games["FTR"].isin(["H", "D", "A"])].copy()
    games["Date"] = pd.to_datetime(games["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
    return {(game.Date, game.HomeTeam, game.AwayTeam): game.FTR
            for game in games.itertuples(index=False)}
