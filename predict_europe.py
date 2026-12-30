"""Local EuroLeague and EuroCup forecasts from the public competition schedules."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from event_time import nba_event_time_wat


LEAGUES = {"EuroLeague": "E", "EuroCup": "U"}
BASE = Path(__file__).resolve().parent
FEATURES = ["home_margin", "away_margin", "home_scoring", "away_scoring"]


def schedule(code, year):
    url = f"https://api-live.euroleague.net/v2/competitions/{code}/seasons/{code}{year}/games"
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    feed = response.json()
    if len(feed["data"]) != feed["total"]:
        raise ValueError("Incomplete schedule")
    return feed["data"]


def build_data(games, now):
    history = []
    upcoming = []
    for game in games:
        start = datetime.fromisoformat(game["utcDate"])
        home, away = game["local"], game["road"]
        row = dict(id=game["identifier"], start=start, home=home["club"]["code"],
                   away=away["club"]["code"])
        if game["played"] and start < now:
            if min(home["score"], away["score"]) <= 0 or home["score"] == away["score"]:
                continue
            history.append(dict(row, margin=home["score"] - away["score"],
                                total=home["score"] + away["score"]))
        elif (not game["played"] and game["confirmedDate"] and game["confirmedHour"]
              and now < start <= now + timedelta(days=7)):
            upcoming.append(dict(row, home_name=home["club"]["name"],
                                 away_name=away["club"]["name"]))
    results = pd.DataFrame(history).drop_duplicates("id").sort_values("start")
    teams = pd.concat([
        results.assign(team=results.home, scoring=(results.total + results.margin) / 2),
        results.assign(team=results.away, scoring=(results.total - results.margin) / 2,
                       margin=-results.margin),
    ]).sort_values("start")
    form = teams.groupby("team")[["margin", "scoring"]].transform(
        lambda values: values.rolling(10, min_periods=5).mean()
    )
    teams[["margin", "scoring"]] = form
    for side in ("home", "away"):
        # Only games strictly before tipoff contribute to historical features.
        prior = teams[["start", "team", "margin", "scoring"]].rename(
            columns={"team": side, "margin": side + "_margin", "scoring": side + "_scoring"}
        )
        results = pd.merge_asof(results, prior, on="start", by=side, allow_exact_matches=False)
    latest = teams.groupby("team").tail(1).set_index("team")
    fixtures = pd.DataFrame(upcoming, columns=["id", "start", "home", "away", "home_name", "away_name"])
    for side in ("home", "away"):
        for stat in ("margin", "scoring"):
            fixtures[side + "_" + stat] = fixtures[side].map(latest[stat])
    return results.dropna(subset=FEATURES), fixtures.dropna(subset=FEATURES).sort_values("start")


def forecast(results, fixtures):
    winners = make_pipeline(StandardScaler(), LogisticRegression())
    totals = make_pipeline(StandardScaler(), Ridge())
    winners.fit(results[FEATURES], results.margin > 0)
    totals.fit(results[FEATURES], results.total)
    output = fixtures.copy()
    output["home_probability"] = winners.predict_proba(fixtures[FEATURES])[:, 1]
    output["projected_total"] = totals.predict(fixtures[FEATURES]).round(1)
    return output


def settle_picks(log, games):
    scores = {
        game["identifier"]: (game["local"]["score"], game["road"]["score"])
        for game in games
        if game["played"] and min(game["local"]["score"], game["road"]["score"]) > 0
        and game["local"]["score"] != game["road"]["score"]
    }
    for index, pick in log.iterrows():
        if pick.id in scores:
            home, away = scores[pick.id]
            log.loc[index, "home_score"] = home
            log.loc[index, "away_score"] = away
            log.loc[index, "winner"] = pick.home_name if home > away else pick.away_name


def refresh(league, now):
    code = LEAGUES[league]
    year = now.year if now.month >= 7 else now.year - 1
    games = schedule(code, year - 1) + schedule(code, year)
    results, fixtures = build_data(games, now)
    cutoff = int(len(results) * 0.8)
    test = forecast(results.iloc[:cutoff], results.iloc[cutoff:])
    correct = ((test.home_probability >= 0.5) == (test.margin > 0)).sum()
    print(f"{league} historical test: {correct}/{len(test)} winners, "
          f"home-only baseline {(test.margin > 0).sum()}/{len(test)}, "
          f"total MAE {(test.total - test.projected_total).abs().mean():.1f}")
    path = BASE / f"{code}_basketball_picks.csv"
    columns = ["id", "recorded", "start", "tipoff", "home_name", "away_name", "pick",
               "confidence", "projected_total", "winner"]
    log = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    log["winner"] = log["winner"].astype(object)
    for column in ("home_score", "away_score"):
        if column not in log:
            log[column] = pd.NA
    fresh = fixtures[~fixtures.id.isin(log.id)]
    if not fresh.empty:
        picks = forecast(results, fresh)
        recorded = datetime.now(timezone.utc)
        picks = picks[picks.start > recorded].copy()
        picks["recorded"] = recorded.isoformat()
        picks["tipoff"] = picks.start.map(lambda date: nba_event_time_wat(date.isoformat()))
        picks["pick"] = picks.home_name.where(picks.home_probability >= 0.5, picks.away_name)
        picks["confidence"] = (0.5 + (picks.home_probability - 0.5).abs()).round(3)
        picks["winner"] = ""
        picks["start"] = picks.start.map(lambda date: date.isoformat())
        log = pd.concat([log, picks[columns]], ignore_index=True)
        fresh = picks
    settle_picks(log, games)
    with NamedTemporaryFile(dir=BASE, delete=False, suffix=".tmp") as temp:
        log.to_csv(temp, index=False)
    Path(temp.name).replace(path)
    print(f"{len(fresh)} new picks, {len(fixtures)} eligible games in the next seven days.")


if __name__ == "__main__":
    failed = False
    for league in LEAGUES:
        try:
            refresh(league, datetime.now(timezone.utc))
        except (requests.RequestException, ValueError, KeyError, OSError) as error:
            print(f"{league} refresh failed: {error}")
            failed = True
    raise SystemExit(int(failed))
