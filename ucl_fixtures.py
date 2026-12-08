"""Fetch upcoming Champions League fixtures without requesting betting prices."""

import json
import os
import pandas as pd
import requests


EVENTS_URL = "https://api.the-odds-api.com/v4/sports/soccer_uefa_champs_league/events"
SCORES_URL = "https://api.the-odds-api.com/v4/sports/soccer_uefa_champs_league/scores"
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "ucl_events.json")
CACHE_SCORES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "ucl_scores.json")
CACHE_HOURS = 6
TEAM_ALIASES = {
    "parissaintgermain": "Paris SG", "psg": "Paris SG",
    "fcbarcelona": "Barcelona", "atleticodemadrid": "Ath Madrid",
    "athleticbilbao": "Ath Bilbao", "athleticclub": "Ath Bilbao",
    "atleticomadrid": "Ath Madrid", "manchestercity": "Man City",
    "manchesterunited": "Man United", "tottenhamhotspur": "Tottenham",
    "westhamunited": "West Ham", "newcastleunited": "Newcastle",
    "sportinglisbon": "Sporting CP", "sportingclubedeportugal": "Sporting CP",
    "intermilan": "Inter", "internazionale": "Inter",
    "acmilan": "Milan", "asroma": "Roma", "borussiadortmund": "Dortmund",
    "bayerleverkusen": "Leverkusen", "bayer04leverkusen": "Leverkusen",
    "rbleipzig": "RB Leipzig",
}


def resolve_team_name(name, known_teams):
    """Resolve a fixture-feed team to a historical name, or return None."""
    normalize = lambda value: "".join(ch.lower() for ch in str(value) if ch.isalnum())
    team_index = {normalize(team): team for team in known_teams}
    source = normalize(name)
    if source in team_index:
        return team_index[source]
    alias = TEAM_ALIASES.get(source)
    return team_index.get(normalize(alias)) if alias else None


def _read_cached_events():
    try:
        with open(CACHE_FILE, encoding="utf-8") as handle:
            cache = json.load(handle)
        age = pd.Timestamp.now(tz="UTC").timestamp() - float(cache.get("saved_at", 0))
        if age <= CACHE_HOURS * 3600:
            return cache.get("events", [])
    except (OSError, ValueError, TypeError):
        pass
    return None


def _save_cached_events(events):
    try:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        temporary = CACHE_FILE + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"saved_at": pd.Timestamp.now(tz="UTC").timestamp(), "events": events}, handle)
        os.replace(temporary, CACHE_FILE)
    except OSError:
        pass


def _fetch_events():
    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        return _read_cached_events() or []
    try:
        response = requests.get(EVENTS_URL, params={"apiKey": api_key}, timeout=20)
        response.raise_for_status()
        events = response.json()
        if isinstance(events, list):
            _save_cached_events(events)
            return events
    except (requests.RequestException, ValueError):
        pass
    return _read_cached_events() or []


def get_ucl_results(days_from=3):
    """Return completed UCL scores; this scores endpoint costs 2 daily API credits."""
    api_key = os.environ.get("ODDS_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        response = requests.get(
            SCORES_URL, params={"apiKey": api_key, "daysFrom": days_from}, timeout=20
        )
        response.raise_for_status()
        results = response.json()
        if isinstance(results, list):
            try:
                os.makedirs(os.path.dirname(CACHE_SCORES_FILE), exist_ok=True)
                temporary = CACHE_SCORES_FILE + ".tmp"
                with open(temporary, "w", encoding="utf-8") as handle:
                    json.dump({"saved_at": pd.Timestamp.now(tz="UTC").timestamp(), "results": results}, handle)
                os.replace(temporary, CACHE_SCORES_FILE)
            except OSError:
                pass
            completed = []
            for event in results:
                if not event.get("completed"):
                    continue
                scores = {item.get("name"): item.get("score") for item in event.get("scores") or []}
                try:
                    home_score = int(scores[event["home_team"]])
                    away_score = int(scores[event["away_team"]])
                    kickoff = pd.Timestamp(event["commence_time"])
                    if kickoff.tzinfo is None:
                        kickoff = kickoff.tz_localize("UTC")
                    ftr = "H" if home_score > away_score else "A" if home_score < away_score else "D"
                    completed.append({
                        "LEAGUE": "UCL", "Date": kickoff.strftime("%d/%m/%Y"),
                        "HomeTeam": event["home_team"], "AwayTeam": event["away_team"],
                        "FTHG": home_score, "FTAG": away_score, "FTR": ftr,
                        "HTHG": None, "HTAG": None,
                    })
                except (KeyError, TypeError, ValueError):
                    continue
            return completed
    except (requests.RequestException, ValueError):
        pass
    try:
        with open(CACHE_SCORES_FILE, encoding="utf-8") as handle:
            cache = json.load(handle)
        age = pd.Timestamp.now(tz="UTC").timestamp() - float(cache.get("saved_at", 0))
        if age <= CACHE_HOURS * 3600:
            return get_ucl_results_from_payload(cache.get("results", []))
    except (OSError, ValueError, TypeError):
        pass
    return []


def get_ucl_results_from_payload(results):
    completed = []
    for event in results:
        if not event.get("completed"):
            continue
        scores = {item.get("name"): item.get("score") for item in event.get("scores") or []}
        try:
            home_score = int(scores[event["home_team"]])
            away_score = int(scores[event["away_team"]])
            kickoff = pd.Timestamp(event["commence_time"])
            ftr = "H" if home_score > away_score else "A" if home_score < away_score else "D"
            completed.append({
                "LEAGUE": "UCL", "Date": kickoff.strftime("%d/%m/%Y"),
                "HomeTeam": event["home_team"], "AwayTeam": event["away_team"],
                "FTHG": home_score, "FTAG": away_score, "FTR": ftr,
                "HTHG": None, "HTAG": None,
            })
        except (KeyError, TypeError, ValueError):
            continue
    return completed


def get_ucl_fixtures(target_date=None, days_ahead=14):
    """Return upcoming UCL fixture rows; API requests only event schedule fields."""
    events = _fetch_events()
    if not events:
        return pd.DataFrame(columns=["Div", "Date", "Time", "TimeZone", "HomeTeam", "AwayTeam"])

    fixtures = []
    now = pd.Timestamp.now(tz="UTC")
    start = pd.Timestamp(target_date, tz="UTC") if target_date else now.normalize()
    end = start + pd.Timedelta(days=days_ahead + 1)
    for event in events:
        try:
            kickoff = pd.Timestamp(event["commence_time"])
            if kickoff.tzinfo is None:
                kickoff = kickoff.tz_localize("UTC")
            else:
                kickoff = kickoff.tz_convert("UTC")
            if kickoff < now or kickoff < start or kickoff >= end:
                continue
            fixtures.append({
                "Div": "UCL",
                "Date": kickoff.strftime("%d/%m/%Y"),
                "Time": kickoff.strftime("%H:%M"),
                "TimeZone": "UTC",
                "HomeTeam": event.get("home_team"),
                "AwayTeam": event.get("away_team"),
            })
        except (KeyError, TypeError, ValueError):
            continue
    result = pd.DataFrame(fixtures)
    if target_date and not result.empty:
        result = result[pd.to_datetime(result["Date"], dayfirst=True).dt.strftime("%Y-%m-%d") == str(target_date)]
    return result.reset_index(drop=True)
