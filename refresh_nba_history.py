"""Incrementally refresh NBA game logs for the active regular season."""

import os
import shutil
import tempfile
from datetime import datetime
import filecmp

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder


BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "nba_games.csv")
REQUIRED = {"GAME_ID", "TEAM_ID", "GAME_DATE", "MATCHUP", "WL", "PTS", "PLUS_MINUS"}


def current_season():
    now = datetime.now()
    start_year = now.year if now.month >= 10 else now.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def main():
    if not os.path.exists(DATA_FILE):
        raise SystemExit("nba_games.csv is missing; use the full NBA history update first.")

    season = current_season()
    print("Downloading NBA regular-season history for", season)
    try:
        finder = leaguegamefinder.LeagueGameFinder(
            league_id_nullable="00",
            season_type_nullable="Regular Season",
            season_nullable=season,
        )
        fresh = finder.get_data_frames()[0]
    except Exception as error:
        raise SystemExit(f"NBA history download failed: {type(error).__name__}: {error}")
    if fresh.empty or not REQUIRED.issubset(fresh.columns):
        raise SystemExit("NBA history response was empty or missing required columns; kept old history.")

    old = pd.read_csv(DATA_FILE, dtype={"GAME_ID": str, "TEAM_ID": str})
    if not REQUIRED.issubset(old.columns):
        raise SystemExit("nba_games.csv is missing training columns; kept old history.")
    fresh = fresh.reindex(columns=old.columns)
    old["GAME_ID"] = old["GAME_ID"].astype(str)
    old["TEAM_ID"] = old["TEAM_ID"].astype(str)
    fresh["GAME_ID"] = fresh["GAME_ID"].astype(str)
    fresh["TEAM_ID"] = fresh["TEAM_ID"].astype(str)

    old_keys = set(zip(old["GAME_ID"], old["TEAM_ID"]))
    merged = pd.concat([old, fresh], ignore_index=True)
    merged = merged.drop_duplicates(["GAME_ID", "TEAM_ID"], keep="last")
    merged_keys = set(zip(merged["GAME_ID"], merged["TEAM_ID"]))
    if not old_keys.issubset(merged_keys):
        raise SystemExit("NBA refresh omitted saved games; kept old history.")

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=BASE, suffix=".csv.tmp", delete=False
    ) as temporary:
        temporary_path = temporary.name
    try:
        merged.to_csv(temporary_path, index=False)
        if not os.path.exists(temporary_path) or os.path.getsize(temporary_path) == 0:
            raise SystemExit("NBA refresh produced an empty file; kept old history.")
        if filecmp.cmp(DATA_FILE, temporary_path, shallow=False):
            print("NBA history has not changed; the cached model can be reused.")
            return
        backup = os.path.join(
            BASE, "nba_games_pre_refresh_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        )
        shutil.copyfile(DATA_FILE, backup)
        os.replace(temporary_path, DATA_FILE)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    added_or_updated = len(fresh)
    print("Saved", len(merged), "NBA team-game rows; refreshed", added_or_updated, "current-season rows.")
    print("The predictor will retrain automatically if the saved history changed.")


if __name__ == "__main__":
    main()
