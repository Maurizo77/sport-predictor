"""Refresh recent football results without discarding older saved matches."""

import filecmp
import os
import shutil
import sys
import time
from datetime import datetime
from urllib.request import urlopen

import pandas as pd


sys.stdout.reconfigure(encoding="utf-8")

LEAGUES = [
    "E0", "E1", "E2", "E3", "EC",
    "SC0", "SC1", "SC2", "SC3",
    "D1", "D2", "I1", "I2", "SP1", "SP2", "F1", "F2",
    "N1", "B1", "P1", "T1", "G1",
]
ALL_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
RECENT = ["2526", "2627"]
KEEP = [
    "SEASON", "LEAGUE", "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HO", "AO",
    "HY", "AY", "HR", "AR", "B365H", "B365D", "B365A",
]
OUT = "football_games.csv"
BACKUP = "football_games_backup.csv"
MATCH_COLUMNS = ("LEAGUE", "SEASON", "Date", "HomeTeam", "AwayTeam")
REQUIRED_SOURCE_COLUMNS = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}


def fetch(league, season):
    url = "https://www.football-data.co.uk/mmz4281/" + season + "/" + league + ".csv"
    for attempt in range(1, 4):
        try:
            with urlopen(url, timeout=15) as response:
                source = pd.read_csv(response, encoding="latin-1", on_bad_lines="skip")
            missing = REQUIRED_SOURCE_COLUMNS - set(source.columns)
            if missing:
                raise ValueError("missing columns: " + ", ".join(sorted(missing)))
            data = source.reindex(columns=KEEP).copy()
            data["SEASON"] = season
            data["LEAGUE"] = league
            data = data.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"])
            return data
        except Exception as error:
            print("  attempt", attempt, "failed:", league, season, type(error).__name__)
            if attempt < 3:
                time.sleep(3)
    return None


def match_key(data):
    date = pd.to_datetime(data["Date"], dayfirst=True, format="mixed", errors="coerce")
    return (
        data["LEAGUE"].astype(str).str.strip() + "|"
        + data["SEASON"].astype(str).str.strip() + "|"
        + date.dt.strftime("%Y-%m-%d").fillna("") + "|"
        + data["HomeTeam"].astype(str).str.strip() + "|"
        + data["AwayTeam"].astype(str).str.strip()
    )


def deduplicate_existing_history():
    if not os.path.exists(OUT):
        print("No football history file exists to clean.")
        raise SystemExit(1)
    old = pd.read_csv(OUT, dtype={"SEASON": str}, encoding="utf-8-sig")
    old = old.reindex(columns=KEEP)
    old["_MATCH_KEY"] = match_key(old)
    duplicate_keys = len(old) - old.drop_duplicates("_MATCH_KEY").shape[0]
    exact_duplicates = len(old) - old.drop_duplicates(KEEP).shape[0]
    if duplicate_keys != exact_duplicates:
        print("Repeated fixture keys contain differing data; no rows were removed.")
        raise SystemExit(1)
    cleaned = old.drop_duplicates("_MATCH_KEY", keep="last").drop(columns="_MATCH_KEY")
    if len(cleaned) == len(old):
        print("No duplicate football match rows were found.")
        return

    backup = "football_games_pre_dedup_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
    shutil.copyfile(OUT, backup)
    temporary = OUT + ".tmp"
    try:
        cleaned.to_csv(temporary, index=False)
        os.replace(temporary, OUT)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    print("Removed", len(old) - len(cleaned), "exact duplicate rows.")
    print("Preserved the original file as", backup)


def main():
    if len(sys.argv) > 1 and sys.argv[1].casefold() == "deduplicate-only":
        deduplicate_existing_history()
        return
    rebuild_all = len(sys.argv) > 1 and sys.argv[1].casefold() == "all"
    seasons = ALL_SEASONS if (rebuild_all or not os.path.exists(OUT)) else RECENT
    print("Downloading seasons:", seasons)

    frames = []
    failed = []
    for league in LEAGUES:
        for season in seasons:
            data = fetch(league, season)
            if data is None:
                failed.append((league, season))
                print("FAILED", league, season)
            else:
                frames.append(data)
                print("OK", league, season, len(data))
            time.sleep(1)

    # Give intermittent failures time to clear while the other feeds load.
    if frames:
        remaining = []
        for league, season in failed:
            data = fetch(league, season)
            if data is None:
                remaining.append((league, season))
            else:
                frames.append(data)
                print("Recovered", league, season, len(data))
        failed = remaining

    if not frames:
        print("Nothing could be downloaded. Existing history was left unchanged.")
        raise SystemExit(1)

    new = pd.concat(frames, ignore_index=True).reindex(columns=KEEP)
    from ucl_fixtures import get_ucl_results, resolve_team_name

    ucl_rows = get_ucl_results(days_from=3)
    if ucl_rows:
        known_teams = set(new["HomeTeam"].dropna().astype(str)) | set(new["AwayTeam"].dropna().astype(str))
        accepted_ucl_rows = []
        for row in ucl_rows:
            home = resolve_team_name(row["HomeTeam"], known_teams)
            away = resolve_team_name(row["AwayTeam"], known_teams)
            if not home or not away:
                print("Skipping UCL result without a matching training team:", row["HomeTeam"], "vs", row["AwayTeam"])
                continue
            row["HomeTeam"], row["AwayTeam"] = home, away
            played = pd.to_datetime(row["Date"], dayfirst=True, format="mixed")
            season_start = played.year if played.month >= 7 else played.year - 1
            row["SEASON"] = f"{season_start % 100:02d}{(season_start + 1) % 100:02d}"
            accepted_ucl_rows.append(row)
        if accepted_ucl_rows:
            new = pd.concat([new, pd.DataFrame(accepted_ucl_rows)], ignore_index=True).reindex(columns=KEEP)
            print("Loaded completed UCL results for model history:", len(accepted_ucl_rows))
    else:
        print("No completed UCL results were available from the scores feed.")
    new["_MATCH_KEY"] = match_key(new)
    new = new.drop_duplicates("_MATCH_KEY", keep="last")

    if os.path.exists(OUT):
        old = pd.read_csv(OUT, dtype={"SEASON": str}, encoding="utf-8-sig")
        old = old.reindex(columns=KEEP)
        old["_MATCH_KEY"] = match_key(old)
        old_duplicates = len(old) - old.drop_duplicates("_MATCH_KEY").shape[0]
        exact_old_duplicates = len(old) - old.drop_duplicates(KEEP).shape[0]
        if old_duplicates != exact_old_duplicates:
            print("The existing history has repeated fixtures with differing data.")
            print("Existing history was left unchanged; inspect it before refreshing.")
            raise SystemExit(1)
        old_keys = set(old["_MATCH_KEY"])
        merged = pd.concat([old, new], ignore_index=True)
        key_order = merged["_MATCH_KEY"].drop_duplicates()
        merged = merged.drop_duplicates("_MATCH_KEY", keep="last").set_index("_MATCH_KEY")
        if not old_keys.issubset(merged.index):
            print("The merged download omits existing fixtures. Existing history was left unchanged.")
            raise SystemExit(1)
        if old_duplicates:
            print("Removed", old_duplicates, "exact duplicate rows from prior history.")
        merged = merged.loc[key_order]
    else:
        merged = new.drop(columns="_MATCH_KEY")

    temporary = OUT + ".tmp"
    try:
        merged.to_csv(temporary, index=False)
        if os.path.exists(OUT) and filecmp.cmp(temporary, OUT, shallow=False):
            print("Football history has not changed; the cached model can be reused.")
        else:
            if os.path.exists(OUT):
                shutil.copyfile(OUT, BACKUP)
            os.replace(temporary, OUT)
            print("\nSaved", len(merged), "matches to", OUT)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

    print("Latest football result:", pd.to_datetime(
        merged["Date"], dayfirst=True, format="mixed", errors="coerce"
    ).max().date())
    print("Failed downloads:", [" ".join(feed) for feed in failed] if failed else "none")
    from football_feedback import update_feedback_file

    count = update_feedback_file(os.path.dirname(os.path.abspath(__file__)))
    print("Completed saved forecasts matched to results:", count)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
