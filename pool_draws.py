import difflib
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.isotonic import IsotonicRegression

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)

POOL_FILE = "pool_fixtures.csv"
OUT_FILE = "pool_picks.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
DRAW_PICKS = 2
SCORE_PICKS = 2
ALLOW_OVERLAP = True
MIN_POOL_CALIBRATION_ROWS = 200
EXPECTED_POOL_FIXTURES = 49

if not os.path.exists(POOL_FILE):
    print("Create", POOL_FILE, "first, with the columns HomeTeam,AwayTeam (one fixture per row).")
    raise SystemExit(1)

matches = pd.read_csv("football_games.csv")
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

form_sources = {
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
stats = []
for stat, (home_source, away_source) in list(form_sources.items()):
    if home_source in matches and away_source in matches:
        home_values = pd.to_numeric(matches[home_source], errors="coerce")
        away_values = pd.to_numeric(matches[away_source], errors="coerce")
        if min(home_values.notna().sum(), away_values.notna().sum()) >= 500:
            stats.append(stat)
            form_sources[stat] = (home_values, away_values)

home = matches[["MATCH_ID", "Date", "HomeTeam"]].rename(columns={"HomeTeam": "TEAM"}).copy()
away = matches[["MATCH_ID", "Date", "AwayTeam"]].rename(columns={"AwayTeam": "TEAM"}).copy()
for stat in stats:
    home[stat] = form_sources[stat][0].to_numpy()
    away[stat] = form_sources[stat][1].to_numpy()

teams = pd.concat([home, away]).sort_values(["TEAM", "Date"])
for col in stats:
    teams[col + "_AVG"] = teams.groupby("TEAM")[col].transform(
        lambda s: s.shift(1).rolling(10, min_periods=5).mean()
    )

form_cols = [c + "_AVG" for c in stats]
home_form = teams[["MATCH_ID", "TEAM"] + form_cols].rename(
    columns={"TEAM": "HomeTeam", **{c + "_AVG": "H_" + c for c in stats}}
)
away_form = teams[["MATCH_ID", "TEAM"] + form_cols].rename(
    columns={"TEAM": "AwayTeam", **{c + "_AVG": "A_" + c for c in stats}}
)
matches = matches.merge(home_form, on=["MATCH_ID", "HomeTeam"])
matches = matches.merge(away_form, on=["MATCH_ID", "AwayTeam"])

full_features = ["H_" + c for c in stats] + ["A_" + c for c in stats] + ["ELO_DIFF"]
basic_features = ["H_GF", "H_GA", "A_GF", "A_GA", "ELO_DIFF"]

train_full = matches.dropna(subset=full_features + ["FTHG", "FTAG"])
train_basic = matches.dropna(subset=basic_features + ["FTHG", "FTAG"])
models = {}
for name, data, feats in (("full", train_full, full_features), ("basic", train_basic, basic_features)):
    models[name] = (
        PoissonRegressor(alpha=0.0001, max_iter=1000).fit(data[feats], data["FTHG"]),
        PoissonRegressor(alpha=0.0001, max_iter=1000).fit(data[feats], data["FTAG"]),
    )

recent = teams.groupby("TEAM").tail(10)
latest_form = recent.groupby("TEAM")[stats].mean()
latest_form = latest_form[recent.groupby("TEAM").size() >= 5]
team_league = matches.groupby("HomeTeam")["LEAGUE"].last()

print("History up to:", matches["Date"].max().date())

pool = pd.read_csv(POOL_FILE, encoding="utf-8-sig", encoding_errors="replace")
pool.columns = [c.strip() for c in pool.columns]
for needed in ("HomeTeam", "AwayTeam"):
    if needed not in pool.columns:
        print("The pool file needs a column called", needed)
        raise SystemExit(1)
pool = pool.dropna(subset=["HomeTeam", "AwayTeam"])
pool["HomeTeam"] = pool["HomeTeam"].astype(str).str.strip()
pool["AwayTeam"] = pool["AwayTeam"].astype(str).str.strip()
print("Fixtures in the pool file:", len(pool))
if len(pool) != EXPECTED_POOL_FIXTURES:
    print(
        f"Expected a complete {EXPECTED_POOL_FIXTURES}-fixture coupon, but found {len(pool)}. "
        "Refresh or complete the weekly fixture list before predicting."
    )
    raise SystemExit(1)

known = list(latest_form.index)
unmatched = sorted({t for t in list(pool["HomeTeam"]) + list(pool["AwayTeam"]) if t not in known})
if unmatched:
    print()
    print("These names were not found in our data (fix the spelling in the pool file):")
    for name in unmatched:
        close = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
        print("  ", name, "-> did you mean:", ", ".join(close) if close else "no close match")

rows = []
for fx in pool.itertuples():
    if fx.HomeTeam not in known or fx.AwayTeam not in known:
        continue
    row = {"HomeTeam": fx.HomeTeam, "AwayTeam": fx.AwayTeam}
    for c in stats:
        row["H_" + c] = latest_form.loc[fx.HomeTeam, c]
        row["A_" + c] = latest_form.loc[fx.AwayTeam, c]
    row["ELO_DIFF"] = (ratings.get(fx.HomeTeam, 1500) - ratings.get(fx.AwayTeam, 1500)) / 100
    for extra in ("OddsHome", "OddsDraw", "OddsAway"):
        row[extra] = getattr(fx, extra, np.nan)
    rows.append(row)

if not rows:
    print("No fixture could be rated.")
    raise SystemExit(1)
if len(rows) != len(pool):
    print(
        f"Only {len(rows)} of {len(pool)} coupon fixtures have enough team history. "
        "The incomplete coupon was not saved."
    )
    raise SystemExit(1)

X = pd.DataFrame(rows)
rated = len(X)

lam_home = pd.Series(np.nan, index=X.index)
lam_away = pd.Series(np.nan, index=X.index)
use_full = X[full_features].notna().all(axis=1)
use_basic = ~use_full & X[basic_features].notna().all(axis=1)
if use_full.any():
    lam_home[use_full] = models["full"][0].predict(X.loc[use_full, full_features])
    lam_away[use_full] = models["full"][1].predict(X.loc[use_full, full_features])
if use_basic.any():
    lam_home[use_basic] = models["basic"][0].predict(X.loc[use_basic, basic_features])
    lam_away[use_basic] = models["basic"][1].predict(X.loc[use_basic, basic_features])

keep = lam_home.notna()
X = X[keep].reset_index(drop=True)
lam_home = lam_home[keep].reset_index(drop=True)
lam_away = lam_away[keep].reset_index(drop=True)
if X.empty:
    print("No fixture had enough data for a prediction.")
    raise SystemExit(1)
if len(X) != len(pool):
    print(
        f"Only {len(X)} of {len(pool)} coupon fixtures received usable model features. "
        "The incomplete coupon was not saved."
    )
    raise SystemExit(1)

goals = np.arange(0, 11)
grid = (
    poisson.pmf(goals, lam_home.values[:, None])[:, :, None]
    * poisson.pmf(goals, lam_away.values[:, None])[:, None, :]
)
i = goals[:, None]
j = goals[None, :]
p_home = (grid * (i > j)).sum(axis=(1, 2))
p_draw = (grid * (i == j)).sum(axis=(1, 2))
p_away = (grid * (i < j)).sum(axis=(1, 2))
X["MODEL"] = p_draw / (p_home + p_draw + p_away)
X["MODEL_RAW"] = X["MODEL"]

flat = grid.reshape(len(X), -1)
top_index = flat.argmax(axis=1)
X["TOP_SCORE"] = [str(k // 11) + "-" + str(k % 11) for k in top_index]
X["TOP_SCORE_PROB"] = flat.max(axis=1)
draw_cells = np.stack([grid[:, k, k] for k in range(11)], axis=1)
best_draw = draw_cells.argmax(axis=1)
X["DRAW_SCORE"] = [str(k) + "-" + str(k) for k in best_draw]
X["DRAW_SCORE_PROB"] = draw_cells.max(axis=1)
top_three = []
for row_probs in flat:
    order = row_probs.argsort()[::-1][:3]
    top_three.append(", ".join(str(k // 11) + "-" + str(k % 11) + " " + str(round(row_probs[k] * 100)) + "%" for k in order))
X["LIKELY_SCORES"] = top_three

odds = None
schedule = None
try:
    feed = pd.read_csv(FIXTURES_URL, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
    needed = ["HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]
    if all(c in feed.columns for c in needed):
        odds = feed[needed].drop_duplicates(["HomeTeam", "AwayTeam"])
    if all(c in feed.columns for c in ("HomeTeam", "AwayTeam", "Date")):
        schedule = feed[["HomeTeam", "AwayTeam", "Date"]].copy()
        schedule["FIXTURE_DATE"] = pd.to_datetime(
            schedule.pop("Date"), dayfirst=True, format="mixed", errors="coerce"
        )
        today_feed = pd.Timestamp.now().normalize()
        schedule = schedule[schedule["FIXTURE_DATE"] >= today_feed]
        schedule = schedule.sort_values("FIXTURE_DATE").drop_duplicates(
            ["HomeTeam", "AwayTeam"], keep="first"
        )
except Exception as error:
    print("Could not refresh the fixture schedule reference:", type(error).__name__)

X["H_ODDS"] = np.nan
X["D_ODDS"] = np.nan
X["A_ODDS"] = np.nan
if odds is not None:
    X = X.merge(odds, on=["HomeTeam", "AwayTeam"], how="left")
    X["H_ODDS"], X["D_ODDS"], X["A_ODDS"] = X["B365H"], X["B365D"], X["B365A"]
if schedule is not None and not schedule.empty:
    X = X.merge(schedule, on=["HomeTeam", "AwayTeam"], how="left")
else:
    X["FIXTURE_DATE"] = pd.NaT
for source, target in (("OddsHome", "H_ODDS"), ("OddsDraw", "D_ODDS"), ("OddsAway", "A_ODDS")):
    typed = pd.to_numeric(X[source], errors="coerce")
    X[target] = typed.fillna(X[target])

inverse = 1 / X[["H_ODDS", "D_ODDS", "A_ODDS"]]
X["BOOK"] = inverse["D_ODDS"] / inverse.sum(axis=1)
X["LEAGUE"] = X["HomeTeam"].map(team_league)
X["EXPECTED_GOALS"] = (lam_home + lam_away).round(2)

predicted_at = pd.Timestamp.now(tz="Africa/Lagos")
scheduled_dates = pd.to_datetime(X["FIXTURE_DATE"], errors="coerce").dropna()
coupon_date = None
coupon_date_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool_coupon_date.txt")
try:
    with open(coupon_date_file, encoding="utf-8") as handle:
        candidate = pd.Timestamp(handle.read().strip())
    list_path = os.path.join(os.path.dirname(coupon_date_file), "pool_list.txt")
    downloaded_coupon = os.path.getmtime(coupon_date_file) >= os.path.getmtime(list_path)
    if downloaded_coupon and candidate.date() >= predicted_at.date():
        coupon_date = candidate.date().isoformat()
    elif not scheduled_dates.empty and abs((candidate.normalize() - scheduled_dates.min().normalize()).days) <= 3:
        coupon_date = candidate.date().isoformat()
except (OSError, ValueError):
    pass
if coupon_date is None:
    coupon_date = scheduled_dates.min().date().isoformat() if not scheduled_dates.empty else predicted_at.date().isoformat()
X["COUPON_ID"] = coupon_date
X["PREDICTED_AT"] = predicted_at.strftime("%Y-%m-%d %H:%M WAT")

# Keep a same-league head-to-head journal for later review. These fields are
# context only and do not alter the model probability or draw ranking.
history_for_h2h = matches[matches["Date"] < predicted_at.tz_localize(None)].copy()
history_pairs = [
    sorted((str(home_team), str(away_team)))
    for home_team, away_team in zip(history_for_h2h["HomeTeam"], history_for_h2h["AwayTeam"])
]
history_for_h2h["PAIR_LOW"] = [pair[0] for pair in history_pairs]
history_for_h2h["PAIR_HIGH"] = [pair[1] for pair in history_pairs]
h2h_lookup = {
    key: group.sort_values("Date")
    for key, group in history_for_h2h.groupby(
        ["LEAGUE", "PAIR_LOW", "PAIR_HIGH"], sort=False
    )
}
h2h_meetings = []
h2h_draws = []
h2h_draw_rates = []
h2h_recent = []
h2h_streaks = []
h2h_patterns = []
for fixture in X.itertuples():
    low, high = sorted((str(fixture.HomeTeam), str(fixture.AwayTeam)))
    meetings = h2h_lookup.get((fixture.LEAGUE, low, high))
    if meetings is None or meetings.empty:
        h2h_meetings.append(0)
        h2h_draws.append(0)
        h2h_draw_rates.append(np.nan)
        h2h_recent.append("—")
        h2h_streaks.append(0)
        h2h_patterns.append("No prior same-league meeting")
        continue

    outcomes = []
    for previous in meetings.itertuples():
        if previous.FTHG == previous.FTAG:
            outcomes.append("D")
        elif previous.HomeTeam == fixture.HomeTeam:
            outcomes.append("H" if previous.FTHG > previous.FTAG else "A")
        else:
            outcomes.append("A" if previous.FTHG > previous.FTAG else "H")

    count = len(outcomes)
    draw_count = outcomes.count("D")
    streak = 0
    for outcome in reversed(outcomes):
        if outcome != "D":
            break
        streak += 1
    h2h_meetings.append(count)
    h2h_draws.append(draw_count)
    h2h_draw_rates.append(draw_count / count)
    h2h_recent.append("-".join(reversed(outcomes[-5:])))
    h2h_streaks.append(streak)
    if streak >= 2:
        h2h_patterns.append(f"{streak} prior H2H draws in a row")
    elif count < 2:
        h2h_patterns.append("Limited H2H history")
    else:
        h2h_patterns.append("No current draw chain")

X["H2H_MEETINGS"] = h2h_meetings
X["H2H_DRAWS"] = h2h_draws
X["H2H_DRAW_RATE"] = h2h_draw_rates
X["H2H_RECENT"] = h2h_recent
X["H2H_DRAW_STREAK"] = h2h_streaks
X["H2H_PATTERN"] = h2h_patterns

# Recalibrate only from completed forecasts in earlier coupons. This remains
# inactive until there are enough settled matches and both draw/non-draw cases.
calibration_applied = False
calibration_rows = 0
results_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool_draw_results.csv")
if os.path.exists(results_file):
    try:
        past = pd.read_csv(results_file, encoding="utf-8-sig")
        required = {"COUPON_ID", "PREDICTED_AT", "MODEL_RAW", "ACTUAL_HOME_GOALS", "ACTUAL_AWAY_GOALS", "RESULT_DATE"}
        if required.issubset(past.columns):
            past["MODEL_RAW"] = pd.to_numeric(past["MODEL_RAW"], errors="coerce")
            past["ACTUAL_HOME_GOALS"] = pd.to_numeric(past["ACTUAL_HOME_GOALS"], errors="coerce")
            past["ACTUAL_AWAY_GOALS"] = pd.to_numeric(past["ACTUAL_AWAY_GOALS"], errors="coerce")
            past["FORECASTED_AT"] = pd.to_datetime(
                past["PREDICTED_AT"].astype(str).str.replace(" WAT", "", regex=False),
                errors="coerce",
            )
            past["ACTUAL_DRAW"] = past["ACTUAL_HOME_GOALS"].eq(past["ACTUAL_AWAY_GOALS"])
            result_dates = pd.to_datetime(past["RESULT_DATE"], errors="coerce")
            coupon_dates = pd.to_datetime(past["COUPON_ID"], errors="coerce")
            valid = (
                past["MODEL_RAW"].notna()
                & (result_dates - coupon_dates).abs().le(pd.Timedelta(days=2))
                & result_dates.lt(predicted_at.tz_localize(None).normalize())
                & result_dates.ge(past["FORECASTED_AT"].dt.normalize())
                & past["ACTUAL_HOME_GOALS"].notna()
                & past["ACTUAL_AWAY_GOALS"].notna()
                & past["FORECASTED_AT"].notna()
                & past["COUPON_ID"].astype(str).ne(coupon_date)
                & past["FORECASTED_AT"].lt(predicted_at.tz_localize(None))
            )
            past = past.loc[valid].drop_duplicates(["HomeTeam", "AwayTeam", "RESULT_DATE"], keep=False)
            calibration_rows = len(past)
            if (
                calibration_rows >= MIN_POOL_CALIBRATION_ROWS
                and past["MODEL_RAW"].nunique() >= 10
                and past["ACTUAL_DRAW"].nunique() == 2
            ):
                calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
                calibrator.fit(past["MODEL_RAW"].to_numpy(), past["ACTUAL_DRAW"].astype(int).to_numpy())
                X["MODEL"] = calibrator.predict(X["MODEL_RAW"].to_numpy())
                calibration_applied = True
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
        print("Pool self-calibration skipped:", type(error).__name__)

# The model alone ranks the two draws; bookmaker prices are references only.
X["SCORE"] = X["MODEL"]
X["BASIS"] = "model + prior pool calibration" if calibration_applied else "model only"
if calibration_applied:
    print("Pool self-calibration applied using", calibration_rows, "settled matches from prior coupons.")
else:
    print(
        "Pool self-calibration not applied:", calibration_rows, "settled prior-coupon matches;",
        MIN_POOL_CALIBRATION_ROWS, "required."
    )

X = X.sort_values("SCORE", ascending=False).reset_index(drop=True)
X["RANK"] = X.index + 1
X["DRAW_PICK"] = X["RANK"] <= DRAW_PICKS

pool_for_scores = X if ALLOW_OVERLAP else X[~X["DRAW_PICK"]]
score_rows = pool_for_scores.sort_values("TOP_SCORE_PROB", ascending=False).head(SCORE_PICKS)
X["SCORE_PICK"] = X.index.isin(score_rows.index)

X["Match"] = X["HomeTeam"] + " vs " + X["AwayTeam"]
X["Draw chance (model)"] = (X["MODEL"] * 100).round(0)
X["Draw chance (bookmaker)"] = (X["BOOK"] * 100).round(0)
X["Draw score"] = (X["SCORE"] * 100).round(1)
X["Likely draw score"] = X["DRAW_SCORE"] + " (" + (X["DRAW_SCORE_PROB"] * 100).round(0).astype(int).astype(str) + "%)"
X["Predicted score"] = X["TOP_SCORE"]
X["Chance of that exact score"] = (X["TOP_SCORE_PROB"] * 100).round(1)

print()
print("Rated", rated, "of", len(pool), "fixtures.", int(X["BOOK"].notna().sum()), "have bookmaker reference prices.")
print()
print("YOUR", DRAW_PICKS, "DRAWS:")
draw_columns = ["RANK", "LEAGUE", "Match", "Draw chance (model)", "Draw chance (bookmaker)",
                "Likely draw score", "EXPECTED_GOALS", "H2H_MEETINGS", "H2H_DRAWS",
                "H2H_DRAW_STREAK", "H2H_RECENT", "H2H_PATTERN", "BASIS"]
print(X[X["DRAW_PICK"]][draw_columns].to_string(index=False))
print()
print("YOUR", SCORE_PICKS, "CORRECT SCORES (the fixtures where one exact score is most likely):")
score_columns = ["LEAGUE", "Match", "Predicted score", "Chance of that exact score", "LIKELY_SCORES"]
print(X[X["SCORE_PICK"]][score_columns].to_string(index=False))
print()
print("ALL RATED FIXTURES, from most to least draw-like:")
print(X[draw_columns].to_string(index=False))

output_columns = [
    "COUPON_ID", "PREDICTED_AT", "FIXTURE_DATE", "RANK", "DRAW_PICK", "SCORE_PICK",
    "LEAGUE", "HomeTeam", "AwayTeam", "MODEL", "MODEL_RAW", "BOOK", "SCORE", "DRAW_SCORE",
    "TOP_SCORE", "TOP_SCORE_PROB", "LIKELY_SCORES", "EXPECTED_GOALS", "H2H_MEETINGS",
    "H2H_DRAWS", "H2H_DRAW_RATE", "H2H_RECENT", "H2H_DRAW_STREAK", "H2H_PATTERN", "BASIS",
]
history_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool_prediction_history.csv")
archive = X[output_columns].copy()
if os.path.exists(history_file):
    old_archive = pd.read_csv(history_file, encoding="utf-8-sig")
    archive_key = ["COUPON_ID", "HomeTeam", "AwayTeam"]
    known = set(map(tuple, old_archive[archive_key].astype(str).to_numpy()))
    archive = archive[~archive[archive_key].astype(str).apply(tuple, axis=1).isin(known)]
    archive = pd.concat([old_archive, archive], ignore_index=True)
temporary_file = history_file + ".tmp"
try:
    archive.to_csv(temporary_file, index=False)
    os.replace(temporary_file, history_file)
finally:
    if os.path.exists(temporary_file):
        os.remove(temporary_file)
print("Archived first forecasts for coupon", coupon_date, "to pool_prediction_history.csv")
with tempfile.NamedTemporaryFile(dir=".", delete=False, suffix=".tmp") as temporary:
    picks_path = temporary.name
try:
    output = X[output_columns].copy()
    numeric = output.select_dtypes(include="number").columns
    output[numeric] = output[numeric].round(3)
    output.to_csv(picks_path, index=False)
    os.replace(picks_path, OUT_FILE)
finally:
    if os.path.exists(picks_path):
        os.remove(picks_path)
print()
print("Saved to", OUT_FILE)
