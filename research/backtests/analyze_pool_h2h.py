"""Inspect whether recent same-league head-to-head draw streaks repeat.

This is a chronological, read-only analysis. It uses only earlier meetings to
form each match's H2H signal and does not change production predictions.
Run from the project root: python research/backtests/analyze_pool_h2h.py
"""

from math import sqrt

import pandas as pd


DATA_FILE = "football_games.csv"
TEST_START = "2025-07-01"
TEST_END = "2026-07-01"


def wilson_interval(hits, total, z=1.96):
    if not total:
        return float("nan"), float("nan")
    rate = hits / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return center - margin, center + margin


def print_rate(label, frame):
    total = len(frame)
    hits = int(frame["DRAW"].sum()) if total else 0
    low, high = wilson_interval(hits, total)
    if total:
        print(f"{label}: {hits}/{total} = {hits / total:.1%} (95% Wilson interval {low:.1%} to {high:.1%})")
    else:
        print(f"{label}: no matches")


def draw_streaks(values):
    streak = 0
    result = []
    for value in values:
        result.append(streak)
        streak = streak + 1 if bool(value) else 0
    return pd.Series(result, index=values.index, dtype="int64")


matches = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
required = {"Date", "LEAGUE", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
if not required.issubset(matches.columns):
    raise SystemExit("football_games.csv is missing columns: " + ", ".join(sorted(required - set(matches.columns))))

matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed", errors="coerce")
matches["FTHG"] = pd.to_numeric(matches["FTHG"], errors="coerce")
matches["FTAG"] = pd.to_numeric(matches["FTAG"], errors="coerce")
matches = matches.dropna(subset=["Date", "LEAGUE", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
matches = matches.drop_duplicates(["Date", "LEAGUE", "HomeTeam", "AwayTeam"])
matches = matches.sort_values(["Date", "LEAGUE", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
matches["DRAW"] = matches["FTHG"].eq(matches["FTAG"])
matches["PAIR_LOW"] = matches[["HomeTeam", "AwayTeam"]].min(axis=1)
matches["PAIR_HIGH"] = matches[["HomeTeam", "AwayTeam"]].max(axis=1)
pair_columns = ["LEAGUE", "PAIR_LOW", "PAIR_HIGH"]
grouped = matches.groupby(pair_columns, sort=False)
matches["H2H_PRIOR_COUNT"] = grouped.cumcount()
matches["H2H_PRIOR_DRAW_STREAK"] = grouped["DRAW"].transform(draw_streaks)

test = matches[
    matches["Date"].ge(pd.Timestamp(TEST_START))
    & matches["Date"].lt(pd.Timestamp(TEST_END))
].copy()
if test.empty:
    raise SystemExit("The configured chronological test period has no matches.")

print(f"History: {matches['Date'].min().date()} through {matches['Date'].max().date()}")
print(f"Chronological holdout: {TEST_START} through {TEST_END} | {len(test)} matches")
print_rate("All holdout matches", test)

repeats = test[test["H2H_PRIOR_COUNT"].ge(1)]
print_rate("Holdout matches with at least one prior same-league H2H", repeats)

eligible = test[test["H2H_PRIOR_COUNT"].ge(2)]
streak = eligible[eligible["H2H_PRIOR_DRAW_STREAK"].ge(2)]
other = eligible[eligible["H2H_PRIOR_DRAW_STREAK"].lt(2)]
print_rate("After 2+ consecutive prior H2H draws", streak)
print_rate("Other holdout matches with 2+ prior H2H meetings", other)

pair_max_streak = matches.groupby(pair_columns, sort=False)["H2H_PRIOR_DRAW_STREAK"].max()
pair_count = len(pair_max_streak)
two_plus_pairs = int(pair_max_streak.ge(2).sum())
three_plus_pairs = int(pair_max_streak.ge(3).sum())
print(
    "Same-league pairs with a recorded 2+ draw chain:", two_plus_pairs,
    f"of {pair_count} ({two_plus_pairs / pair_count:.1%})",
    "| 3+ chain:", three_plus_pairs,
)

summary = matches.groupby(pair_columns, sort=False).agg(
    meetings=("DRAW", "size"), draws=("DRAW", "sum"),
    longest_draw_chain=("H2H_PRIOR_DRAW_STREAK", "max"),
)
summary = summary[summary["meetings"].ge(5)].copy()
summary["draw_rate"] = summary["draws"] / summary["meetings"]
if not summary.empty:
    print("\nPairs with at least five recorded same-league meetings (descriptive only):")
    print(
        summary.sort_values(["draw_rate", "meetings"], ascending=[False, False])
        .head(10).to_string(float_format=lambda value: f"{value:.2f}")
    )
