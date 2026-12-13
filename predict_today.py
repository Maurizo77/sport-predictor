import os
import tempfile
import time

import pandas as pd
from requests import RequestException
from nba_api.live.nba.endpoints import scoreboard
from nba_model import CACHE_NAME, CACHE_VERSION, DATA_FILE, MODEL_VERSION, fixture_features, train_models

from model_cache import load_model_cache, save_model_cache
from event_time import TIME_UNAVAILABLE, nba_event_time_wat
from injuries import save_availability_snapshot
from team_names import full


BASE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE, "predictions_log.csv")


pipeline_started = time.perf_counter()
trained = load_model_cache(CACHE_NAME, DATA_FILE, CACHE_VERSION)
if trained is None:
    print("Training NBA models from game history...")
    trained = train_models()
    save_model_cache(CACHE_NAME, DATA_FILE, CACHE_VERSION, trained)
else:
    print("Loaded cached NBA models; game history has not changed.")
print("Model pipeline time:", round(time.perf_counter() - pipeline_started, 2), "seconds")

win_features = trained["win_features"]
total_features = trained["total_features"]
latest = trained["latest"]
win_model = trained["win_model"]
total_model = trained["total_model"]

board = scoreboard.ScoreBoard().get_dict()["scoreboard"]
today = pd.to_datetime(board["gameDate"])
rows = []
for game in board["games"]:
    if game["gameStatus"] != 1:
        continue
    home = game["homeTeam"]["teamTricode"]
    away = game["awayTeam"]["teamTricode"]
    if home not in latest.index or away not in latest.index:
        print("Skipping", away, "@", home, "(team not found in data)")
        continue
    row = {
        "GAME_ID": game["gameId"],
        "HOME": home,
        "AWAY": away,
        "GAME_TIME_UTC": game.get("gameTimeUTC"),
        "EVENT_TIME_WAT": nba_event_time_wat(game.get("gameTimeUTC")),
    }
    row.update(fixture_features(trained, home, away, today))
    rows.append(row)

if not rows:
    print("No upcoming games to predict right now.")
    raise SystemExit

predictions = pd.DataFrame(rows)
win_prob = win_model.predict_proba(predictions[win_features])[:, 1]
total_pred = total_model.predict(predictions[total_features])
predictions["PICK"] = [
    home if probability >= 0.5 else away
    for home, away, probability in zip(
        predictions["HOME"], predictions["AWAY"], win_prob
    )
]
predictions["MODEL_VERSION"] = MODEL_VERSION
predictions["HOME_WIN_PROB"] = win_prob.round(3)
predictions["PRED_TOTAL"] = total_pred.round(1)

print("Data up to:", trained["data_up_to"])
print("Predictions for", board["gameDate"])
for _, row in predictions.iterrows():
    confidence = max(row["HOME_WIN_PROB"], 1 - row["HOME_WIN_PROB"])
    print(
        full(row["AWAY"]), "@", full(row["HOME"]), "->", full(row["PICK"]),
        str(round(confidence * 100)) + "%", "| total", row["PRED_TOTAL"],
        "| event time", row["EVENT_TIME_WAT"],
    )

log = predictions[
    ["GAME_ID", "HOME", "AWAY", "PICK", "HOME_WIN_PROB", "PRED_TOTAL", "EVENT_TIME_WAT", "MODEL_VERSION"]
].copy()
log.insert(0, "DATE", board["gameDate"])
if os.path.exists(LOG_FILE):
    old = pd.read_csv(LOG_FILE, dtype={"GAME_ID": str})
    log = log[~log["GAME_ID"].isin(old["GAME_ID"])]
    if "EVENT_TIME_WAT" not in old:
        old["EVENT_TIME_WAT"] = TIME_UNAVAILABLE
    columns = list(dict.fromkeys(list(old.columns) + list(log.columns)))
    combined = pd.concat([old, log], ignore_index=True).reindex(columns=columns)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=os.path.dirname(LOG_FILE),
        suffix=".tmp", delete=False,
    ) as temporary:
        temporary_path = temporary.name
    try:
        combined.to_csv(temporary_path, index=False)
        os.replace(temporary_path, LOG_FILE)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
else:
    log.to_csv(LOG_FILE, index=False)
print("Saved", len(log), "new predictions to", LOG_FILE)

try:
    save_availability_snapshot(predictions)
except (RequestException, OSError, ValueError) as error:
    print("NBA injury snapshot could not be saved:", error)
