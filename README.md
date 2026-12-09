# Sports Predictor

A local Streamlit dashboard for NBA and football predictions. NBA picks and results are saved in CSV files. Football uses lagged team form and Elo ratings, including goals, half-time scores, shots, shots on target, corners, cards and—once refreshed data contains them—fouls and offsides. It predicts match outcomes and a wider set of match-stat estimates. Five-minute goal timing estimates need timestamped goal-event history, which the current match file does not contain. These are statistical estimates, not guarantees.

## Start on Windows

From this folder, create and activate a Python environment, then install the dependencies:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the dashboard with:

```powershell
$env:APP_LOCAL_DEV_BYPASS = "1"
python -m streamlit run app.py
```

Or double-click `start_app.bat.txt.bat`. It expects the environment above in the `venv` folder, enables the local developer bypass for `app.py`, and opens the dashboard on its dedicated local port in Microsoft Edge. The hosted `app_online.py` continues to require subscriber sign-in.

## Dashboard actions

- **Basketball (NBA):** make today's picks, review saved results, refresh the NBA game history, and refresh injury data. In the Update tab, use **Update history, retrain if needed, and refresh picks** for the full cycle. The NBA predictor automatically retrains when the refreshed `nba_games.csv` changes; if the data is unchanged, it reuses the cached models.
- **Football:** predict the broader set of fixtures available in the football-data.co.uk feed, independently of the 49-match pool coupon. The local dashboard and phone view separate **Pool draws** and **Global picks**; Results are on a separate tab. Global picks show one selection per upcoming fixture, balanced across available feature groups and limited to 12 fixtures. A lower estimate may appear to keep a mix of markets, and this summary can include picks below the feature-list confidence filter. The feature sections group 1X2, double chance, goal totals, both teams to score, half-time outcomes, corners, shots, cards, fouls, and offsides. Shots and fouls offer exact over/under lines from 25.5 to 30.5 so the displayed selection can match a line offered by the user's betting site; old 21.5 records remain only for historical accuracy. The app does not read those site lines or prices. Open a heading to see qualifying selections ranked by confidence; the same fixture may appear under several features. The default feature-list confidence filter is 70% and can be adjusted. Each feature selection is scored separately in Results after actual results are refreshed. Results also compare model 1X2 forecasts with bookmaker reference probabilities on the same completed fixtures when odds are available. Confidence remains an estimate, not an assurance of real-world accuracy. Bookmaker prices are references only and do not affect selection or ranking.
- **Pool draws:** use **Fetch next coupon and refresh draw picks** to load the next upcoming 49-match coupon from AbleFAST automatically. The manual fallback reads one fixture per line from `pool_list.txt`; it must contain all 49 fixtures and all must be supported by the saved team history, or the predictor stops instead of saving a partial coupon. The separate pool model uses historical team stats as pre-match form, selects exactly two draw candidates using its own probabilities, and archives the first forecast for every match in that weekly coupon. The coupon also keeps a head-to-head journal: same-league meeting count, draw count, most recent five results, and any current draw chain. This is visible as context only and does not change the model ranking because the chronological check has not shown a reliable lift yet. After football results refresh, the Results / performance tab shows each selected draw with its actual score and a correct/incorrect mark, weekly settled and correct counts, and Brier scores over all archived pool fixtures (lower is better). After 200 settled matches from earlier coupons, it can calibrate future pool probabilities; raw and used-model scores are shown so we can check whether calibration helps. Accurate weekly tracking starts with the first coupon predicted after this update; older coupons cannot be reconstructed reliably because their original dated forecasts were not archived. Bookmaker draw prices remain references only and do not affect selection.
- **Publish phone app files:** uploads the phone app, its shared view code, dependencies, and current prediction/result logs to the GitHub repository configured in `publish.py`. Set `GITHUB_TOKEN` before using it. This makes remote changes. Your hosting provider must be connected to that repository for the site to redeploy; the upload itself does not create or host a website.

The first data refresh and predictions require an internet connection. NBA predictions read `nba_games.csv`; football predictions read `football_games.csv`. The football predictor caches the fixture feed locally and can use a cache up to three days old during a connection outage; it warns that changed or postponed matches should be checked. A current `my_fixtures.csv` can be used instead, with `Div`, `Date`, `HomeTeam`, and `AwayTeam` columns and optional `Time`. The update scripts save refreshed data locally, and the football updater keeps `football_games_backup.csv` before replacing data. For each new weekly pool coupon, replace the prior fixtures in `pool_list.txt` before refreshing the pool picks. Count-market probabilities are statistical approximations and need to be judged against saved outcomes over time; they are not guarantees. The current history has no timestamped goal events, so estimates for goals within the first 5, 10, 15, or 20 minutes are not available yet.

The NBA predictor stores its trained models and prepared team state in `.cache/`. The football predictor stores its trained models, Elo ratings, and latest team form there. The cache is local, ignored by Git, and refreshed automatically when the corresponding history CSV changes. Football forecasts are compared with completed results from `football_games.csv`; refreshing that history updates the feedback log. A separate self-calibration step learns from the model's own earlier saved probabilities and outcomes: it adjusts future headline probabilities only after at least 50 completed examples with varied confidence and both outcomes. The dashboard applies the same minimum to each feature market and shows recurring 1X2 weak spots only when there are at least 50 comparable records. This adjusts probability calibration; it does not guarantee improvement or replace training the base models on updated match history. Same-day results are excluded from learning. Prediction output includes the time spent preparing or loading the cached training pipeline.

The local Codex scheduled automation runs the daily refresh at 9:00 AM Nigeria time, after the prior day's fixtures. It checks NBA results, refreshes the current NBA season, updates football results, and runs both predictors. A model retrains when its source history changes; otherwise its cache is reused. Champions League schedules use an events-only feed, and completed Champions League scores are imported for model history when `ODDS_API_KEY` is configured. No odds prices enter football predictions. The completed-scores endpoint costs 2 API credits per daily refresh when the key is available. Unfinished predictions remain saved and are checked on later refreshes. The job writes output to `.cache/daily_refresh.log`. The automation runs against this local project and does not publish new files to the phone-hosted app; that still requires a repository update and redeploy.

## Subscriber access for the hosted app

Both Streamlit entry points require a verified OIDC sign-in and an active email entry in the hosted app's Secrets. In Streamlit Community Cloud, configure the provider under `[auth]`, then maintain subscribers as an email-to-expiry map under `[SUBSCRIBERS]` (use quoted ISO dates such as `"2027-01-31"`, or `"lifetime"`). Remove an email or set its expiry in the past to revoke access. The app does not process payments or update this list automatically; subscription confirmation and expiry must be managed by the owner until a payment provider is selected and integrated. The phone deployment must run `app_online.py` or the gated `app.py`, and the source repository must be private because the publisher also uploads prediction CSVs. The local desktop shortcut has a development-only bypass; that bypass is not set in the hosted app. Streamlit's native sign-in needs OIDC credentials in Secrets and the registered callback URL to match the deployed app URL.

## Match times

Both prediction screens show event times in Nigerian time (WAT, Africa/Lagos). NBA start times are converted from the scoreboard's UTC timestamp. Football fixture-feed times are treated as UK local time and converted with daylight-saving rules; a manual `my_fixtures.csv` can include an optional `TimeZone` column with an IANA zone name if its `Time` values use another local timezone. Football predictions are generated from the historical model; bookmaker prices are not fetched or used in the prediction calculations. Missing or unparseable times display as `Time unavailable`. Older saved predictions remain visible and show that label until new predictions are generated.

## Data and generated files

- `nba_games.csv`, `football_games.csv`: model history used for predictions.
- `predictions_log.csv`, `football_predictions_log.csv`: saved predictions.
- `football_feedback_log.csv`: saved football predictions matched to completed historical results for the accuracy report.
- `results_log.csv`, `injuries_log.csv`: NBA result checks and latest injury report.
- `pool_list.txt`, `pool_fixtures.csv`, `pool_picks.csv`: optional football pool workflow (`make_pool_file.py`, then `pool_draws.py`).
- `pool_prediction_history.csv`, `pool_draw_results.csv`: dated first forecasts for every weekly pool coupon and their matched actual results.
- `*_backup.csv`: local backups; keep these if you need to restore prior data.

The CSV history and logs are local project data. They are intentionally not excluded by `.gitignore`; review them before committing or sharing the folder.

## Main scripts

| File | Purpose |
| --- | --- |
| `app.py` | Main local Streamlit dashboard |
| `app_online.py` | Read-only dashboard intended for phone-sized screens |
| `football_predictions_view.py` | Shared, compact football predictions table used by both dashboards |
| `predict_today.py`, `predict_football_today.py` | Train and save current NBA and football predictions |
| `model_cache.py` | Reuse trained models while the source game history stays unchanged |
| `event_time.py` | Convert NBA and football kickoff times to Nigerian time |
| `check_result.py` | Fetch NBA outcomes and update the results log |
| `get_all_seasons.py`, `get_football_data.py` | Refresh NBA and football history |
| `refresh_and_retrain.py`, `refresh_nba_history.py` | Run the scheduled local daily result refresh and retraining cycle |
| `injuries.py` | Refresh the NBA injury report |
| `publish.py` | Upload selected dashboard and log files to GitHub |
| `make_pool_file.py`, `pool_draws.py`, `refresh_pool.py` | Build, rate, and archive a weekly football pool coupon |
| `pool_tracking.py`, `update_pool_results.py` | Match archived pool forecasts to finished scores and save accuracy results |

Backtests and data-inspection scripts are grouped under `research/`; they are not needed to start the dashboard. Run them from the project root so their relative CSV paths resolve correctly. The supported pool builder is `make_pool_file.py`; a duplicate legacy copy is kept under `research/legacy/` for reference.

## Optional odds lookup

`fetch_lines.py` is separate from the dashboard and needs an Odds API key in `ODDS_API_KEY`. The prediction model does not request bookmaker prices. If configured, the football updater uses the UCL scores endpoint to add finished Champions League scores to training history, and the predictor uses the events-only endpoint to retrieve UCL schedules. On Streamlit Community Cloud, add `ODDS_API_KEY` to the app's Secrets; locally, set it as an environment variable. Do not put API keys in source files or CSVs.
