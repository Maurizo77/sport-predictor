# Research scripts

These scripts are optional experiments and diagnostics. Run them from the project root, for example:

```powershell
python research/backtests/model.py
python research/diagnostics/today_games.py
```

The scripts read the root-level CSV files. They are kept out of the main project folder so the dashboard and its data-update workflow are easier to find.

- `backtests/`: NBA and football model experiments, backtests, and total-points analysis.
- Run `python -m research.backtests.compare_sports_models` from the project root to compare seasonal holdouts, odds references and calibration on earlier saved football results. The script reads existing data without writing forecasts.
- `backtests/compare_football_models.py`: read-only chronological comparison of the production Poisson model with a scikit-learn boosted Poisson challenger. It prints held-out goal and outcome metrics without touching prediction logs.
- `backtests/analyze_pool_h2h.py`: read-only chronological check of same-league head-to-head draw chains, including sample sizes and uncertainty intervals. Its signals are research context and do not alter picks.
- `diagnostics/`: feature inspection, NBA scoreboard inspection, and a one-season NBA data download utility.
- `legacy/ake_pool_file_duplicate.py`: duplicate copy of the supported root-level `make_pool_file.py`; retained for reference and not part of the normal workflow.
