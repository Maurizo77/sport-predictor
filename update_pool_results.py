"""Score saved weekly pool forecasts against refreshed match results."""

import os

from pool_tracking import score_pool_predictions


BASE = os.path.dirname(os.path.abspath(__file__))
results = score_pool_predictions(BASE)
if results.empty:
    print("No saved pool history or match results are available yet.")
else:
    selected = results[results["DRAW_PICK"] & results["RESULT_STATUS"].ne("Excluded")]
    settled = selected["DRAW_HIT"].notna()
    correct = int(selected.loc[settled, "DRAW_HIT"].astype(bool).sum())
    print("Saved two-draw picks checked:", int(settled.sum()), "of", len(selected))
    print("Correct draws:", correct, "of", int(settled.sum()))
    print("Updated pool_draw_results.csv")
