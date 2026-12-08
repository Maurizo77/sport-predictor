import os

import numpy as np
import pandas as pd
import streamlit as st
from team_names import full


def confidence_table(res):
    bins = [0.5, 0.6, 0.7, 0.8, 1.01]
    labels = ["50-59%", "60-69%", "70-79%", "80% and above"]
    data = res.dropna(subset=["CONFIDENCE"]).copy()
    data["Confidence band"] = pd.cut(
        data["CONFIDENCE"], bins=bins, labels=labels, right=False
    )
    table = (
        data.groupby("Confidence band", observed=True)["CORRECT"]
        .agg(["count", "sum"])
        .reset_index()
    )
    table.columns = ["Confidence band", "Games", "Correct"]
    table["Confidence band"] = table["Confidence band"].astype(str)
    table["Accuracy"] = (
        (table["Correct"] / table["Games"] * 100).round(0).astype(int).astype(str) + "%"
    )
    return table


def show_results(base):
    results_path = os.path.join(base, "results_log.csv")
    if not os.path.exists(results_path):
        st.info("No checked results yet.")
        return

    res = pd.read_csv(results_path, dtype={"GAME_ID": str})
    res["_SORT_DATE"] = pd.to_datetime(res["DATE"], errors="coerce")
    res = res.sort_values("_SORT_DATE", ascending=False, na_position="last").drop(
        columns="_SORT_DATE"
    )
    res["Result"] = res["CORRECT"].map({True: "✔", False: "✘"})
    res["Total error"] = (res["PRED_TOTAL"] - res["REAL_TOTAL"]).abs().round(1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Games checked", len(res))
    c2.metric("Correct", int(res["CORRECT"].sum()))
    c3.metric("Accuracy", str(round(res["CORRECT"].mean() * 100)) + "%")
    st.metric("Average total error (points)", round(res["Total error"].mean(), 1))

    home_baseline = (
        res["GAME"].astype(str).str.rsplit(" @ ", n=1).str[-1] == res["WINNER"].astype(str)
    )
    baseline_table = pd.DataFrame([
        {"Approach": "Model's saved pick", "Correct / scored": f"{int(res['CORRECT'].sum())} / {len(res)}", "Accuracy": res["CORRECT"].mean()},
        {"Approach": "Always pick the home team", "Correct / scored": f"{int(home_baseline.sum())} / {len(res)}", "Accuracy": home_baseline.mean()},
    ])
    baseline_table["Accuracy"] = baseline_table["Accuracy"].map(lambda value: f"{value:.1%}")
    st.markdown("**Model accuracy against a simple baseline**")
    st.caption("This compares saved game winners with a fixed rule that always selects the home team. It is a reference point, not a competing trained model.")
    st.dataframe(baseline_table, hide_index=True, use_container_width=True)

    predictions_path = os.path.join(base, "predictions_log.csv")
    if os.path.exists(predictions_path):
        try:
            forecasts = pd.read_csv(predictions_path, dtype={"GAME_ID": str})
            if {"GAME_ID", "HOME", "HOME_WIN_PROB"}.issubset(forecasts.columns):
                scored = res.merge(
                    forecasts[["GAME_ID", "HOME", "HOME_WIN_PROB"]],
                    on="GAME_ID", how="inner", validate="one_to_one",
                )
                p_home = pd.to_numeric(scored["HOME_WIN_PROB"], errors="coerce")
                actual_home = scored["WINNER"].astype(str).eq(scored["HOME"].map(full))
                valid = p_home.between(0, 1) & actual_home.notna()
                if valid.any():
                    probabilities = p_home.loc[valid].clip(1e-6, 1 - 1e-6).to_numpy()
                    outcomes = actual_home.loc[valid].astype(int).to_numpy()
                    brier = ((probabilities - outcomes) ** 2).mean()
                    log_loss = -(outcomes * np.log(probabilities) + (1 - outcomes) * np.log(1 - probabilities)).mean()
                    st.caption(
                        f"Probability check on {int(valid.sum())} matched forecasts: Brier score {brier:.3f}; "
                        f"log loss {log_loss:.3f}. A 50/50 reference scores 0.250 and 0.693 respectively; lower is better."
                    )
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
            pass

    if "MODEL_VERSION" in res.columns:
        version_summary = res.groupby("MODEL_VERSION", dropna=False)["CORRECT"].agg(
            Games="size", Correct="sum", Accuracy="mean"
        ).reset_index()
        version_summary["Accuracy"] = version_summary["Accuracy"].map(lambda value: f"{value:.1%}")
        with st.expander("Results by recorded model version"):
            st.dataframe(version_summary, hide_index=True, use_container_width=True)

    columns = ["DATE", "GAME", "PICK", "WINNER", "Result"]
    if "CONFIDENCE" in res.columns and res["CONFIDENCE"].notna().any():
        st.subheader("Accuracy by confidence")
        st.dataframe(confidence_table(res), hide_index=True)
        st.caption(
            "How often the picks in each confidence band were right. "
            "Small groups are unreliable, so it needs many games."
        )
        res["Confidence %"] = (res["CONFIDENCE"] * 100).round(0)
        columns.append("Confidence %")

    columns += ["PRED_TOTAL", "REAL_TOTAL", "Total error"]
    st.subheader("All checked games")
    st.caption("Newest results first.")
    st.dataframe(res[columns], hide_index=True)
