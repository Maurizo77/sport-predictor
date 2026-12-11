"""Streamlit screen for screenshot and typed-fixture reviews."""

import io
import os
import re
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from pick_review import (
    NBA, completed_outcomes, fixture_lines, load_review_model, load_reviews,
    review_fixture, review_history_path, save_reviews,
)


def screenshot_text(image_bytes, script):
    if len(image_bytes) > 10 * 1024 * 1024:
        raise ValueError("Choose a screenshot smaller than 10 MB.")
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2500, 2500))
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "screenshot.png"
        image.save(path)
        if os.name == "nt":
            command = [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned",
                "-File", str(script), "-ImagePath", str(path),
            ]
            flags = subprocess.CREATE_NO_WINDOW
        else:
            command = ["tesseract", str(path), "stdout", "--psm", "6"]
            flags = 0
        result = subprocess.run(
            command,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, creationflags=flags, check=False,
        )
    if result.returncode:
        raise ValueError("Could not read the image. Try a sharper crop or type the fixtures.")
    if not result.stdout.strip():
        raise ValueError("No text was found. Try a sharper crop or type the fixtures.")
    return re.sub(r"(?<=\S) [Il] (?=\S)", " | ", result.stdout.strip())


def _comparison_row(review):
    labels = review["labels"]
    return {
        "Fixture date": review["date"],
        "Fixture": review["fixture"],
        "Submitted pick": review["submitted"] or "—",
        "Review": review["decision"],
        "Reviewed pick": labels.get(review["recommendation"], "—"),
        "Independent model pick": labels[review["model_pick"]],
        "Model probabilities": " · ".join(
            f"{labels[key]} {probability:.1%}" for key, probability in review["probabilities"].items()
        ),
        "Reasoning": review["reason"],
        "Model history through": review["history_end"],
    }


def _saved_history(database, base, sport, session_reviews):
    st.subheader("Saved comparisons")
    try:
        reviews = load_reviews(database, sport) if session_reviews is None else session_reviews
        if not reviews:
            st.info("Saved comparisons will appear here.")
            return
        outcomes = completed_outcomes(base, sport)
    except (OSError, ValueError, sqlite3.Error) as error:
        st.error(f"Could not load saved comparisons or results. {error}")
        return
    rows = []
    for review in reviews:
        actual = outcomes.get((review["date"], review["home"], review["away"]))
        row = _comparison_row(review)
        row["Actual result"] = review["labels"].get(actual, "Awaiting result")
        for field, title in (("original", "Submitted pick result"),
                             ("recommendation", "Reviewed pick result"), ("model_pick", "Model pick result")):
            pick = review[field]
            row[title] = "—" if not actual or not pick else "Correct" if actual == pick else "Incorrect"
        row["Saved (WAT)"] = pd.Timestamp(review["saved"]).tz_convert("Africa/Lagos").strftime("%Y-%m-%d %H:%M")
        rows.append(row)
    history = pd.DataFrame(rows)
    st.dataframe(history, hide_index=True, use_container_width=True)
    st.download_button("Download comparison history", history.to_csv(index=False),
                       "pick-comparisons.csv", "text/csv")


def show_pick_review(base, sport, *, session_only=False):
    database = Path(base) / "pick_reviews.sqlite3"
    key = "nba_review" if sport == NBA else "football_review"
    if not review_history_path(base, sport).is_file():
        st.info("Pick review is unavailable until the match history is installed.")
        return
    session_reviews = st.session_state.setdefault(key + "_saved", []) if session_only else None
    fixture_timezone = "America/New_York" if sport == NBA else "Europe/London"
    today = datetime.now(ZoneInfo(fixture_timezone)).date()

    st.caption("Compare a submitted match-result pick with the model’s independent pick. "
               "For fixtures without a submitted pick, only the independent result is shown.")
    if session_only:
        st.caption("Comparisons are available in this session. Download them below to keep a copy.")
    screenshot = st.file_uploader("Screenshot of picks", type=["png", "jpg", "jpeg", "webp"], key=key + "_image")
    if screenshot is not None and st.button("Read screenshot", key=key + "_ocr"):
        try:
            with st.spinner("Reading the screenshot…"):
                st.session_state[key + "_text"] = screenshot_text(
                    screenshot.getvalue(), Path(__file__).with_name("read_screenshot.ps1")
                )
        except (OSError, ValueError, subprocess.TimeoutExpired, Image.DecompressionBombError) as error:
            st.error(f"Could not read the screenshot. {error}")
        else:
            st.info("Check the extracted text, remove non-fixture lines, and confirm the teams and picks before saving.")

    date_label = ("Fixture date (NBA schedule, Eastern time)" if sport == NBA
                  else "Fixture date (as listed by the competition)")
    with st.form(key + "_form"):
        fixture_date = st.date_input(date_label, value=today, min_value=today)
        text = st.text_area(
            "Fixtures and optional picks", key=key + "_text", height=190,
            placeholder=("Boston Celtics vs Atlanta Hawks | Home" if sport == NBA
                         else "Arsenal vs Chelsea | Draw"),
            help="One game per line. Use Home vs Away | Pick or Away @ Home | Pick. "
                 "For a different date, prefix the line with YYYY-MM-DD |.",
        )
        submitted = st.form_submit_button("Analyse and save comparisons")
    st.caption("The review keeps a supported pick within 5 percentage points of the model favourite. "
               "Football reviews use the goal model’s home, draw and away estimates.")

    if submitted:
        st.session_state.pop(key + "_last", None)
        entries, errors = fixture_lines(text, fixture_date)
        if not entries and not errors:
            errors.append("Enter at least one fixture.")
        if len(entries) > 50:
            errors.append("Enter up to 50 fixtures at a time.")
        if any(entry["date"] < today for entry in entries):
            errors.append("Review fixtures dated today or later.")
        if not errors:
            previews = []
            try:
                with st.spinner("Analysing with the model…"):
                    trained = load_review_model(sport, base)
                    for entry in entries:
                        try:
                            previews.append(review_fixture(sport, entry, trained))
                        except ValueError as error:
                            errors.append(f"{entry['home']} vs {entry['away']}: {error}")
                identities = {(row["date"], row["home"], row["away"]) for row in previews}
                if len(identities) != len(previews):
                    errors.append("Enter each fixture only once per batch.")
                if not errors:
                    if session_reviews is None:
                        save_reviews(database, previews)
                    else:
                        saved = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        session_reviews[:0] = [dict(review, saved=saved) for review in reversed(previews)]
                    st.session_state[key + "_last"] = previews
                    st.success(f"Saved {len(previews)} comparison(s).")
            except (OSError, ValueError, sqlite3.Error) as error:
                errors.append(f"Could not complete the review. {error}")
        for error in errors:
            st.error(error)

    if key + "_last" in st.session_state:
        st.subheader("Side-by-side predictions")
        st.dataframe(pd.DataFrame(map(_comparison_row, st.session_state[key + "_last"])),
                     hide_index=True, use_container_width=True)
    _saved_history(database, base, sport, session_reviews)
