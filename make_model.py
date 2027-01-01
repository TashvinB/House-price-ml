#!/usr/bin/env python3
"""
Train the final deployment model on ALL clean House Hunter sales and save the
artifacts the Streamlit app needs:

- model.pkl          fitted scikit-learn pipeline (HistGradientBoosting)
- suburb_stats.csv   aggregated suburb medians/counts (no raw listings)
- model_metadata.json  metrics, city medians and prediction settings

The raw per-city CSVs in data/ are deliberately NOT needed by app.py and are
gitignored, so the GitHub repo never publishes scraped listings. To regenerate
the artifacts after a data refresh, run:

    .venv/bin/python make_model.py

Feature engineering is imported from train.py so deployment features match the
evaluated model exactly (suburb target encoding with city-median fallback,
log land size, month trend/seasonality, city, sale type). Training rows use
5-fold out-of-fold suburb encodings, same as the evaluation in train.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from train import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_DIR,
    NUMERIC_FEATURES,
    PRICE_CAP,
    PROJECT_DIR,
    RANDOM_STATE,
    add_calendar_features,
    load_data,
    make_pipeline,
    out_of_fold_suburb_encoding,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR)
    args = parser.parse_args()

    df, stats = load_data(args.data_dir)
    origin = df["sold_month"].min()
    latest_month = df["sold_month"].max()

    train = add_calendar_features(out_of_fold_suburb_encoding(df), origin)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    model = make_pipeline(
        HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=500,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=RANDOM_STATE,
        )
    )
    model.fit(train[feature_cols], train["price_aud"])

    # Aggregated suburb stats only — medians and counts, no addresses/listings.
    suburb_stats = (
        df.groupby(["city", "suburb"])["price_aud"]
        .agg(suburb_median_price="median", suburb_sale_count="size")
        .reset_index()
        .sort_values(["city", "suburb"])
    )
    city_medians = df.groupby("city")["price_aud"].median()

    # Held-out metrics come from train.py's time-based evaluation, if present.
    evaluation = {}
    results_path = args.output_dir / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        best = results.get("best_ml_model", "Hist gradient boosting")
        evaluation = {
            "model": best,
            "test_month": results["split"]["test_month"],
            "test_rows": results["split"]["test_rows"],
            "mae": results["models"][best]["mae"],
            "mape_pct": results["models"][best]["mape_pct"],
            "per_city_mae": {
                city: values["mae"]
                for city, values in results["per_city"][best].items()
            },
            "per_city_test_rows": {
                city: values["n"]
                for city, values in results["per_city"][best].items()
            },
        }

    metadata = {
        "trained_rows": int(len(df)),
        "date_min": stats["date_min"],
        "date_max": stats["date_max"],
        "distinct_suburbs": stats["distinct_suburbs"],
        "price_cap": PRICE_CAP,
        "feature_cols": feature_cols,
        # Predictions are made "as at" the latest month in the training data.
        "prediction_month": str(latest_month),
        "prediction_month_index": int((latest_month - origin).n),
        "prediction_calendar_month": int(latest_month.month),
        "city_medians": {k: float(v) for k, v in city_medians.items()},
        "global_median": float(df["price_aud"].median()),
        "sale_types": sorted(df["sale_type"].unique().tolist()),
        "evaluation": evaluation,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    suburb_stats.to_csv(args.output_dir / "suburb_stats.csv", index=False)
    (args.output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(
        f"Trained on {len(df):,} clean sales "
        f"({stats['date_min']} to {stats['date_max']}, "
        f"{stats['distinct_suburbs']} suburbs)"
    )
    print("Wrote model.pkl, suburb_stats.csv, model_metadata.json")


if __name__ == "__main__":
    main()
