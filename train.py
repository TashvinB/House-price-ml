#!/usr/bin/env python3
"""
House Hunter price model — predict the sold price of an exact 4-bed / 2-bath /
2-car freestanding house (sold for $1,000,000 or less) from city, suburb,
land size and sold month.

Data: the 12-month merged House Hunter CSVs (realestate.com.au + Domain),
one file per city. IMPORTANT: the sample is capped at $1M by design, so this
models "what up to $1M buys", not the whole housing market. See README.md.

Evaluation is time-based: train on every month before the latest month in the
data, test on that latest month. Suburb information enters only through a
target encoding computed from the training period (5-fold out-of-fold for
training rows, full-train medians for test rows), so no test-period price can
leak into a feature.

Run:  .venv/bin/python train.py
Outputs: results.json, charts/*.png, and a printed summary table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
# Portable: prefer the bundled data/ folder (works on any laptop);
# fall back to the House Hunter workspace data when running inside Muse.
_LOCAL_DATA = PROJECT_DIR / "data"
DEFAULT_DATA_DIR = _LOCAL_DATA if _LOCAL_DATA.exists() else (
    PROJECT_DIR.parents[1]
    / "goals" / "learn-ai-and-automation-every-day" / "hidden_files" / "3month"
)
CITIES = {
    "gold-coast": "Gold Coast",
    "brisbane": "Brisbane",
    "perth": "Perth",
    "canberra": "Canberra",
    "melbourne": "Melbourne",
    "adelaide": "Adelaide",
}
PRICE_CAP = 1_000_000
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "land_m2",
    "log_land_m2",
    "month_index",
    "month_sin",
    "month_cos",
    "suburb_median_price",
    "suburb_sale_count",
]
CATEGORICAL_FEATURES = ["city", "sale_type"]


# --------------------------------------------------------------------------- #
# Data loading / cleaning
# --------------------------------------------------------------------------- #
def load_data(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    frames, raw_counts = [], {}
    for slug, city in CITIES.items():
        path = data_dir / f"{slug}-12m-merged.csv"
        frame = pd.read_csv(path, dtype=str)
        raw_counts[city] = int(len(frame))
        frame["city"] = city
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)

    stats: dict = {"raw_rows_by_city": raw_counts, "raw_rows": int(len(df))}

    df["sold_date"] = pd.to_datetime(df["sold_date"], errors="coerce")
    # Withheld prices are stored as blank or the literal string "withheld".
    df["price_aud"] = pd.to_numeric(df["price_aud"], errors="coerce")
    df["land_m2"] = pd.to_numeric(df["land_m2"], errors="coerce")
    df["suburb"] = df["suburb"].fillna("Unknown").str.strip()
    df["sale_type"] = (
        df["sale_type"].fillna("unknown").str.strip().str.lower().replace("", "unknown")
    )

    stats["withheld_or_blank_price"] = int(df["price_aud"].isna().sum())
    stats["missing_sold_date"] = int(df["sold_date"].isna().sum())
    df = df.dropna(subset=["price_aud", "sold_date"]).copy()

    stats["price_above_cap_dropped"] = int((df["price_aud"] > PRICE_CAP).sum())
    df = df[(df["price_aud"] > 0) & (df["price_aud"] <= PRICE_CAP)].copy()

    before = len(df)
    df = df.drop_duplicates(
        subset=["address", "suburb", "city", "sold_date", "price_aud"]
    ).copy()
    stats["exact_duplicates_dropped"] = int(before - len(df))

    # Implausible land sizes are set to NaN and median-imputed in the pipeline
    # rather than dropping the sale.
    implausible = (df["land_m2"] < 50) | (df["land_m2"] > 10_000)
    stats["implausible_land_set_missing"] = int(implausible.sum())
    df.loc[implausible, "land_m2"] = np.nan
    stats["missing_land_m2"] = int(df["land_m2"].isna().sum())

    df["suburb_key"] = df["city"] + " | " + df["suburb"]
    df["sold_month"] = df["sold_date"].dt.to_period("M")
    stats["clean_rows"] = int(len(df))
    stats["clean_rows_by_city"] = {
        k: int(v) for k, v in df["city"].value_counts().sort_index().items()
    }
    stats["date_min"] = str(df["sold_date"].min().date())
    stats["date_max"] = str(df["sold_date"].max().date())
    stats["distinct_suburbs"] = int(df["suburb_key"].nunique())
    return df.sort_values("sold_date").reset_index(drop=True), stats


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def add_calendar_features(df: pd.DataFrame, origin: pd.Period) -> pd.DataFrame:
    df = df.copy()
    df["month_index"] = (df["sold_month"] - origin).apply(lambda x: x.n)
    month = df["sold_date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["log_land_m2"] = np.log1p(df["land_m2"])
    return df


def suburb_encoding(train: pd.DataFrame, apply_to: pd.DataFrame) -> pd.DataFrame:
    """Suburb median price + sale count from `train`, mapped onto `apply_to`.

    Unseen suburbs fall back to their city median (then the global median).
    """
    suburb_median = train.groupby("suburb_key")["price_aud"].median()
    suburb_count = train.groupby("suburb_key")["price_aud"].size()
    city_median = train.groupby("city")["price_aud"].median()
    global_median = train["price_aud"].median()

    out = apply_to.copy()
    out["suburb_median_price"] = out["suburb_key"].map(suburb_median)
    missing = out["suburb_median_price"].isna()
    out.loc[missing, "suburb_median_price"] = out.loc[missing, "city"].map(city_median)
    out["suburb_median_price"] = out["suburb_median_price"].fillna(global_median)
    out["suburb_sale_count"] = out["suburb_key"].map(suburb_count).fillna(0)
    return out


def out_of_fold_suburb_encoding(train: pd.DataFrame) -> pd.DataFrame:
    """Target-encode training rows without letting a row see its own price."""
    encoded = train.copy()
    encoded["suburb_median_price"] = np.nan
    encoded["suburb_sale_count"] = 0.0
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for fit_idx, hold_idx in kfold.split(encoded):
        fold_encoded = suburb_encoding(
            encoded.iloc[fit_idx], encoded.iloc[hold_idx]
        )
        encoded.iloc[hold_idx, encoded.columns.get_loc("suburb_median_price")] = (
            fold_encoded["suburb_median_price"].values
        )
        encoded.iloc[hold_idx, encoded.columns.get_loc("suburb_sale_count")] = (
            fold_encoded["suburb_sale_count"].values
        )
    return encoded


# --------------------------------------------------------------------------- #
# Models / metrics
# --------------------------------------------------------------------------- #
def make_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    numeric_steps: list = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocess = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_pct": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
        "median_ape_pct": float(np.median(np.abs(y_true - y_pred) / y_true) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def per_city_metrics(test: pd.DataFrame, predictions: dict[str, np.ndarray]) -> dict:
    result = {}
    for name, pred in predictions.items():
        frame = test[["city", "price_aud"]].copy()
        frame["pred"] = pred
        result[name] = {
            city: {
                "n": int(len(group)),
                "mae": float(mean_absolute_error(group["price_aud"], group["pred"])),
                "mape_pct": float(
                    np.mean(
                        np.abs(group["price_aud"] - group["pred"]) / group["price_aud"]
                    )
                    * 100
                ),
            }
            for city, group in frame.groupby("city")
        }
    return result


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def save_charts(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    model_metrics: dict,
    best_name: str,
    importance: pd.Series,
    chart_dir: Path,
) -> list[str]:
    chart_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. MAE by model
    names = list(model_metrics)
    maes = [model_metrics[n]["mae"] / 1000 for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colours = ["#b0b0b0" if "baseline" in n else "#1f77b4" for n in names]
    colours[names.index(best_name)] = "#2ca02c"
    ax.barh(names[::-1], maes[::-1], color=colours[::-1])
    for i, value in enumerate(maes[::-1]):
        ax.text(value + 1, i, f"${value:,.0f}k", va="center", fontsize=9)
    ax.set_xlabel("Mean absolute error on latest month ($000s) — lower is better")
    ax.set_title("Model comparison: MAE on held-out latest month")
    ax.set_xlim(0, max(maes) * 1.18)
    fig.tight_layout()
    path = chart_dir / "mae_by_model.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(str(path.relative_to(PROJECT_DIR)))

    # 2. Predicted vs actual for the best model, coloured by city
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for city, group in test.groupby("city"):
        idx = group.index
        pos = [test.index.get_loc(i) for i in idx]
        ax.scatter(
            group["price_aud"] / 1000,
            predictions[best_name][pos] / 1000,
            s=14, alpha=0.55, label=city,
        )
    ax.plot([300, 1000], [300, 1000], color="black", lw=1, ls="--", label="Perfect")
    ax.set_xlabel("Actual sold price ($000s)")
    ax.set_ylabel("Predicted sold price ($000s)")
    ax.set_title(f"Predicted vs actual — {best_name} (latest month)\nNote the hard $1M cap on actuals")
    ax.legend(fontsize=8, markerscale=1.6)
    fig.tight_layout()
    path = chart_dir / "predicted_vs_actual.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(str(path.relative_to(PROJECT_DIR)))

    # 3. Permutation importance (best model, test set)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ordered = importance.sort_values()
    ax.barh(ordered.index, ordered.values / 1000, color="#1f77b4")
    ax.set_xlabel("Increase in MAE when feature is shuffled ($000s)")
    ax.set_title(f"Permutation importance — {best_name}")
    fig.tight_layout()
    path = chart_dir / "feature_importance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(str(path.relative_to(PROJECT_DIR)))
    return saved


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR)
    args = parser.parse_args()

    df, stats = load_data(args.data_dir)
    test_month = df["sold_month"].max()
    origin = df["sold_month"].min()
    train = df[df["sold_month"] < test_month].copy()
    test = df[df["sold_month"] == test_month].copy()

    raw_train = train
    train = add_calendar_features(out_of_fold_suburb_encoding(train), origin)
    test = add_calendar_features(suburb_encoding(raw_train, test), origin)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train[feature_cols], train["price_aud"]
    X_test, y_test = test[feature_cols], test["price_aud"]

    predictions: dict[str, np.ndarray] = {}
    predictions["Global median baseline"] = np.full(
        len(test), raw_train["price_aud"].median()
    )
    predictions["Suburb median baseline"] = test["suburb_median_price"].values

    models = {
        "Ridge regression": make_pipeline(Ridge(alpha=10.0), scale_numeric=True),
        "Random forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        ),
        "Hist gradient boosting": make_pipeline(
            HistGradientBoostingRegressor(
                learning_rate=0.06, max_iter=500, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.1,
                random_state=RANDOM_STATE,
            )
        ),
    }
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        # Clip to the sample's own cap: the model can never legitimately
        # predict above $1M for this capped population.
        predictions[name] = np.clip(model.predict(X_test), 0, PRICE_CAP)

    model_metrics = {n: metrics(y_test, p) for n, p in predictions.items()}
    best_name = min(model_metrics, key=lambda n: model_metrics[n]["mae"])

    # Permutation importance for the best ML model (baselines excluded).
    best_ml = min(models, key=lambda n: model_metrics[n]["mae"])
    perm = permutation_importance(
        fitted[best_ml], X_test, y_test,
        n_repeats=5, random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    importance = pd.Series(perm.importances_mean, index=feature_cols).sort_values(
        ascending=False
    )

    # Ridge coefficients for interpretability.
    ridge = fitted["Ridge regression"]
    feature_names = ridge.named_steps["preprocess"].get_feature_names_out()
    coefficients = pd.Series(
        ridge.named_steps["model"].coef_, index=feature_names
    ).sort_values(key=abs, ascending=False)

    charts = save_charts(
        test, predictions, model_metrics, best_name, importance,
        args.output_dir / "charts",
    )

    results = {
        "dataset": stats,
        "split": {
            "method": "time-based: train on all months before the latest, test on latest month",
            "test_month": str(test_month),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_months": [str(origin), str(test_month - 1)],
            "test_rows_by_city": {
                k: int(v) for k, v in test["city"].value_counts().sort_index().items()
            },
            "test_unseen_suburb_rows": int((test["suburb_sale_count"] == 0).sum()),
        },
        "features": feature_cols,
        "models": model_metrics,
        "best_model": best_name,
        "best_ml_model": best_ml,
        "per_city": per_city_metrics(test, predictions),
        "permutation_importance_mae_increase_aud": {
            k: float(v) for k, v in importance.items()
        },
        "ridge_top_coefficients": {
            k: float(v) for k, v in coefficients.head(12).items()
        },
        "charts": charts,
        "caveats": [
            "Sample is capped at $1,000,000 by design (truncation bias): results describe the sub-$1M segment only and predictions are clipped at the cap.",
            "Withheld-price sales are excluded; if withheld prices skew high or low, the sample is biased accordingly.",
            "No house size, age, condition or renovation features — only city, suburb, land size, sale type and sold month.",
            "Suburb signal is a training-period median target encoding (out-of-fold for train rows); unseen suburbs fall back to the city median.",
            "Latest month is a partial month in the source data, so the test set is smaller and may not represent a full month.",
        ],
    }
    out_path = args.output_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print(f"Clean rows: {stats['clean_rows']:,}  "
          f"(train {len(train):,}, test {len(test):,} in {test_month})")
    print(f"{'Model':<28}{'MAE':>12}{'RMSE':>12}{'MAPE':>9}{'R2':>8}")
    for name, m in sorted(model_metrics.items(), key=lambda kv: kv[1]["mae"]):
        print(f"{name:<28}${m['mae']:>11,.0f}${m['rmse']:>11,.0f}"
              f"{m['mape_pct']:>8.1f}%{m['r2']:>8.3f}")
    print(f"\nBest model: {best_name}")
    print(f"Wrote {out_path} and charts: {', '.join(charts)}")
    return results


if __name__ == "__main__":
    main()
