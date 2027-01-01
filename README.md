# Predicting sub-$1M house prices from House Hunter data

**Tashvin Batra** — data scientist, Canberra. A small, honest ML project built on data I collected myself.

I built [House Hunter](https://house-hunter-by-tashvin.netlify.app) to answer a question first-home and entry-level buyers actually ask: *what does up to $1M buy?* It tracks exact 4-bed / 2-bath / 2-car freestanding house sales at or under $1,000,000 across six Australian cities — Gold Coast, Brisbane, Perth, Canberra, Melbourne and Adelaide — merged from realestate.com.au and Domain.

This project asks the follow-up: **given the city, suburb, land size and sold month, how well can a model predict the sold price?**

## Headline result

On a held-out latest month (Dec 2026, 570 sales the model never trained on), gradient boosting predicts the sold price with a **mean absolute error of $59,829 (7.7% MAPE)** — against $106,148 for a global-median baseline and $70,104 for simply predicting the suburb's median price.

The interesting finding is how strong that suburb baseline is. Location does most of the work; the ML models earn their keep by adjusting within the suburb, mainly for land size.

## Data

- **15,818 raw sales**, 1 Dec 2025 – 21 Dec 2026, one 12-month merged CSV per city from House Hunter.
- **803 withheld/blank prices dropped** → **15,015 clean sales** across 717 suburbs (Melbourne 7,738; Perth 3,078; Brisbane 2,723; Adelaide 785; Canberra 374; Gold Coast 317).
- Every row is an exact 4/2/2 freestanding house sold for **≤ $1,000,000**. That cap is the whole point of House Hunter — and the biggest limitation of this model (see below).
- Land size is missing for 2,029 sales (13.5%); those are median-imputed inside the pipeline rather than dropped.

## Approach

**Time-based split, no leakage.** Train on Dec 2025 – Nov 2026 (14,445 sales), test on Dec 2026 (570 sales). A random split would let the model peek at the same month's market conditions and flatter the score.

**Features:** city, sale type, land size (and log land size), sold-month trend + seasonality (sin/cos), and suburb information as a **target encoding** — the suburb's median sold price and sale count from the training period. Training rows get 5-fold out-of-fold encodings so a row never sees its own price; test rows use full-train medians, and suburbs unseen in training (22 test rows) fall back to the city median.

**Models compared**, all in scikit-learn pipelines (median imputation, one-hot encoding for city/sale type):

1. Global median baseline
2. Suburb median baseline
3. Ridge regression
4. Random forest (400 trees)
5. HistGradientBoosting

Predictions are clipped at $1M — for this capped population the model can never legitimately predict above the cap.

## Results (held-out Dec 2026, n = 570)

| Model | MAE | RMSE | MAPE | Median APE | R² |
|---|---:|---:|---:|---:|---:|
| **Hist gradient boosting** | **$59,829** | **$76,228** | **7.7%** | 6.3% | 0.590 |
| Random forest | $60,354 | $76,571 | 7.8% | 6.4% | 0.587 |
| Ridge regression | $64,748 | $86,774 | 8.4% | 6.0% | 0.469 |
| Suburb median baseline | $70,104 | $95,277 | 9.2% | 6.7% | 0.360 |
| Global median baseline | $106,148 | $127,042 | 14.6% | 11.6% | −0.138 |

![MAE by model](charts/mae_by_model.png)

### Per city (gradient boosting)

| City | Test sales | MAE | MAPE |
|---|---:|---:|---:|
| Gold Coast | 18 | $46,348 | 4.9% |
| Perth | 80 | $56,193 | 6.9% |
| Melbourne | 373 | $59,879 | 8.0% |
| Adelaide | 18 | $61,156 | 8.0% |
| Canberra | 16 | $63,763 | 7.3% |
| Brisbane | 65 | $66,412 | 8.0% |

Small counts for Canberra, Gold Coast and Adelaide — indicative only. Melbourne is 373 of the 570 test rows, so the headline numbers mostly describe Melbourne.

### What drives predictions?

Permutation importance on the test set (increase in MAE when a feature is shuffled):

- **Suburb median price: +$43,697** — location is king, as expected.
- **Land size: +$13,230** — the main within-suburb adjustment.
- **Suburb sale count: +$4,919** — a proxy for how trustworthy the suburb median is.
- Sale type (+$521) and city (+$233) add almost nothing once suburb is known.
- Month features score ~0: inside a 12-month capped sample there is little usable time trend. `log_land_m2` is redundant next to `land_m2` for a tree model (it still helps Ridge, where it's the second-largest coefficient after suburb median).

![Feature importance](charts/feature_importance.png)

![Predicted vs actual](charts/predicted_vs_actual.png)

Note the hard right edge at $1M in the scatter — that's the sample cap, not the market. Predictions also compress below ~$950k: the model rarely predicts near the cap, which is exactly the truncation effect described next.

## Limitations — read before quoting any number

- **$1M cap (truncation bias).** Every sale is ≤$1M by design. This model describes the sub-$1M segment only and cannot value a house above the cap. In expensive suburbs only the cheaper houses enter the sample, so suburb medians — and predictions — are biased low there, and errors near the cap are one-sided.
- **Withheld prices are excluded** (803 of 15,818 rows, 5.1%). If withheld sales skew expensive, the sample is biased accordingly. I recovered some withheld prices for House Hunter via Domain sale-history pages, but not all.
- **Thin features.** No internal floor area, house age, condition, renovations, school zones or distance to CBD. Two houses in the same suburb on the same land size can differ by $150k+ for reasons invisible here — that is most of the remaining $60k MAE.
- **Suburb medians from few sales are noisy.** The sale-count feature lets the model discount them, but a suburb with three training sales is still a guess.
- **Partial test month.** Dec 2026 runs to the 21st in the source data, so the test set is smaller than a full month and skewed to Melbourne.
- **Melbourne source gap.** Melbourne's 12-month file is Domain-heavy (the realestate.com.au backfill is still outstanding); the other five cities are dual-source. City comparisons carry that caveat.
- **Not a valuation tool.** Automated estimate on a capped, self-collected sample. Do not price a house with this.

## Try the web app

`app.py` is a Streamlit app: pick a city and suburb, set the land size, and get a predicted price with the suburb median and the model's average error for context.

```bash
cd house-price-ml
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

The app loads a pre-trained model (`model.pkl`, gradient boosting retrained on all 15,015 clean sales) plus `suburb_stats.csv` — aggregated suburb medians and sale counts only. **The raw listings are not in this repo**: `data/` is gitignored, so no scraped addresses or individual sales are published. Suburbs with no training sales fall back to the city median, same as in training.

### Deploy on Streamlit Community Cloud (free)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. "Create app" → pick the repo, branch `main`, main file path `app.py`.
4. Deploy. Streamlit installs `requirements.txt` and serves the app at a public `*.streamlit.app` URL.

No secrets or API keys are needed. To refresh the deployed model after new House Hunter data arrives, rerun `make_model.py` locally (below), commit the updated `model.pkl` / `suburb_stats.csv` / `model_metadata.json`, and push — Streamlit Cloud redeploys automatically.

## How to run the analysis

```bash
cd house-price-ml
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py       # evaluation: results.json + charts/
.venv/bin/python make_model.py  # deployment artifacts: model.pkl etc.
```

`train.py` reads the House Hunter 12-month CSVs (path configurable with `--data-dir`), retrains everything, and rewrites `results.json` plus the three charts in `charts/`. Runtime is about 35 seconds. `house_price_ml.ipynb` is the same analysis as an executed notebook, with the reasoning inline. `make_model.py` trains the final model on all clean sales and writes the artifacts the app loads; it needs the raw CSVs, which are not published here.

## Next steps

- Add internal floor area and house age if a source allows it — the two features most likely to cut MAE.
- Try price-per-m² as an alternative target.
- Roll the time split forward month by month as House Hunter refreshes weekly, and track MAE drift.
- Check calibration specifically near the $1M cap, where truncation bites hardest.
- Finish the Melbourne realestate.com.au backfill so all six cities are dual-source.

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit web app (city/suburb/land size → predicted price) |
| `train.py` | End-to-end training/evaluation script |
| `make_model.py` | Trains the final model on all sales; writes deployment artifacts |
| `model.pkl` | Fitted gradient boosting pipeline the app loads |
| `suburb_stats.csv` | Aggregated suburb medians/counts (no raw listings) |
| `model_metadata.json` | Metrics, city medians, prediction settings for the app |
| `house_price_ml.ipynb` | Executed notebook version with commentary |
| `results.json` | Full metrics, per-city breakdown, importances, caveats |
| `charts/` | MAE by model, predicted vs actual, feature importance |
| `requirements.txt` | pandas, scikit-learn, matplotlib, streamlit (+ notebook tooling) |
