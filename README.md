# Retail Store Sales Forecasting

Forecasts next week's sales for 45 retail stores and turns the forecast into a stock decision.
Built with Python, pandas, scikit-learn, SciPy and matplotlib. The whole pipeline runs with one command.

**Result:** a Ridge Regression model that predicts year-over-year growth forecasts weekly store sales
with **3.9% error (WAPE)**. That is **10.5% lower error than the strongest rule-of-thumb baseline**,
and it was the most accurate model in all 4 backtest periods, including the holiday season.

![Forecast vs actual](reports/figures/2_forecast_vs_actual.png)

## Business question

A retailer replenishes stores every week. Ordering too little loses sales; ordering too much ties up
cash and wastes stock. The planners need:

1. A reliable forecast of each store's sales for next week.
2. To know what drives sales (holidays, seasonality, the economy).
3. A recommended stock buffer per store, so shelves stay full in 95% of weeks.

## Data

Public Walmart store sales dataset: **45 stores x 143 weeks (Feb 2010 to Oct 2012), 6,435 rows.**
Columns: store, week, weekly sales, holiday flag, temperature, fuel price, CPI, unemployment.

## Approach

| Step | What it does | Code |
|---|---|---|
| 1. Data quality | 7 automated checks: missing values, duplicates, negative sales, missing weeks, date gaps, invalid flags, outliers | `src/data.py` |
| 2. Features | Lags, rolling averages, year-over-year growth signals, calendar and holiday features. Every feature uses only data known before the week being forecast | `src/features.py` |
| 3. Models | 3 rule-of-thumb baselines vs Ridge Regression, Random Forest and Gradient Boosting, each trained two ways (direct and year-over-year growth) | `src/models.py` |
| 4. Backtest | Rolling-origin backtest: 4 test periods of 13 weeks, each model retrained on only the data before each period | `run.py` |
| 5. Statistics | Holiday uplift with Welch t-tests, peak weeks, Spearman correlation with economic factors | `src/analysis.py` |
| 6. Decision | Safety stock per store from the 95th percentile of each store's forecast errors | `src/analysis.py` |

## Results

### Model comparison (average over 4 backtest periods)

| Model | WAPE | RMSE |
|---|---|---|
| **Ridge Regression (YoY growth)** | **3.9%** | **$63,508** |
| Random Forest (YoY growth) | 4.3% | $71,510 |
| Baseline: last year x recent growth | 4.3% | $72,386 |
| Gradient Boosting (YoY growth) | 4.5% | $73,860 |
| Baseline: same week last year | 5.6% | $87,401 |
| Ridge Regression (direct) | 5.9% | $95,067 |
| Random Forest (direct) | 5.9% | $112,887 |
| Gradient Boosting (direct) | 6.0% | $111,997 |
| Baseline: last week (naive) | 8.6% | $151,677 |

**What I learned:** my first models predicted sales directly and lost to the simple
"same week last year" rule (5.9% vs 5.6% error). Retail sales are dominated by seasonality, so I reframed
the problem: use last year's same week as the starting point and let the model predict only the
**growth** on top of it. That cut error from 5.9% to 3.9%. The simple, regularised linear model beat
the tree models because there are only ~2.5 years of data and the growth signal is close to linear.

### What drives sales

- **Thanksgiving week: +38% vs a normal week** (Welch t-test, p < 0.001).
- **The week before Christmas (week 51) is the biggest week of the year: 61% above a store's average.**
  The dataset's "Christmas" holiday flag marks the week *after* Christmas, which is actually 7% *below* normal.
  A planner relying on the flag would stock the wrong week.
- Super Bowl week: +3.4% (significant). Labor Day: no significant effect (p = 0.50).
- Temperature, fuel price, CPI and unemployment have almost no relationship with sales
  (all |Spearman rho| < 0.05), so the forecast does not need them.

### Decision: safety stock

To cover demand in 95% of weeks, the median store needs a buffer of **4.3% of weekly sales** above the forecast.
**Store 18 needs 24%**, far more than any other store. Its sales are much less predictable, so it
should be investigated before stock is simply added. Full table: `reports/safety_stock_by_store.csv`.

Full insight pack with all tables and charts: [`reports/insight_pack.md`](reports/insight_pack.md)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py      # data checks, backtest, charts and insight pack (about 15 seconds)
pytest -q          # tests, including checks that no future data leaks into the features
```

## Project structure

```
data/walmart_weekly_sales.csv   raw data
src/data.py                     loading and data quality checks
src/features.py                 feature engineering (no data leakage)
src/models.py                   baselines, ML models, WAPE and RMSE
src/analysis.py                 holiday statistics, correlations, safety stock
run.py                          one-command pipeline
tests/test_pipeline.py          data quality and leakage tests
reports/                        insight pack, charts, result tables
```

## Limitations and next steps

- Forecasts one week ahead. A longer horizon (e.g. 4 to 8 weeks for supplier orders) would need direct multi-step models.
- Only 2.5 years of history, so each week of the year is seen only twice. More history would help the tree models.
- Next: department-level forecasts, promotion and markdown data, and prediction intervals from quantile regression.
