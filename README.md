# Retail Store Sales Forecasting

I wanted to work on a forecasting problem that looks like what a retail analytics team actually deals with,
so I took the public Walmart weekly sales data (45 stores, Feb 2010 to Oct 2012) and tried to answer a
simple question: how much will each store sell next week, and how much extra stock should it carry?

Short version of where I ended up: a Ridge Regression model that predicts growth over the same week last
year gets the forecast error (WAPE) down to 3.9%. The best simple rule I could come up with gets 4.3%,
so that's about 10% less error, and the model came out on top in every one of the 4 test periods I used,
including the holiday season.

![Forecast vs actual](reports/figures/2_forecast_vs_actual.png)

## The data

6,435 rows, one per store per week. Columns are store, date, weekly sales, a holiday flag, temperature,
fuel price, CPI and unemployment. The data was already clean (no missing values, no duplicates, no gaps
in the weeks), but I still wrote checks for all of that in `src/data.py` so the pipeline would catch it if
the file ever changed. The 134 "outliers" it flags are real Thanksgiving and Christmas weeks, so I kept them.

## How I approached it

I started with baselines before touching any ML, because I needed something to beat:

- last week's sales
- the same week last year
- the same week last year, adjusted by how the store has been trending over the last 4 weeks

Then I tried Ridge Regression, Random Forest and Gradient Boosting from scikit-learn.

For testing I didn't want a single random split, since with time series that leaks future data into
training. Instead I did a rolling backtest: 4 periods of 13 weeks each, and for each one the models are
trained only on data from before it. There are also tests in `tests/` that check no feature uses the
current week's or future sales.

## What went wrong first

My first models predicted weekly sales directly from lags and calendar features, and they lost to the
"same week last year" baseline (5.9% error vs 5.6%). That surprised me at first, but it makes sense:
retail sales are mostly seasonal, and with only 2.5 years of data the models only see each week of the
year twice.

So I changed what the models predict. Instead of sales, they predict growth (this week / same week last
year), and the forecast is last year's sales times that growth. Last year's number carries the seasonal
pattern, and the model only has to learn the trend. That brought the error from 5.9% down to 3.9%.

The simple Ridge model beat the tree models here, which I think is down to the small amount of data and
the growth signal being fairly linear.

## Results

Average over the 4 test periods:

| Model | WAPE | RMSE |
|---|---|---|
| Ridge Regression (YoY growth) | 3.9% | $63,508 |
| Random Forest (YoY growth) | 4.3% | $71,510 |
| Baseline: last year x recent growth | 4.3% | $72,386 |
| Gradient Boosting (YoY growth) | 4.5% | $73,860 |
| Baseline: same week last year | 5.6% | $87,401 |
| Ridge Regression (direct) | 5.9% | $95,067 |
| Random Forest (direct) | 5.9% | $112,887 |
| Gradient Boosting (direct) | 6.0% | $111,997 |
| Baseline: last week | 8.6% | $151,677 |

## Other things I found

- Thanksgiving week sells 38% more than a normal week (Welch t-test, p < 0.001).
- The biggest week of the year is actually the week before Christmas, about 61% above a store's
  average. The dataset's Christmas flag is on the week after Christmas, which is 7% below normal.
  If you planned stock off that flag you'd get the timing wrong.
- Super Bowl week is up about 3%. Labor Day didn't show any real effect (p = 0.50).
- Temperature, fuel price, CPI and unemployment barely relate to sales (all Spearman correlations
  under 0.05), so I left them out of the final model.

## Turning it into a stock decision

A forecast on its own doesn't tell a store how much to order, so I used each store's forecast errors to
work out how much buffer it needs to cover demand in 95% of weeks. For most stores that's around 4% of
weekly sales. Store 18 is the odd one out at 24%, so I'd want to look into what's going on there before
just sending it more stock. The full list is in `reports/safety_stock_by_store.csv`.

All the tables and charts are in [`reports/insight_pack.md`](reports/insight_pack.md).

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
pytest -q
```

`run.py` does everything in one go (data checks, backtest, charts, report) and takes about 15 seconds.

## Files

```
data/walmart_weekly_sales.csv   the raw data
src/data.py                     loading and data checks
src/features.py                 lags, rolling averages, growth features
src/models.py                   baselines, models, error metrics
src/analysis.py                 holiday tests, correlations, safety stock
run.py                          runs the whole thing
tests/test_pipeline.py          data and leakage tests
reports/                        output tables, charts and the insight pack
```

## What I'd do next

- Forecast further ahead. One week is fine for store replenishment, but supplier orders need 4 to 8 weeks.
- Get more history. The tree models would probably do better with 5+ years.
- Break it down by department and add promotion data, which this dataset doesn't have.
- Add prediction intervals with quantile regression instead of working out the buffer afterwards.
