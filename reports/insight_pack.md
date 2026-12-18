# Insight pack: retail store sales forecasting

Data: 45 stores x 143 weeks (05 Feb 2010 to 26 Oct 2012), 6,435 rows.
Task: forecast each store's sales for the next week.

## 1. Data quality
| check                                 |   failing_records |
|:--------------------------------------|------------------:|
| missing values                        |                 0 |
| duplicate store-week rows             |                 0 |
| negative or zero sales                |                 0 |
| stores with missing weeks             |                 0 |
| non-weekly date gaps                  |                 0 |
| holiday flag not 0/1                  |                 0 |
| sales outliers (|z| > 3 within store) |               134 |

Outliers flagged here are kept: they fall in real peak weeks (Thanksgiving, Christmas), not data errors.

## 2. Model comparison (rolling-origin backtest, 4 folds x 13 weeks)
| model                               | WAPE   | RMSE     |
|:------------------------------------|:-------|:---------|
| Ridge Regression (YoY growth)       | 3.9%   | $63,508  |
| Random Forest (YoY growth)          | 4.3%   | $71,510  |
| Baseline: last year x recent growth | 4.3%   | $72,386  |
| Gradient Boosting (YoY growth)      | 4.5%   | $73,860  |
| Baseline: same week last year       | 5.6%   | $87,401  |
| Ridge Regression (direct)           | 5.9%   | $95,067  |
| Random Forest (direct)              | 5.9%   | $112,887 |
| Gradient Boosting (direct)          | 6.0%   | $111,997 |
| Baseline: last week (naive)         | 8.6%   | $151,677 |

**Best model: Ridge Regression (YoY growth).** Average WAPE 3.9% vs 4.3% for the best rule-of-thumb baseline (Baseline: last year x recent growth): **10.5% lower forecast error.**

Most important inputs: yoy_roll_4, yoy_roll_13, seasonal_index_ly.

## 3. What drives sales
Holiday weeks overall: 7.4% vs normal weeks (Welch t-test p = 5.61e-13).

| holiday      |   weeks_observed | uplift_vs_normal_week   |   p_value |
|:-------------|-----------------:|:------------------------|----------:|
| Super Bowl   |              135 | 3.4%                    |  2.48e-05 |
| Labor Day    |              135 | 0.6%                    |  0.502    |
| Thanksgiving |               90 | 38.3%                   |  2.37e-28 |
| Christmas    |               90 | -7.4%                   |  6.9e-08  |

Peak calendar weeks (sales index, 1.0 = store's average week):

|   week |   avg_sales_index |
|-------:|------------------:|
|     51 |             1.611 |
|     47 |             1.376 |
|     50 |             1.259 |
|     49 |             1.156 |
|     48 |             1.044 |

External factors (Spearman correlation with the sales index):

| factor       |   spearman_rho |   p_value |
|:-------------|---------------:|----------:|
| Temperature  |          0.03  |     0.015 |
| Fuel_Price   |          0.024 |     0.053 |
| CPI          |          0.038 |     0.002 |
| Unemployment |         -0.044 |     0     |

## 4. Decision: safety stock per store
Extra stock above the forecast needed to cover demand in 95% of weeks, based on each store's forecast errors in the holdout period.

Median buffer: 4.3% of weekly sales. Stores that need the most:

|   Store | avg_weekly_sales   | buffer_needed   | buffer_pct_of_sales   |
|--------:|:-------------------|:----------------|:----------------------|
|      18 | $1,053,168         | $253,207        | 24.0%                 |
|      21 | $686,065           | $77,444         | 11.3%                 |
|      29 | $514,006           | $43,768         | 8.5%                  |
|      30 | $434,057           | $35,749         | 8.2%                  |
|      28 | $1,241,656         | $99,108         | 8.0%                  |

## Charts
![1_total_weekly_sales](figures/1_total_weekly_sales.png)
![2_forecast_vs_actual](figures/2_forecast_vs_actual.png)
![3_holiday_uplift](figures/3_holiday_uplift.png)
![4_feature_importance](figures/4_feature_importance.png)
