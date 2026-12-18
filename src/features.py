"""Features for forecasting next week's sales.

Important: features for week t can only use sales up to week t-1. The calendar
and holiday flag for week t are fine to use since you know those in advance.
"""
import numpy as np
import pandas as pd

# Features for models that predict sales directly.
FEATURES = [
    "lag_1", "lag_2", "lag_52", "roll_mean_4", "roll_std_4",
    "week_of_year", "month", "Holiday_Flag", "store_mean",
]

# Features for models that predict year-over-year growth (sales / same week last year).
YOY_FEATURES = [
    "yoy_lag_1", "yoy_roll_4", "yoy_roll_13", "seasonal_index_ly",
    "week_of_year", "month", "Holiday_Flag", "log_store_mean",
]


def add_features(df: pd.DataFrame, train_end: pd.Timestamp) -> pd.DataFrame:
    """Adds lag, rolling, growth and calendar features.

    store_mean only uses weeks up to train_end, otherwise test data would leak in.
    """
    out = df.sort_values(["Store", "Date"]).copy()
    by_store = out.groupby("Store")["Weekly_Sales"]

    def rolling(shift, window, how="mean"):
        s = by_store.shift(shift)
        return s.groupby(out["Store"]).transform(lambda x: getattr(x.rolling(window), how)())

    out["lag_1"] = by_store.shift(1)
    out["lag_2"] = by_store.shift(2)
    out["lag_52"] = by_store.shift(52)
    out["lag_53"] = by_store.shift(53)
    out["roll_mean_4"] = rolling(1, 4)
    out["roll_std_4"] = rolling(1, 4, "std")

    # growth: recent weeks compared with the same weeks a year ago
    out["yoy_lag_1"] = out["lag_1"] / out["lag_53"]
    out["yoy_roll_4"] = out["roll_mean_4"] / rolling(53, 4)
    out["yoy_roll_13"] = rolling(1, 13) / rolling(53, 13)
    # was the same week last year a spike compared to the weeks around it?
    out["seasonal_index_ly"] = out["lag_52"] / rolling(53, 4)

    out["week_of_year"] = out["Date"].dt.isocalendar().week.astype(int)
    out["month"] = out["Date"].dt.month
    train_means = out[out["Date"] <= train_end].groupby("Store")["Weekly_Sales"].mean()
    out["store_mean"] = out["Store"].map(train_means)
    out["log_store_mean"] = np.log(out["store_mean"])
    out["yoy_target"] = out["Weekly_Sales"] / out["lag_52"]
    needed = sorted(set(FEATURES + YOY_FEATURES))
    return out.dropna(subset=needed).reset_index(drop=True)
