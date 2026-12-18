"""Statistical analysis of what drives store sales, and a safety-stock decision layer."""
import numpy as np
import pandas as pd
from scipy import stats

HOLIDAY_BY_MONTH = {2: "Super Bowl", 9: "Labor Day", 11: "Thanksgiving", 12: "Christmas"}


def sales_index(df: pd.DataFrame) -> pd.Series:
    """Weekly sales divided by that store's average, so big and small stores compare fairly."""
    return df["Weekly_Sales"] / df.groupby("Store")["Weekly_Sales"].transform("mean")


def holiday_uplift(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Uplift of each holiday week over normal weeks, with a Welch t-test overall."""
    d = df.assign(index=sales_index(df))
    normal = d.loc[d["Holiday_Flag"] == 0, "index"]
    holiday = d.loc[d["Holiday_Flag"] == 1, "index"]
    t, p = stats.ttest_ind(holiday, normal, equal_var=False)
    rows = []
    for month, name in HOLIDAY_BY_MONTH.items():
        h = d[(d["Holiday_Flag"] == 1) & (d["Date"].dt.month == month)]["index"]
        th, ph = stats.ttest_ind(h, normal, equal_var=False)
        rows.append({"holiday": name, "weeks_observed": len(h),
                     "uplift_vs_normal_week": h.mean() / normal.mean() - 1, "p_value": ph})
    overall = {"uplift": holiday.mean() / normal.mean() - 1, "t_stat": t, "p_value": p}
    return pd.DataFrame(rows), overall


def peak_weeks(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Calendar weeks with the highest average sales index, across all stores and years."""
    d = df.assign(index=sales_index(df), week=df["Date"].dt.isocalendar().week.astype(int))
    out = d.groupby("week")["index"].mean().sort_values(ascending=False).head(n)
    return out.rename("avg_sales_index").reset_index()


def macro_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the sales index with external factors."""
    d = df.assign(index=sales_index(df))
    rows = []
    for col in ["Temperature", "Fuel_Price", "CPI", "Unemployment"]:
        rho, p = stats.spearmanr(d[col], d["index"])
        rows.append({"factor": col, "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows)


def safety_stock(test: pd.DataFrame, forecast: np.ndarray, service_level: float = 0.95) -> pd.DataFrame:
    """Per store: how much extra stock above the forecast covers demand in `service_level` of weeks.

    Uses the store's own forecast errors (actual - forecast) on the holdout period.
    """
    d = test[["Store", "Weekly_Sales"]].assign(error=test["Weekly_Sales"].to_numpy() - forecast)
    g = d.groupby("Store")
    out = pd.DataFrame({
        "avg_weekly_sales": g["Weekly_Sales"].mean(),
        "buffer_needed": g["error"].quantile(service_level).clip(lower=0),
    })
    out["buffer_pct_of_sales"] = out["buffer_needed"] / out["avg_weekly_sales"]
    return out.sort_values("buffer_pct_of_sales", ascending=False).reset_index()
