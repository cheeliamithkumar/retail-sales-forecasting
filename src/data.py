"""Load the weekly store sales data and run data quality checks."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "walmart_weekly_sales.csv"

COLUMNS = ["Store", "Date", "Weekly_Sales", "Holiday_Flag",
           "Temperature", "Fuel_Price", "CPI", "Unemployment"]


def load_sales(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV, parse dates and sort by store and week."""
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    df["Holiday_Flag"] = df["Holiday_Flag"].astype(int)
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per check with the number of failing records (0 = pass)."""
    weeks_per_store = df.groupby("Store")["Date"].nunique()
    expected_weeks = df["Date"].nunique()
    gaps = df.groupby("Store")["Date"].diff().dropna()
    z = (df["Weekly_Sales"] - df.groupby("Store")["Weekly_Sales"].transform("mean")) \
        / df.groupby("Store")["Weekly_Sales"].transform("std")
    checks = {
        "missing values": int(df[COLUMNS].isna().sum().sum()),
        "duplicate store-week rows": int(df.duplicated(["Store", "Date"]).sum()),
        "negative or zero sales": int((df["Weekly_Sales"] <= 0).sum()),
        "stores with missing weeks": int((weeks_per_store != expected_weeks).sum()),
        "non-weekly date gaps": int((gaps != pd.Timedelta(days=7)).sum()),
        "holiday flag not 0/1": int((~df["Holiday_Flag"].isin([0, 1])).sum()),
        "sales outliers (|z| > 3 within store)": int((z.abs() > 3).sum()),
    }
    return pd.DataFrame({"check": list(checks), "failing_records": list(checks.values())})
