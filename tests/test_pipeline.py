import numpy as np
import pandas as pd

from src.data import load_sales, quality_checks
from src.features import FEATURES, YOY_FEATURES, add_features
from src.models import wape


def test_data_loads_clean():
    df = load_sales()
    qc = quality_checks(df).set_index("check")["failing_records"]
    assert qc["missing values"] == 0
    assert qc["duplicate store-week rows"] == 0
    assert qc["negative or zero sales"] == 0


def test_features_do_not_use_current_or_future_sales():
    df = load_sales()
    train_end = pd.Timestamp("2012-04-27")
    feats = add_features(df, train_end)
    store = feats[feats["Store"] == 1].set_index("Date")
    raw = df[df["Store"] == 1].set_index("Date")["Weekly_Sales"]
    week = store.index[store.index > train_end][3]  # a test-period week
    prev = raw.index[raw.index.get_loc(week) - 1]
    assert store.loc[week, "lag_1"] == raw.loc[prev]
    # Changing this week's sales must not change this week's features.
    changed = df.copy()
    changed.loc[(changed["Store"] == 1) & (changed["Date"] == week), "Weekly_Sales"] *= 10
    feats2 = add_features(changed, train_end)
    row = lambda f: f[(f["Store"] == 1) & (f["Date"] == week)][FEATURES + YOY_FEATURES]
    pd.testing.assert_frame_equal(row(feats).reset_index(drop=True), row(feats2).reset_index(drop=True))


def test_store_mean_ignores_test_period():
    df = load_sales()
    train_end = pd.Timestamp("2012-04-27")
    changed = df.copy()
    changed.loc[changed["Date"] > train_end, "Weekly_Sales"] *= 5
    a = add_features(df, train_end)["store_mean"].to_numpy()
    b = add_features(changed, train_end)["store_mean"].to_numpy()
    assert np.allclose(a, b)


def test_wape():
    assert wape([100, 100], [90, 110]) == 0.1
