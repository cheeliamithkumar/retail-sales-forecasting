"""Forecasting models: rule-of-thumb baselines and machine learning models.

Two ML approaches are compared:
- direct: predict weekly sales from lags and calendar features
- year-over-year (YoY): predict growth vs the same week last year, then
  forecast = same week last year x predicted growth. This keeps last year's
  seasonal pattern (Thanksgiving, Christmas) and lets the model learn the trend.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, YOY_FEATURES


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total absolute error / total sales."""
    actual, forecast = np.asarray(actual), np.asarray(forecast)
    return float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def rmse(actual, forecast) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(forecast)) ** 2)))


def baseline_forecasts(test: pd.DataFrame) -> dict:
    """Simple rules a planner might use without a model."""
    return {
        "Baseline: last week (naive)": test["lag_1"].to_numpy(),
        "Baseline: same week last year": test["lag_52"].to_numpy(),
        "Baseline: last year x recent growth": (test["lag_52"] * test["yoy_roll_4"]).to_numpy(),
    }


class Forecaster:
    """Wraps a scikit-learn regressor as a direct or year-over-year forecaster."""

    def __init__(self, estimator, approach: str):
        self.estimator, self.approach = estimator, approach
        self.features = YOY_FEATURES if approach == "yoy" else FEATURES

    def fit(self, train: pd.DataFrame):
        target = train["yoy_target"] if self.approach == "yoy" else train["Weekly_Sales"]
        self.estimator.fit(train[self.features], target)
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        pred = self.estimator.predict(test[self.features])
        return pred * test["lag_52"].to_numpy() if self.approach == "yoy" else pred


def ml_models() -> dict:
    def rf():
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)

    def gb():
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, random_state=42)

    def ridge():
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    return {
        "Ridge Regression (direct)": Forecaster(ridge(), "direct"),
        "Random Forest (direct)": Forecaster(rf(), "direct"),
        "Gradient Boosting (direct)": Forecaster(gb(), "direct"),
        "Ridge Regression (YoY growth)": Forecaster(ridge(), "yoy"),
        "Random Forest (YoY growth)": Forecaster(rf(), "yoy"),
        "Gradient Boosting (YoY growth)": Forecaster(gb(), "yoy"),
    }


def fit_predict(model: Forecaster, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return model.fit(train).predict(test)
