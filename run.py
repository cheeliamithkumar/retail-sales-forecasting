"""Run the full pipeline with one command: python run.py

Steps: load data -> quality checks -> features -> backtest 5 models -> holdout forecast
-> statistical analysis -> safety-stock recommendation -> charts and insight pack.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src import analysis
from src.data import load_sales, quality_checks
from src.features import add_features
from src.models import baseline_forecasts, fit_predict, ml_models, rmse, wape

ROOT = Path(__file__).resolve().parent
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
# Four 13-week test windows (rolling-origin backtest). The last one is the final holdout.
FOLD_ENDS = ["2012-01-27", "2012-04-27", "2012-07-27", "2012-10-26"]
HORIZON_WEEKS = 13


def split(df, test_end):
    test_end = pd.Timestamp(test_end)
    train_end = test_end - pd.Timedelta(weeks=HORIZON_WEEKS)
    feats = add_features(df, train_end)
    train = feats[feats["Date"] <= train_end]
    test = feats[(feats["Date"] > train_end) & (feats["Date"] <= test_end)]
    return train, test


def backtest(df):
    rows, holdout = [], {}
    for end in FOLD_ENDS:
        train, test = split(df, end)
        preds = baseline_forecasts(test)
        for name, model in ml_models().items():
            preds[name] = fit_predict(model, train, test)
        for name, f in preds.items():
            rows.append({"fold_end": end, "model": name,
                         "WAPE": wape(test["Weekly_Sales"], f), "RMSE": rmse(test["Weekly_Sales"], f)})
        holdout = {"train": train, "test": test, "preds": preds}
    res = pd.DataFrame(rows)
    summary = (res.groupby("model")[["WAPE", "RMSE"]].mean()
               .sort_values("WAPE").reset_index())
    return res, summary, holdout


def charts(df, holdout, best, uplift, importance):
    FIGS.mkdir(parents=True, exist_ok=True)
    test, preds = holdout["test"], holdout["preds"]

    total = df.groupby("Date")["Weekly_Sales"].sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(total.index, total.values, lw=1.4)
    for d in df.loc[df["Holiday_Flag"] == 1, "Date"].unique():
        ax.axvline(d, color="tab:red", alpha=.15)
    ax.set(title="Total weekly sales, 45 stores (red = holiday weeks)", ylabel="Sales ($M)")
    fig.tight_layout(); fig.savefig(FIGS / "1_total_weekly_sales.png", dpi=150); plt.close(fig)

    t = test.assign(forecast=preds[best])
    agg = t.groupby("Date")[["Weekly_Sales", "forecast"]].sum() / 1e6
    naive = test.assign(f=preds["Baseline: last week (naive)"]).groupby("Date")["f"].sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(agg.index, agg["Weekly_Sales"], label="Actual", lw=2)
    ax.plot(agg.index, agg["forecast"], label=f"Forecast: {best}", lw=2, ls="--")
    ax.plot(naive.index, naive.values, label="Baseline: last week", lw=1, alpha=.6)
    ax.set(title="Holdout period: actual vs forecast (all stores)", ylabel="Sales ($M)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGS / "2_forecast_vs_actual.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(uplift["holiday"], uplift["uplift_vs_normal_week"] * 100,
           color=["tab:green" if v > 0 else "tab:red" for v in uplift["uplift_vs_normal_week"]])
    ax.axhline(0, color="black", lw=.8)
    ax.set(title="Holiday week sales vs a normal week", ylabel="Uplift (%)")
    fig.tight_layout(); fig.savefig(FIGS / "3_holiday_uplift.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    imp = importance.sort_values("importance")
    ax.barh(imp["feature"], imp["importance"])
    ax.set(title="What drives the forecast (permutation importance)", xlabel="Increase in error when the feature is shuffled")
    fig.tight_layout(); fig.savefig(FIGS / "4_feature_importance.png", dpi=150); plt.close(fig)


def pct(x):
    return f"{x * 100:.1f}%"


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load_sales()
    qc = quality_checks(df)
    folds, summary, holdout = backtest(df)
    folds.to_csv(REPORTS / "backtest_by_fold.csv", index=False)
    summary.to_csv(REPORTS / "model_comparison.csv", index=False)

    ml_names = list(ml_models())
    best = summary[summary["model"].isin(ml_names)].iloc[0]["model"]
    best_baseline = summary[~summary["model"].isin(ml_names)].iloc[0]
    best_row = summary[summary["model"] == best].iloc[0]
    improvement = 1 - best_row["WAPE"] / best_baseline["WAPE"]

    train, test = holdout["train"], holdout["test"]
    model = ml_models()[best].fit(train)
    target = test["yoy_target"] if model.approach == "yoy" else test["Weekly_Sales"]
    pi = permutation_importance(model.estimator, test[model.features], target, n_repeats=5, random_state=42)
    importance = pd.DataFrame({"feature": model.features, "importance": pi.importances_mean})

    uplift, overall = analysis.holiday_uplift(df)
    peaks = analysis.peak_weeks(df)
    macro = analysis.macro_correlations(df)
    buffers = analysis.safety_stock(test, holdout["preds"][best])
    buffers.to_csv(REPORTS / "safety_stock_by_store.csv", index=False)
    charts(df, holdout, best, uplift, importance)

    top_feats = importance.sort_values("importance", ascending=False)["feature"].head(3).tolist()
    lines = [
        "# Insight pack: retail store sales forecasting",
        "",
        f"Data: {df['Store'].nunique()} stores x {df['Date'].nunique()} weeks "
        f"({df['Date'].min():%d %b %Y} to {df['Date'].max():%d %b %Y}), {len(df):,} rows.",
        "Task: forecast each store's sales for the next week.",
        "",
        "## 1. Data quality",
        qc.to_markdown(index=False),
        "",
        "Outliers flagged here are kept: they fall in real peak weeks (Thanksgiving, Christmas), not data errors.",
        "",
        f"## 2. Model comparison (rolling-origin backtest, {len(FOLD_ENDS)} folds x {HORIZON_WEEKS} weeks)",
        summary.assign(WAPE=summary["WAPE"].map(pct), RMSE=summary["RMSE"].map(lambda v: f"${v:,.0f}"))
        .to_markdown(index=False),
        "",
        f"**Best model: {best}.** Average WAPE {pct(best_row['WAPE'])} vs {pct(best_baseline['WAPE'])} "
        f"for the best rule-of-thumb baseline ({best_baseline['model']}): "
        f"**{pct(improvement)} lower forecast error.**" if improvement > 0 else
        f"**The best rule-of-thumb baseline is still {pct(-improvement)} more accurate.**",
        "",
        f"Most important inputs: {', '.join(top_feats)}.",
        "",
        "## 3. What drives sales",
        f"Holiday weeks overall: {pct(overall['uplift'])} vs normal weeks "
        f"(Welch t-test p = {overall['p_value']:.3g}).",
        "",
        uplift.assign(uplift_vs_normal_week=uplift["uplift_vs_normal_week"].map(pct),
                      p_value=uplift["p_value"].map(lambda v: f"{v:.3g}")).to_markdown(index=False),
        "",
        "Peak calendar weeks (sales index, 1.0 = store's average week):",
        "",
        peaks.round(3).to_markdown(index=False),
        "",
        "External factors (Spearman correlation with the sales index):",
        "",
        macro.round(3).to_markdown(index=False),
        "",
        "## 4. Decision: safety stock per store",
        "Extra stock above the forecast needed to cover demand in 95% of weeks, "
        "based on each store's forecast errors in the holdout period.",
        "",
        f"Median buffer: {pct(buffers['buffer_pct_of_sales'].median())} of weekly sales. "
        "Stores that need the most:",
        "",
        buffers.head(5).assign(
            avg_weekly_sales=buffers["avg_weekly_sales"].map(lambda v: f"${v:,.0f}"),
            buffer_needed=buffers["buffer_needed"].map(lambda v: f"${v:,.0f}"),
            buffer_pct_of_sales=buffers["buffer_pct_of_sales"].map(pct)).head(5).to_markdown(index=False),
        "",
        "## Charts",
        *[f"![{p.stem}](figures/{p.name})" for p in sorted(FIGS.glob("*.png"))],
    ]
    (REPORTS / "insight_pack.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:45]))
    print(f"\nWrote {REPORTS / 'insight_pack.md'}")


if __name__ == "__main__":
    main()
