"""
second_window.py  —  Stage 5 of the pipeline: the main tests repeated on an earlier evaluation window
====================================================================================================
Do the main conclusions hold in a different period?
  Main window  : models developed on data to 2 July 2021, evaluated July 2021 - December 2025 (as in the paper).
  Early window : models developed on data before 1 January 2015 only, evaluated 1 January 2015 - 2 July 2021.
                 The early window ends where the main evaluation period begins, so the two never overlap and the
                 early window never uses any data from the main evaluation period.

The same code runs on both windows, so the main-window rows also check that this script reproduces the paper.
Only models that need no hyperparameter search are used: OLS, ridge with its penalty chosen by cross-validation
inside each training window, a random forest with fixed settings, EWMA and GARCH. The tuned machine-learning and
neural models of the main pipeline are not re-run, because their settings were chosen on data up to 2021, which
includes the early window.                                                  -> paper Section 7.5, Table S7

    python second_window.py          (about one minute)
Output: outputs_rob/W_second_window_*.csv, W_variance_forecasts_*.csv and W_second_window_summary.md
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shared import (MARKET_INPUTS, NEXT_DAY_INPUTS, REFIT_EVERY, SAME_DAY_INPUTS, bh, build_daily_returns,
                    development_size, dm_test_on_loss, historical_mean_forecast, load_fix_day_prices, out_dir,
                    pt_test, walk_forward)

warnings.filterwarnings("ignore")
OUT = out_dir("outputs_rob")
OUT.mkdir(exist_ok=True)
MAIN_OUTPUTS = out_dir("outputs_v2")
EARLY_START, DEV_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2021-07-02")
MAIN_WINDOW, EARLY_WINDOW = "Main: Jul 2021 - Dec 2025", "Early: Jan 2015 - Jun 2021"
EWMA = "EWMA (lambda = 0.94)"

# Models that need no tuning on the evaluation data
MODELS = {"OLS": LinearRegression(),
          "Ridge (CV penalty)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
          "Random forest (fixed settings)": RandomForestRegressor(n_estimators=300, min_samples_leaf=50,
                                                                  max_features=0.5, n_jobs=-1, random_state=0)}

# ---------------------------------------------------------------- data, as in the main pipeline
prices = load_fix_day_prices()
returns = build_daily_returns(prices)


def window_rows(sample):
    """(label, first evaluation row, end row) of the main and the early window, for a complete-day sample."""
    early_first = int(np.searchsorted(sample.Date.values, EARLY_START.to_datetime64()))
    early_end = int(np.searchsorted(sample.Date.values, DEV_END.to_datetime64(), side="right"))
    return [(MAIN_WINDOW, development_size(len(sample)), len(sample)), (EARLY_WINDOW, early_first, early_end)]


def evaluate_windows(sample, input_cols, question, extra_models=None):
    """R2_OOS, direction, majority share, and PT and DM tests (BH-adjusted within each window) for every model."""
    tables = []
    X, y = sample[input_cols].values, sample.y.values
    for window, first_row, end_row in window_rows(sample):
        actual = y[first_row:end_row]
        mean_forecast = historical_mean_forecast(y, first_row)[:end_row - first_row]
        forecasts = {name: walk_forward(model, X[:end_row], y[:end_row], first_row) for name, model in MODELS.items()}
        for name, (cols, model) in (extra_models or {}).items():
            forecasts[name] = walk_forward(model, sample[cols].values[:end_row], y[:end_row], first_row)
        rows = []
        for name, forecast in forecasts.items():
            dm_stat, dm_p = dm_test_on_loss((actual - forecast) ** 2 - (actual - mean_forecast) ** 2)
            rows.append(dict(Question=question, Window=window, Start=sample.Date.iloc[first_row].date(),
                             End=sample.Date.iloc[end_row - 1].date(), Days=len(actual), Model=name,
                             R2_OOS_pct=100 * (1 - np.sum((actual - forecast) ** 2)
                                               / np.sum((actual - mean_forecast) ** 2)),
                             Direction_pct=100 * np.mean((forecast > 0) == (actual > 0)),
                             Majority_pct=100 * max(np.mean(actual > 0), np.mean(actual <= 0)),
                             PT_p=pt_test(actual > 0, forecast > 0)[1], DM_vs_mean=dm_stat, DM_p=dm_p))
        table = pd.DataFrame(rows)
        table["PT_p_BH"], table["DM_p_BH"] = bh(table.PT_p), bh(table.DM_p)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- Question 3: same day
same_day = returns.dropna(subset=SAME_DAY_INPUTS + ["y"]).reset_index(drop=True)
q3_same_day = evaluate_windows(same_day, SAME_DAY_INPUTS, "Q3 same day",
                               {"OLS, dollar index and VIX only": (MARKET_INPUTS, LinearRegression())})

# ---------------------------------------------------------------- Question 1: next-day direction
next_day = returns.dropna(subset=NEXT_DAY_INPUTS + ["y"]).reset_index(drop=True)
q1_next_day = evaluate_windows(next_day, NEXT_DAY_INPUTS, "Q1 next day",
                               {"AR(2) on the rand's own past": (["rand_lag1", "rand_lag2"], LinearRegression())})

# the twelve simple rules of the paper (short names), scored on the same rows; True = "rand weakens"
rand = pd.Series(prices.usd_zar.values)
vol_5d, vol_66d = returns.y.rolling(5).std(), returns.y.rolling(66).std()
RULES = {"Repeat the last move": returns.y.shift(1) > 0,
         "Follow the last week": rand.shift(1) / rand.shift(6) > 1,
         "Follow the last month": rand.shift(1) / rand.shift(23) > 1,
         "Reverse the last move": returns.y.shift(1) < 0,
         "Reverse the last week": rand.shift(1) / rand.shift(6) < 1,
         "Above 50-day average": rand.shift(1) > rand.rolling(50).mean().shift(1),
         "VIX rose": returns.VIX.shift(2) > 0, "DXY rose": returns.DXY.shift(2) > 0,
         "Volatility rising": vol_5d.shift(1) > vol_66d.shift(1),
         "Platinum fell": returns.platinum.shift(2) < 0, "Gold fell": returns.Gold.shift(2) < 0,
         "Oil fell": returns.Brent_Oil.shift(2) < 0}
row_of_date = pd.Series(np.arange(len(returns)), index=returns.Date)
rule_tables = []
for window, first_row, end_row in window_rows(next_day):
    actual = next_day.y.values[first_row:end_row]
    rows_in_returns = row_of_date.loc[next_day.Date.iloc[first_row:end_row]].values
    rows = [dict(Window=window, Rule=name, Direction_pct=100 * np.mean(signal.values[rows_in_returns] == (actual > 0)),
                 PT_p=pt_test(actual > 0, signal.values[rows_in_returns])[1]) for name, signal in RULES.items()]
    table = pd.DataFrame(rows)
    table["PT_p_BH"] = bh(table.PT_p)
    rule_tables.append(table)
rules = pd.concat(rule_tables, ignore_index=True)

# ---------------------------------------------------------------- Question 2: next-day variance
rand_returns = returns[["Date", "y"]].dropna().reset_index(drop=True)
r, dates = rand_returns.y.values, rand_returns.Date.values
squared = pd.Series(r ** 2)
ewma = np.empty(len(r))
ewma[0] = r[:250].var()
for i in range(1, len(r)):
    ewma[i] = 0.94 * ewma[i - 1] + 0.06 * r[i] ** 2              # forecast of day i+1's variance
main_predictions = pd.read_csv(MAIN_OUTPUTS / "partD_predictions.csv", parse_dates=["Date"])
main_origins = np.searchsorted(dates, main_predictions.Date.values.astype("datetime64[ns]"))
variance_windows = [(MAIN_WINDOW, int(main_origins.min()), int(main_origins.max())),
                    (EARLY_WINDOW, int(np.searchsorted(dates, EARLY_START.to_datetime64())),
                     int(np.searchsorted(dates, DEV_END.to_datetime64(), side="right")) - 1)]
rows = []
for window, first_origin, last_origin in variance_windows:
    origin = np.arange(first_origin, last_origin + 1)
    target = r[origin + 1] ** 2
    forecasts = {"Historical mean": squared.expanding().mean().values[origin],
                 "Random walk on 22-day variance": squared.rolling(22).mean().values[origin], EWMA: ewma[origin]}
    for name, garch_spec in (("GARCH(1,1), normal", dict(p=1, q=1, dist="normal")),
                             ("GARCH(1,1), Student t", dict(p=1, q=1, dist="t")),
                             ("GJR-GARCH(1,1), Student t", dict(p=1, o=1, q=1, dist="t"))):
        forecast = np.empty(len(origin))
        for block_start in range(first_origin, last_origin + 1, REFIT_EVERY):
            block_end = min(block_start + REFIT_EVERY, last_origin + 1)
            estimated = arch_model(r[:block_start + 1], mean="Constant", vol="GARCH", **garch_spec).fit(disp="off")
            block_forecast = arch_model(r[:block_end + 1], mean="Constant", vol="GARCH", **garch_spec).fix(
                estimated.params).forecast(start=block_start, horizon=1, reindex=False).variance.values[:, 0]
            in_block = (origin >= block_start) & (origin < block_end)
            forecast[in_block] = block_forecast[origin[in_block] - block_start]
        forecasts[name] = forecast
    forecasts = pd.DataFrame(forecasts)
    forecasts.assign(Date=dates[origin], target=target).to_csv(
        OUT / f"W_variance_forecasts_{window[:4].lower()}.csv", index=False)
    losses = {"MSE": (forecasts.sub(target, axis=0)) ** 2,
              "QLIKE": np.log(forecasts).add(forecasts.rdiv(target, axis=0))}
    for loss_name, loss in losses.items():
        for model in forecasts.columns:
            dm_ewma, p_ewma = dm_test_on_loss(loss[model] - loss[EWMA]) if model != EWMA else (np.nan, np.nan)
            dm_mean, p_mean = (dm_test_on_loss(loss[model] - loss["Historical mean"]) if model != "Historical mean"
                               else (np.nan, np.nan))
            rows.append(dict(Window=window, Start=pd.Timestamp(dates[first_origin]).date(),
                             End=pd.Timestamp(dates[last_origin]).date(), Days=len(origin), Loss=loss_name,
                             Model=model, Mean_loss=loss[model].mean(),
                             vs_EWMA=(loss[model].mean() / loss[EWMA].mean() if loss_name == "MSE"     # ratio
                                      else loss[model].mean() - loss[EWMA].mean()),                     # difference
                             DM_vs_EWMA=dm_ewma, DM_vs_EWMA_p=p_ewma, DM_vs_mean=dm_mean, DM_vs_mean_p=p_mean))
variance = pd.DataFrame(rows)

# ---------------------------------------------------------------- save and report
pd.concat([q3_same_day, q1_next_day], ignore_index=True).to_csv(OUT / "W_second_window_returns.csv", index=False)
rules.to_csv(OUT / "W_second_window_rules.csv", index=False)
variance.to_csv(OUT / "W_second_window_variance.csv", index=False)

pd.set_option("display.width", 220)
RETURN_COLS = ["Window", "Start", "End", "Days", "Model", "R2_OOS_pct", "Direction_pct", "Majority_pct", "PT_p_BH",
               "DM_vs_mean", "DM_p_BH"]
for question, table in (("Q3 same day", q3_same_day), ("Q1 next day", q1_next_day)):
    print(f"\n=== {question}")
    print(table[RETURN_COLS].round(3).to_string(index=False))
best_rules = rules.sort_values("Direction_pct", ascending=False).groupby("Window").head(3)
print("\n=== Q1 simple rules (best per window)")
print(best_rules.round(3).to_string(index=False))
print("\n=== Q2 variance (MSE: ratio to EWMA; QLIKE: difference from EWMA)")
print(variance[["Window", "Days", "Loss", "Model", "vs_EWMA", "DM_vs_EWMA", "DM_vs_EWMA_p", "DM_vs_mean_p"]]
      .round(4).to_string(index=False))


def markdown(table, cols):
    return table[cols].round(3).to_markdown(index=False)


(OUT / "W_second_window_summary.md").write_text("\n".join([
    "# Earlier test window (paper Section 7.5, Table S7)",
    "Models developed on data before 2015 and evaluated 2 Jan 2015 - 2 Jul 2021, beside the main window "
    "(Jul 2021 - Dec 2025). Only models that need no tuning on the evaluation data are used.", "",
    "**Same day and next-day direction**", "",
    markdown(pd.concat([q3_same_day, q1_next_day]), ["Question", "Window", "Days", "Model", "R2_OOS_pct",
                                                     "Direction_pct", "Majority_pct", "PT_p_BH", "DM_p_BH"]), "",
    "**Best simple rules**", "", markdown(best_rules, ["Window", "Rule", "Direction_pct", "PT_p_BH"]), "",
    "**Next-day variance, QLIKE minus EWMA**", "",
    markdown(variance[variance.Loss == "QLIKE"], ["Window", "Days", "Model", "vs_EWMA", "DM_vs_EWMA_p",
                                                  "DM_vs_mean_p"]), ""]))
