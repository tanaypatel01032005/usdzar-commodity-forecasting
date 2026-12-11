"""
feature_engineering_test.py  —  Stage 3 of the pipeline: does a richer set of inputs help next-day direction?
=============================================================================================================
Uses the commodity list, train/test split, refit interval, seed and the PT, DM and BH tests from shared.py.
Normally run through run_pipeline.py; can also run alone:

    python feature_engineering_test.py          (about 1.5 minutes)

Question: the main pipeline (Question 1) uses simple lagged returns and finds no next-day direction skill.
Is that because the inputs were too simple? Here we add the usual engineered features (technical indicators,
momentum, volatility regimes, a South African export-price index) and fractionally differenced price levels,
and compare three input sets one day ahead.                                                    -> paper Table S5

Timing (no look-ahead)
  The decision is made right after the USD/ZAR noon fix on day t.
  Known then: USD/ZAR fixes up to t; commodity, DXY and VIX closes up to t-1 (day t closes come after noon).
  Target: r(t+1), the % log change of USD/ZAR from the day t fix to the day t+1 fix.

Input sets (all computed from information available at the decision time; same rows for all three)
  Basic            r(t), r(t-1), r(t-2); each commodity and DXY return at t-1; VIX change at t-1
  Engineered       Basic plus:
                   rand: 5- and 22-day momentum; 5- and 22-day volatility and their ratio; RSI(14);
                         MACD histogram / price; Bollinger %B(20); price / 50-day average - 1; 22-day z-score
                   commodities and DXY: return, 5- and 22-day momentum, 22-day volatility (ending at the t-1 close)
                   VIX: level, 1-day and 5-day change at t-1
                   export index: 0.615 x gold + 0.385 x platinum return (weights from the original project)
                   calendar: weekday of t; calendar days until the next fix
  Engineered + FD  Engineered plus fixed-width fractional differences (Lopez de Prado, 2018, ch. 5) of the log
                   price of the rand (at t) and of each commodity, the DXY and the VIX (at t-1). For each series
                   the order d is the smallest of 0.1, 0.2, ..., 1.0 whose differenced series passes the ADF test
                   at 5% on the development rows only. Weights stop below 1e-4 (at most 260 observations) and the
                   differences run over each series' own observed days, so no price is filled.

Validation
  First 80% of rows = development, last 20% = test (never used for tuning).
  Hyperparameters tuned once on development with TimeSeriesSplit(5, gap=1).
  Walk-forward test: refit every REFIT_EVERY fix days on all rows whose target is already KNOWN at that date.
  Benchmarks: historical mean (R2_OOS, Diebold-Mariano) and "always predict the majority direction".
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import balanced_accuracy_score
from statsmodels.tsa.stattools import adfuller
from xgboost import XGBRegressor

from shared import (COMMODITIES, QUICK, REFIT_EVERY, SEED, TRAIN_FRAC, bh, development_size, dm_test,
                    load_fix_day_prices, out_dir, pt_test)

warnings.simplefilter("default")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

OUT = out_dir("outputs_fe")
TABLES, FIGURES = OUT / "tables", OUT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

OTHER_MARKETS = COMMODITIES + ["DXY"]
HORIZON = 1                                   # one day ahead only
FD_WEIGHT_CUTOFF, FD_MAX_WINDOW = 1e-4, 260
FD_ORDER_GRID = np.round(np.arange(0.1, 1.01, 0.1), 1)
N_XGBOOST_TRIALS = 3 if QUICK else 20
RIDGE_PENALTIES = np.logspace(-1, 6, 29)

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK_LIGHT, GRID_COLOUR, AXIS_COLOUR = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ======================================================================
# DATA (fix-day calendar)
# ======================================================================
prices = load_fix_day_prices()[["Date", "usd_zar"] + OTHER_MARKETS + ["VIX"]].copy()
for col in ["usd_zar"] + OTHER_MARKETS + ["VIX"]:
    prices[col] = prices[col].where(prices[col] > 0)
rand_return = 100 * np.log(prices.usd_zar / prices.usd_zar.shift(1))
market_return = {c: 100 * np.log(prices[c] / prices[c].shift(1)) for c in OTHER_MARKETS}  # close t-1 -> close t


def rolling(x, window):
    """Rolling window that uses the days available in it (at least 70% of them). No values are filled."""
    return x.rolling(window, min_periods=int(np.ceil(0.7 * window)))


def rsi(price, n=14):
    """Relative strength index (Wilder smoothing)."""
    change = price.diff()
    gains = change.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    losses = (-change.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + gains / losses)


features = pd.DataFrame({"Date": prices.Date})
rand = prices.usd_zar
# --- rand (known at the day t fix)
features["zar_r_t"], features["zar_r_t1"], features["zar_r_t2"] = rand_return, rand_return.shift(1), rand_return.shift(2)
features["zar_mom5"], features["zar_mom22"] = rolling(rand_return, 5).sum(), rolling(rand_return, 22).sum()
features["zar_vol5"], features["zar_vol22"] = rolling(rand_return, 5).std(), rolling(rand_return, 22).std()
features["zar_vol_ratio"] = features.zar_vol5 / features.zar_vol22
features["zar_rsi14"] = rsi(rand)
macd = rand.ewm(span=12, adjust=False).mean() - rand.ewm(span=26, adjust=False).mean()
features["zar_macd_hist"] = 100 * (macd - macd.ewm(span=9, adjust=False).mean()) / rand
mean_20d, sd_20d = rand.rolling(20).mean(), rand.rolling(20).std()
features["zar_boll_pctb"] = (rand - (mean_20d - 2 * sd_20d)) / (4 * sd_20d)
features["zar_vs_ma50"] = 100 * (rand / rand.rolling(50).mean() - 1)
features["zar_zscore22"] = (rand - rand.rolling(22).mean()) / rand.rolling(22).std()
# --- other markets (closes up to t-1, so shifted by one fix day)
for col in OTHER_MARKETS:
    key = col.replace(" ", "_")
    features[f"{key}_r"] = market_return[col].shift(1)
    features[f"{key}_mom5"] = rolling(market_return[col], 5).sum().shift(1)
    features[f"{key}_mom22"] = rolling(market_return[col], 22).sum().shift(1)
    features[f"{key}_vol22"] = rolling(market_return[col], 22).std().shift(1)
features["vix_level"] = prices.VIX.shift(1)
features["vix_change"] = prices.VIX.diff().shift(1)
features["vix_change5"] = rolling(prices.VIX.diff(), 5).sum().shift(1)
export_index = 0.615 * market_return["Gold"] + 0.385 * market_return["platinum"]
features["zar_export_idx_r"] = export_index.shift(1)
features["zar_export_idx_mom5"] = rolling(export_index, 5).sum().shift(1)
# --- calendar (known in advance)
features["weekday"] = prices.Date.dt.weekday
features["days_to_next_fix"] = (prices.Date.shift(-1) - prices.Date).dt.days


# --- fractional differencing of log price levels (orders chosen on development rows only)
def fractional_weights(d):
    """Weights of (1 - L)^d, cut when they fall below FD_WEIGHT_CUTOFF or reach FD_MAX_WINDOW terms."""
    weights = [1.0]
    while len(weights) < FD_MAX_WINDOW:
        next_weight = -weights[-1] * (d - len(weights) + 1) / len(weights)
        if abs(next_weight) < FD_WEIGHT_CUTOFF:
            break
        weights.append(next_weight)
    return np.array(weights)


def fractional_difference(log_price, d):
    """Fixed-width fractional difference over the series' own observed days; missing on days without a price."""
    observed = log_price.dropna()
    weights = fractional_weights(d)
    values = np.convolve(observed.values, weights, mode="full")[:len(observed)]
    values[:len(weights) - 1] = np.nan                          # incomplete window
    return pd.Series(values, index=observed.index).reindex(log_price.index)


dev_end_row = development_size(len(prices))                      # development = first 80% of fix days
fd_orders, fd_columns = {}, []
for col, lag in [("usd_zar", 0)] + [(c, 1) for c in OTHER_MARKETS + ["VIX"]]:
    log_price = np.log(prices[col])
    chosen_order = 1.0
    for d in FD_ORDER_GRID:                                      # smallest order that makes the series stationary
        differenced = fractional_difference(log_price, d).iloc[:dev_end_row].dropna()
        if adfuller(differenced, autolag="AIC")[1] < 0.05:
            chosen_order = float(d)
            break
    name = f"{col.replace(' ', '_')}_ffd"
    features[name] = fractional_difference(log_price, chosen_order).shift(lag)      # other markets: t-1 close
    fd_orders[col] = chosen_order
    fd_columns.append(name)

BASIC = ["zar_r_t", "zar_r_t1", "zar_r_t2"] + [f"{c.replace(' ', '_')}_r" for c in OTHER_MARKETS] + ["vix_change"]
ENGINEERED = [c for c in features.columns if c != "Date" and c not in fd_columns]
ENGINEERED_FD = ENGINEERED + fd_columns
INPUT_SETS = {"Basic": BASIC, "Engineered": ENGINEERED, "Engineered + FD": ENGINEERED_FD}
print("Fractional-differencing orders (development period): " + ", ".join(f"{k} d={v}" for k, v in fd_orders.items()))


# ======================================================================
# MODELS
# ======================================================================
def tune(X, y):
    """Tune ridge (grid) and XGBoost (random search) once, on development rows only."""
    cv = TimeSeriesSplit(n_splits=5, gap=HORIZON)
    ridge = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": RIDGE_PENALTIES},
                         cv=cv, scoring="neg_mean_squared_error").fit(X, y)
    xgboost = RandomizedSearchCV(
        XGBRegressor(random_state=SEED, n_jobs=4, verbosity=0),
        {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.01, 0.1), "max_depth": randint(2, 5),
         "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(5, 50),
         "reg_lambda": loguniform(1, 100)},
        n_iter=N_XGBOOST_TRIALS, cv=cv, scoring="neg_mean_squared_error", random_state=SEED, n_jobs=1).fit(X, y)
    return ridge.best_estimator_, xgboost.best_estimator_, ridge.best_params_, xgboost.best_params_


def walk_forward_known(fit_and_predict, X, y, target_known_on, dates, n_train):
    """Refit every REFIT_EVERY rows on rows whose target is already known at that date, then predict the block."""
    forecasts = np.empty(len(y) - n_train)
    for block_start in range(n_train, len(y), REFIT_EVERY):
        block_end = min(block_start + REFIT_EVERY, len(y))
        usable = target_known_on <= dates[block_start]
        forecasts[block_start - n_train:block_end - n_train] = fit_and_predict(X[usable], y[usable],
                                                                              X[block_start:block_end])
    return forecasts


def fit_and_predict_with(estimator):
    return lambda X_train, y_train, X_test: clone(estimator).fit(X_train, y_train).predict(X_test)


def evaluate(model, input_set, actual, forecast, mean_forecast):
    """Direction accuracy, R2_OOS against the mean, and the PT and DM tests for one model."""
    actual_up, predicted_up = actual > 0, forecast > 0
    pt_stat, pt_p = pt_test(actual_up, predicted_up)
    dm_stat, dm_p = (dm_test(actual - forecast, actual - mean_forecast, horizon=HORIZON)
                     if model != "Majority direction" else (np.nan, np.nan))
    if model == "Historical mean":
        r2 = 0.0
    elif model == "Majority direction":       # a +1 / -1 rule has no size, so R2 is not defined
        r2 = np.nan
    else:
        r2 = 100 * (1 - np.sum((actual - forecast) ** 2) / np.sum((actual - mean_forecast) ** 2))
    return dict(Horizon_days=HORIZON, Sample="all test rows", Features=input_set, Model=model, N=len(actual),
                Direction_acc_pct=100 * np.mean(actual_up == predicted_up),
                Balanced_acc_pct=100 * balanced_accuracy_score(actual_up, predicted_up),
                Share_pred_up_pct=100 * predicted_up.mean(), R2_OOS_pct=r2,
                PT_stat=pt_stat, PT_p=pt_p, DM_stat_vs_mean=dm_stat, DM_p=dm_p)


# ======================================================================
# RUN
# ======================================================================
target = rand_return.shift(-1)                                        # r(t+1)
target_known_on = pd.Series(prices.Date.values).shift(-HORIZON)       # date the target becomes known
data = features.assign(y=target, known_end=target_known_on).dropna(
    subset=ENGINEERED_FD + ["y", "known_end"]).reset_index(drop=True)
dates, known_end, y = data.Date.values, data.known_end.values, data.y.values
n_train = development_size(len(data))
dev_rows_known = known_end[:n_train] <= dates[n_train]               # development rows with targets known in time
print(f"\nh={HORIZON}: {len(data):,} rows {pd.Timestamp(dates[0]).date()} → {pd.Timestamp(dates[-1]).date()} | "
      f"test starts {pd.Timestamp(dates[n_train]).date()} ({len(data) - n_train:,} rows)")   # read by the paper build
actual = y[n_train:]

mean_forecast = walk_forward_known(lambda X_tr, y_tr, X_te: np.full(len(X_te), y_tr.mean()),
                                   y[:, None], y, known_end, dates, n_train)
majority_forecast = walk_forward_known(
    lambda X_tr, y_tr, X_te: np.full(len(X_te), 1.0 if np.mean(y_tr > 0) >= 0.5 else -1.0),
    y[:, None], y, known_end, dates, n_train)
forecasts = {("Historical mean", "—"): mean_forecast, ("Majority direction", "—"): majority_forecast}

tuned_rows = []
for input_set, columns in INPUT_SETS.items():
    X = data[columns].values
    ridge, xgboost, ridge_params, xgb_params = tune(X[:n_train][dev_rows_known], y[:n_train][dev_rows_known])
    tuned_rows.append(dict(Horizon_days=HORIZON, Features=input_set, Ridge_alpha=float(ridge_params["ridge__alpha"]),
                           Ridge_at_max_shrinkage=bool(np.isclose(ridge_params["ridge__alpha"], RIDGE_PENALTIES[-1])),
                           XGBoost=str({k: (round(v, 4) if isinstance(v, float) else v) for k, v in xgb_params.items()})))
    forecasts[("Ridge", input_set)] = walk_forward_known(fit_and_predict_with(ridge), X, y, known_end, dates, n_train)
    forecasts[("XGBoost", input_set)] = walk_forward_known(fit_and_predict_with(xgboost), X, y, known_end, dates,
                                                           n_train)
    print(f"  {input_set:<10} tuned: Ridge alpha {ridge_params['ridge__alpha']:.3g} | XGBoost depth "
          f"{xgb_params['max_depth']}, trees {xgb_params['n_estimators']}")

results = pd.DataFrame([evaluate(model, input_set, actual, forecast, mean_forecast)
                        for (model, input_set), forecast in forecasts.items()])
for col in ("PT_p", "DM_p"):
    present = results[col].notna()
    results.loc[present, col + "_BH"] = bh(results.loc[present, col].values)
results.to_csv(TABLES / "FE1_results.csv", index=False)
tuned = pd.DataFrame(tuned_rows)
tuned.to_csv(TABLES / "FE2_tuned_hyperparameters.csv", index=False)
pd.Series(fd_orders, name="d").rename_axis("Series").to_csv(TABLES / "FE3_fractional_differencing_orders.csv")

# ======================================================================
# FIGURE: direction accuracy of each model and input set
# ======================================================================
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS_COLOUR, "axes.labelcolor": INK_LIGHT,
                     "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT,
                     "axes.spines.top": False, "axes.spines.right": False})
order = [(model, s) for s in INPUT_SETS for model in ("Ridge", "XGBoost")]
SET_COLOUR = {"Basic": BLUE, "Engineered": ORANGE, "Engineered + FD": AQUA}
by_model = results.set_index(["Model", "Features"])
majority = by_model.loc[("Majority direction", "—"), "Direction_acc_pct"]
values = [by_model.loc[k, "Direction_acc_pct"] for k in order]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.axhline(50, color=AXIS_COLOUR, linewidth=1, linestyle=(0, (4, 3)))
ax.axhline(majority, color=GREY, linewidth=1.5)
edge = blended_transform_factory(ax.transAxes, ax.transData)
ax.text(1.01, 50, "coin flip", transform=edge, fontsize=7.5, color=INK_LIGHT, va="center")
ax.text(1.01, majority, "always\nmajority", transform=edge, fontsize=7.5, color=INK_LIGHT, va="center")
ax.scatter(range(len(order)), values, s=70, color=[SET_COLOUR[s] for _, s in order], zorder=3, edgecolor="white",
           linewidth=2)
for i, v in enumerate(values):
    ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(len(order)), [f"{m}\n{s}" for m, s in order], fontsize=7.5)
ax.set_xlim(-0.5, len(order) - 0.5)
ax.set_ylim(min(min(values), 50) - 3, max(max(values), majority, 50) + 4)
ax.set_ylabel("Direction accuracy, test period (%)")
ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.6)
ax.set_axisbelow(True)
fig.suptitle("Engineered features do not add direction skill", x=0.01, y=0.98, ha="left", fontweight="bold",
             fontsize=11, color=INK)
fig.text(0.01, 0.905, "Walk-forward test, USD/ZAR up or down at the next fix | blue = basic, orange = engineered, "
         "green = engineered + fractional differences", fontsize=8, color=INK_LIGHT)
fig.tight_layout(rect=(0, 0, 0.95, 0.9))
fig.savefig(FIGURES / "FE_F1_direction_accuracy.png", dpi=300)
plt.close(fig)

# ======================================================================
# SUMMARY (facts only)
# ======================================================================
lines = ["# Feature engineering test — summary",
         f"*Rows: {len(data):,} (one-day horizon). Fractional-differencing orders: "
         + ", ".join(f"{k} {v}" for k, v in fd_orders.items()) + ".*",
         "*Generated by feature_engineering_test.py. Walk-forward test period = last 20% of rows. "
         "R2_OOS and DM are against the historical-mean forecast; DM < 0 means lower error than the mean.*", ""]
summary_cols = ["Horizon_days", "Sample", "Features", "Model", "N", "Direction_acc_pct", "Balanced_acc_pct",
                "R2_OOS_pct", "PT_p", "DM_stat_vs_mean", "DM_p"]
lines.append(results[summary_cols].round(3).to_markdown(index=False))
if tuned.Ridge_at_max_shrinkage.any():
    lines.append("\n- Ridge chose the largest penalty in its grid for: " + ", ".join(
        f"h={h} {s}" for h, s in zip(tuned[tuned.Ridge_at_max_shrinkage].Horizon_days,
                                    tuned[tuned.Ridge_at_max_shrinkage].Features))
        + " (coefficients shrunk to ~0, so the forecast is ~the historical mean).")
(OUT / "fe_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n" + "\n".join(lines))
print("\n[DONE]")
