"""
shared.py  —  Settings, data loading and statistical tests used by every stage of the pipeline
==============================================================================================
Every stage imports from this one module, so all stages use the same sample, the same train/test split,
the same walk-forward scheme and the same tests. Nothing here runs a model on import.

Contents
  Settings      QUICK, TRAIN_FRAC, REFIT_EVERY, HAC_LAGS, SEED, file paths
  Variables     COMMODITIES, MARKET_INPUTS, SAME_DAY_INPUTS, NEXT_DAY_INPUTS
  Data          load_fix_day_prices(), log_return(), build_daily_returns()
  Forecasting   walk_forward(), historical_mean_forecast(), r2_oos()
  Tests         pt_test() (Pesaran-Timmermann), dm_test() and dm_test_on_loss() (Diebold-Mariano),
                bh() (Benjamini-Hochberg adjustment)

Conventions
  * USD/ZAR is the New York Fed noon buying rate (12:00 New York time). A rise = a weaker rand.
  * Returns are daily % log changes: r_t = 100 * ln(P_t / P_{t-1}), on the calendar of rand fix days.
  * A return exists only when both days have a price; nothing is filled (listwise deletion later on).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.base import clone
from statsmodels.stats.multitest import multipletests

# ======================================================================
# SETTINGS
# ======================================================================
QUICK = os.environ.get("QUICK") == "1"        # QUICK=1: fast smoke test, writes to *_quick folders
TRAIN_FRAC = 0.80                            # first 80% of each sample = development period
REFIT_EVERY = 400 if QUICK else 126          # walk-forward re-estimation interval in fix days (about half a year)
HAC_LAGS = 5                                 # Newey-West lags for regression inference
SEED = 0                                     # one seed for every random component

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "processed" / "merged_raw_with_macro.csv"    # written by fix_data.py (Stage 0)

# ======================================================================
# VARIABLES
# ======================================================================
# Six commodities with daily exchange-traded prices for the whole 2000-2025 period
COMMODITIES = ["platinum", "Gold", "Silver", "US_Copper", "Brent_Oil", "WTI Crude Oil"]
# Global dollar and risk: dollar-index return, VIX change (points) and VIX level
MARKET_INPUTS = ["DXY", "VIX", "VIX_level"]
# Question 3 (same-day link): same-day returns of every input
SAME_DAY_INPUTS = COMMODITIES + MARKET_INPUTS
# Question 1 (next-day direction): other markets from day t-2 (their t-1 close comes after the t-1 fix)
# plus the rand's own last two changes and its five-day sum, all known at the day t-1 fix
RAND_OWN_PAST = ["rand_lag1", "rand_lag2", "rand_5d"]
NEXT_DAY_INPUTS = [c + "_t2" for c in SAME_DAY_INPUTS] + RAND_OWN_PAST

READABLE_NAME = {"platinum": "Platinum", "Gold": "Gold", "Silver": "Silver", "US_Copper": "Copper",
                 "Brent_Oil": "Brent oil", "WTI Crude Oil": "WTI oil", "DXY": "US dollar index (DXY)",
                 "VIX": "VIX change", "VIX_level": "VIX level"}


def out_dir(name):
    """Output folder for a stage; QUICK runs write to <name>_quick so they never overwrite full results."""
    return ROOT / (f"{name}_quick" if QUICK else name)


# ======================================================================
# DATA
# ======================================================================
def load_fix_day_prices(path=INPUT):
    """Read the price file, turn every column into numbers and keep only days on which the rand was fixed."""
    prices = pd.read_csv(path, parse_dates=["Date"])
    for col in prices.columns:
        if col != "Date":
            prices[col] = pd.to_numeric(prices[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return prices[prices["usd_zar"].notna()].sort_values("Date").reset_index(drop=True)


def log_return(price):
    """Daily % log return. Non-positive prices (WTI in April 2020) become missing, so their returns are missing."""
    price = price.where(price > 0)
    return (100 * np.log(price / price.shift(1))).replace([np.inf, -np.inf], np.nan)


def build_daily_returns(prices):
    """One row per fix day: the rand return (column 'y') and every input used in the study.

    Lags are taken on the full fix-day calendar BEFORE any row is dropped, so "t-2" always means two fix days
    earlier, even when later analyses delete incomplete days.
    """
    returns = pd.DataFrame({"Date": prices["Date"], "y": log_return(prices["usd_zar"])})
    for col in COMMODITIES + ["DXY"]:
        returns[col] = log_return(prices[col])
    returns["VIX"] = prices["VIX"].diff()                    # VIX enters as a change in points ...
    returns["VIX_level"] = prices["VIX"]                     # ... and as its level
    returns["rand_lag1"] = returns["y"].shift(1)
    returns["rand_lag2"] = returns["y"].shift(2)
    returns["rand_5d"] = returns["y"].rolling(5).sum().shift(1)
    for col in SAME_DAY_INPUTS:
        returns[col + "_t2"] = returns[col].shift(2)
    return returns


def development_size(n_rows):
    """Number of rows in the development period (the first TRAIN_FRAC of a sample)."""
    return int(TRAIN_FRAC * n_rows)


# ======================================================================
# FORECASTING HELPERS
# ======================================================================
def walk_forward(estimator, X, y, n_train, refit_every=REFIT_EVERY):
    """Expanding-window, rolling-origin forecasts for rows n_train onwards.

    Every `refit_every` rows the model is re-estimated on ALL rows before the block and then forecasts the block.
    Settings chosen earlier (hyperparameters) stay fixed; only the model parameters are re-estimated.
    """
    forecasts = np.empty(len(y) - n_train)
    for block_start in range(n_train, len(y), refit_every):
        block_end = min(block_start + refit_every, len(y))
        model = clone(estimator).fit(X[:block_start], y[:block_start])
        forecasts[block_start - n_train:block_end - n_train] = model.predict(X[block_start:block_end])
    return forecasts


def historical_mean_forecast(y, n_train):
    """Benchmark: the mean of all earlier values (expanding mean), for rows n_train onwards."""
    return pd.Series(y).expanding().mean().shift(1).values[n_train:]


def r2_oos(actual, forecast, benchmark):
    """Out-of-sample R2 (Campbell and Thompson, 2008): 1 - SSE(model) / SSE(benchmark). Above 0 = beats it."""
    return 1 - np.sum((actual - forecast) ** 2) / np.sum((actual - benchmark) ** 2)


# ======================================================================
# STATISTICAL TESTS
# ======================================================================
def pt_test(actual_up, predicted_up):
    """Pesaran-Timmermann (1992) test of directional skill. Returns (statistic, one-sided p-value).

    Not defined (returns NaN) when a forecast always predicts the same sign.
    """
    actual_up, predicted_up = np.asarray(actual_up, bool), np.asarray(predicted_up, bool)
    n = len(actual_up)
    p_actual, p_pred = actual_up.mean(), predicted_up.mean()
    hit_rate = np.mean(actual_up == predicted_up)
    hit_rate_if_independent = p_actual * p_pred + (1 - p_actual) * (1 - p_pred)
    var_hit = hit_rate_if_independent * (1 - hit_rate_if_independent) / n
    var_independent = ((2 * p_actual - 1) ** 2 * p_pred * (1 - p_pred) / n
                       + (2 * p_pred - 1) ** 2 * p_actual * (1 - p_actual) / n
                       + 4 * p_actual * p_pred * (1 - p_actual) * (1 - p_pred) / n ** 2)
    if p_pred in (0.0, 1.0) or var_hit - var_independent <= 0:
        return np.nan, np.nan
    stat = (hit_rate - hit_rate_if_independent) / np.sqrt(var_hit - var_independent)
    return float(stat), float(1 - norm.cdf(stat))


def dm_test_on_loss(loss_difference, horizon=1, bandwidth=None):
    """Diebold-Mariano (1995) test on a loss differential d_t = loss(model) - loss(benchmark).

    Newey-West variance with Bartlett weights; `bandwidth` defaults to floor(n^(1/3)). Harvey-Leybourne-Newbold
    (1997) small-sample correction, Student-t p-value. Negative statistic = the model has the LOWER loss.
    Returns (statistic, two-sided p-value).
    """
    d = np.asarray(loss_difference, float)
    n = len(d)
    if np.allclose(d, 0):
        return np.nan, np.nan
    if bandwidth is None:
        bandwidth = max(horizon - 1, int(np.floor(n ** (1 / 3))))
    centred = d - d.mean()
    variance = centred @ centred / n
    for lag in range(1, bandwidth + 1):
        variance += 2 * (1 - lag / (bandwidth + 1)) * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    hln_factor = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = d.mean() / np.sqrt(variance / n) * hln_factor
    return float(stat), float(2 * (1 - student_t.cdf(abs(stat), df=n - 1)))


def dm_test(errors_model, errors_benchmark, horizon=1):
    """Diebold-Mariano test with squared-error loss, from two vectors of forecast errors."""
    return dm_test_on_loss(np.asarray(errors_model) ** 2 - np.asarray(errors_benchmark) ** 2, horizon)


def bh(p_values):
    """Benjamini-Hochberg (1995) false-discovery-rate adjustment. Missing p-values stay missing."""
    p_values = np.asarray(p_values, float)
    adjusted = np.full_like(p_values, np.nan)
    present = ~np.isnan(p_values)
    if present.any():
        adjusted[present] = multipletests(p_values[present], method="fdr_bh")[1]
    return adjusted
