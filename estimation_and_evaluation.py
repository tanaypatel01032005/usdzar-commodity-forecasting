"""
estimation_and_evaluation.py  —  Stage 2 of the pipeline: the main analysis of USD/ZAR and commodity prices
================================================================================================
    python estimation_and_evaluation.py            full run (about 30-40 min on a laptop CPU)
    QUICK=1 python estimation_and_evaluation.py    smoke test (about 3 min, writes to outputs_v2_quick)

Input : data/processed/merged_raw_with_macro.csv  (usd_zar = New York Fed noon buying rate, FRED DEXSFUS)
Output: outputs_v2/  → tables (CSV), figures (PNG, 300 dpi), results_summary.md

THE THREE QUESTIONS (numbered as in the paper; "Part" = the block of this script and of the output file names)
------------------------------------------------------------------------------------------------------------
r_t = 100 · ln(P_t / P_{t-1}),  P = USD/ZAR noon fix.   r_t > 0  ⇔  the rand weakened.

Question 3 — Part B — SAME-DAY LINK (association, not prediction)                     paper Tables 7-9, Figure 4
      r_t = α + β·r_t^DXY + δ·ΔVIX_t + φ·VIX_t + Σ_j γ_j · r_{j,t} + ε_t
      Commodity, DXY and VIX changes run close-to-close; the rand change runs noon-to-noon. The windows overlap
      but part of each commodity return happens after the rand fix, so this measures how the returns move
      together; it does NOT claim the commodity moves were known at the fix.

Question 1 — Part C — NEXT-DAY DIRECTION under the information set F_{t-1}                        paper Table 5
      Decision at the noon fix of day t-1, target r_t. Inputs: the rand's own changes up to that fix
      (r_{t-1}, r_{t-2}, 5-day sum) and other markets' changes up to day t-2 (their day t-1 close comes after
      the noon fix and is excluded).

Question 2 — Part D — NEXT-DAY SIZE OF MOVE (log absolute return, a daily volatility proxy)   Table S6, Figure 3
      y_t = ln max( sqrt(252)·|r_{t+1}|, 1 )      (annualised %, floored at 1% so the log is defined)
      Inputs known at the fix of day t. "HAR-type" = the HAR structure (1-, 5-, 22-day components) applied to
      rolling volatility of daily returns; true HAR-RV needs intraday data, which is not used.
      The paper's main variance-scale comparison (Table 6) is computed in robustness.py from these forecasts.

VALIDATION
----------
* Split: first 80% of each sample = development period, last 20% = evaluation period.
* Hyperparameters are tuned once, on the development period only: TimeSeriesSplit(5) with scaling inside each
  fold (ML models); a fixed validation block = last 20% of the development period, scalers fitted on the block
  before it (Huber, rolling, Kalman, N-BEATS); AIC (SARIMAX).
* Walk-forward evaluation: every REFIT_EVERY rows each model is re-estimated on all earlier rows and forecasts
  the next block. Rolling OLS and the Kalman filter update daily by construction.
* SARIMAX forecasts one step ahead (forecast y_t, then observe it and update the state) with parameters frozen
  between re-estimations. A self-check perturbs a future value and confirms earlier forecasts do not change.
* Rand-only forecasters in Question 1 (AR, N-BEATS) use the full fix-day calendar; models with commodity
  inputs use complete days only, so their lags are "previous complete observation".
* The evaluation period is never used for any modelling choice.

STATISTICS
----------
R²_OOS (vs the expanding historical mean), RMSE, MAE, direction accuracy, balanced accuracy, MCC, ROC-AUC,
confusion matrices, Pesaran-Timmermann (directional skill), Diebold-Mariano (squared error, HAC variance with
bandwidth floor(n^(1/3)), HLN correction), Newey-West OLS with 95% intervals, group Wald tests, and
Benjamini-Hochberg adjusted p-values within each table. GARCH variance forecasts are mapped to the expected log
absolute return under normal innovations; GJR-GARCH is estimated on -r so that its asymmetry term captures
rand-weakening days.
"""

import itertools
import time
import warnings

warnings.simplefilter("default")                       # convergence and numerical warnings stay visible
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm, loguniform, randint, uniform
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_squared_error, balanced_accuracy_score, matthews_corrcoef, roc_auc_score,
                             confusion_matrix)
from sklearn.linear_model import LinearRegression, HuberRegressor, RidgeCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from arch import arch_model
import torch
import torch.nn as nn

from shared import (COMMODITIES, HAC_LAGS, NEXT_DAY_INPUTS, QUICK, READABLE_NAME, REFIT_EVERY, SAME_DAY_INPUTS,
                    SEED, TRAIN_FRAC, bh, build_daily_returns, dm_test, historical_mean_forecast,
                    load_fix_day_prices, out_dir, pt_test, walk_forward)

# ======================================================================
# CONFIGURATION (settings shared by all stages are in shared.py)
# ======================================================================
REFIT_NBEATS = 800 if QUICK else 252       # N-BEATS re-estimation interval (about one year; it is slow)
N_SEARCH_TRIALS = 2 if QUICK else 15       # random-search trials per ML model
NBEATS_EPOCHS = 3 if QUICK else 150
NBEATS_SEEDS = (0,) if QUICK else (0, 1)   # N-BEATS forecasts are averaged over these seeds
NBEATS_LOOKBACK = 30                       # N-BEATS input window (observations)
VOL_FLOOR = 1.0                            # annualised %, floor for the absolute-return target
BENCHMARK = "Benchmark: historical mean"

# Commodity groups for the joint (Wald) tests of Table 8
GROUPS = {"Precious metals": ["Gold", "Silver"],
          "Platinum-group metals": ["platinum"],
          "Base metals and ores": ["US_Copper"],
          "Energy": ["Brent_Oil", "WTI Crude Oil"],
          "Global dollar and risk": ["DXY", "VIX", "VIX_level"]}

OUT = out_dir("outputs_v2")
FIGURES = OUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# colours (consistent across all stages)
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
GREY, INK, INK_LIGHT, GRID_COLOUR, AXIS_COLOUR = "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMILY_COLOUR = {"Econometric": BLUE, "Machine learning": ORANGE, "Neural / time-series": AQUA,
                 "Ensemble": YELLOW, "Benchmark": GREY}

START_TIME = time.time()


def log(*args, **kwargs):
    """Print immediately (so progress shows up in the log while the stage runs)."""
    print(*args, **kwargs, flush=True)


def rule(char="=", width=110):
    log(char * width)


def elapsed():
    return f"[{time.time() - START_TIME:5.0f}s]"


def split_sizes(n_rows):
    """(rows in the development period, rows in its fitting block): the last 20% of development = validation."""
    n_train = int(TRAIN_FRAC * n_rows)
    return n_train, int(0.8 * n_train)


# ======================================================================
# FORECAST RECORDER: collects each model's evaluation-period forecasts
# ======================================================================
class ForecastRecorder:
    """Stores forecasts, model families and settings by model name, in the order the models were run."""

    def __init__(self):
        self.forecasts, self.families, self.settings = {}, {}, {}

    def add(self, name, family, forecast, settings=""):
        self.forecasts[name] = np.asarray(forecast, float)
        self.families[name], self.settings[name] = family, str(settings)
        log(f"  {elapsed()} {name:<44} done")


# ======================================================================
# MODEL TOOLKIT
# ======================================================================
TIME_SERIES_CV = TimeSeriesSplit(n_splits=5)

FOREST_SPACE = {"n_estimators": randint(200, 600), "max_depth": [None, 4, 6, 8, 12],
                "min_samples_leaf": randint(5, 60), "max_features": [0.3, 0.5, 0.7, 1.0]}
XGBOOST_SPACE = {"n_estimators": randint(150, 800), "learning_rate": loguniform(0.01, 0.15),
                 "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                 "min_child_weight": randint(1, 20), "reg_lambda": loguniform(0.1, 20)}
LIGHTGBM_SPACE = {"n_estimators": randint(150, 800), "learning_rate": loguniform(0.01, 0.15),
                  "num_leaves": randint(4, 32), "min_child_samples": randint(10, 80),
                  "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                  "reg_lambda": loguniform(0.1, 20)}
MLP_SPACE = {"mlpregressor__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16)],
             "mlpregressor__alpha": loguniform(1e-4, 1.0),
             "mlpregressor__learning_rate_init": loguniform(3e-4, 3e-3)}


def tune_random_search(estimator, search_space, X, y, n_train):
    """Random search with time-series cross-validation on the development period only.
    Returns the best estimator and its settings (rounded, for the settings table)."""
    search = RandomizedSearchCV(estimator, search_space, n_iter=N_SEARCH_TRIALS, cv=TIME_SERIES_CV,
                                scoring="neg_mean_squared_error", random_state=SEED,
                                n_jobs=-1).fit(X[:n_train], y[:n_train])
    best_settings = {k.split("__")[-1]: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                     for k, v in search.best_params_.items()}
    return search.best_estimator_, best_settings


def add_ml_models(X, y, n_train, recorder, with_mlp=True):
    """Ridge, elastic net, random forest, XGBoost, LightGBM (+ optional MLP): tuned once, then walk-forward.
    Returns the names of the models added (the ensemble averages them)."""
    names = []
    # Ridge: penalty chosen by cross-validation, then held fixed
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 40), cv=TIME_SERIES_CV))
    alpha = ridge.fit(X[:n_train], y[:n_train])[-1].alpha_
    recorder.add("Ridge", "Machine learning",
                 walk_forward(make_pipeline(StandardScaler(), RidgeCV(alphas=[alpha])), X, y, n_train),
                 f"alpha={alpha:.3g}")
    names.append("Ridge")
    # Elastic net: penalty and L1 share chosen by cross-validation, then held fixed
    enet = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=TIME_SERIES_CV,
                                                        random_state=SEED, max_iter=20000)).fit(X[:n_train], y[:n_train])
    alpha, l1_ratio = enet[-1].alpha_, enet[-1].l1_ratio_
    fixed_enet = make_pipeline(StandardScaler(), ElasticNetCV(alphas=[alpha], l1_ratio=[l1_ratio], cv=TIME_SERIES_CV,
                                                              max_iter=20000))
    recorder.add("Elastic Net", "Machine learning", walk_forward(fixed_enet, X, y, n_train),
                 f"alpha={alpha:.3g}, l1_ratio={l1_ratio}")
    names.append("Elastic Net")
    # Tree ensembles: random search
    for name, estimator, space in (
            ("Random Forest", RandomForestRegressor(random_state=SEED, n_jobs=1), FOREST_SPACE),
            ("XGBoost", XGBRegressor(random_state=SEED, n_jobs=1, verbosity=0), XGBOOST_SPACE),
            ("LightGBM", LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1), LIGHTGBM_SPACE)):
        best, settings = tune_random_search(estimator, space, X, y, n_train)
        recorder.add(name, "Machine learning", walk_forward(best, X, y, n_train), settings)
        names.append(name)
    if with_mlp:
        mlp = make_pipeline(StandardScaler(), MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEED))
        best, settings = tune_random_search(mlp, MLP_SPACE, X, y, n_train)
        recorder.add("MLP neural network", "Neural / time-series", walk_forward(best, X, y, n_train), settings)
        names.append("MLP neural network")
    return names


def add_huber(X, y, n_train, n_fit, recorder):
    """Huber robust regression; its epsilon is chosen on the validation block (rows n_fit..n_train)."""
    def huber_pipeline(epsilon):
        return make_pipeline(StandardScaler(), HuberRegressor(epsilon=epsilon, alpha=1e-4, max_iter=2000))

    def validation_mse(epsilon):          # scaler inside the pipeline, so fitted on the fit block only
        model = huber_pipeline(epsilon).fit(X[:n_fit], y[:n_fit])
        return mean_squared_error(y[n_fit:n_train], model.predict(X[n_fit:n_train]))

    best_epsilon = min((1.1, 1.35, 1.75, 2.5), key=validation_mse)
    recorder.add("Huber robust regression", "Econometric", walk_forward(huber_pipeline(best_epsilon), X, y, n_train),
                 f"epsilon={best_epsilon}")


def add_rolling_regression(X, y, n_train, n_fit, recorder):
    """OLS re-estimated every day on the last W days; W is chosen on the validation block."""
    def rolling_forecasts(first_row, end_row, window):
        forecasts = np.empty(end_row - first_row)
        for k, t in enumerate(range(first_row, end_row)):
            start = max(0, t - window)
            design = np.column_stack([np.ones(t - start), X[start:t]])
            beta = np.linalg.lstsq(design, y[start:t], rcond=None)[0]
            forecasts[k] = beta[0] + X[t] @ beta[1:]
        return forecasts

    best_window = min((250, 500, 750, 1000),
                      key=lambda w: mean_squared_error(y[n_fit:n_train], rolling_forecasts(n_fit, n_train, w)))
    recorder.add("Rolling-window regression", "Econometric", rolling_forecasts(n_train, len(y), best_window),
                 f"window={best_window}, re-estimated daily")


def add_kalman(X, y, n_train, n_fit, recorder):
    """Regression whose coefficients follow a random walk (Kalman filter), updated daily.
    The drift variance q is chosen on the validation block."""
    def kalman_forecasts(Z, n_rows, q):
        n_start = min(500, n_fit // 2)                          # OLS on the first rows gives the starting values
        start_design = np.column_stack([np.ones(n_start), Z[:n_start]])
        beta = np.linalg.lstsq(start_design, y[:n_start], rcond=None)[0]
        noise_var = float(np.var(y[:n_start] - start_design @ beta))
        n_coef = Z.shape[1] + 1
        state_cov, drift_cov, forecasts = np.eye(n_coef), np.eye(n_coef) * q, np.empty(n_rows)
        for t in range(n_rows):
            x = np.concatenate([[1.0], Z[t]])
            state_cov = state_cov + drift_cov
            forecasts[t] = x @ beta                              # forecast made before seeing y_t
            gain = state_cov @ x / (x @ state_cov @ x + noise_var)
            beta = beta + gain * (y[t] - forecasts[t])
            state_cov = state_cov - np.outer(gain, x) @ state_cov
        return forecasts

    Z_tuning = StandardScaler().fit(X[:n_fit]).transform(X)     # tuning: scaler from the fit block only
    best_q = min((1e-7, 1e-6, 1e-5, 1e-4, 1e-3),
                 key=lambda q: mean_squared_error(y[n_fit:n_train], kalman_forecasts(Z_tuning, n_train, q)[n_fit:n_train]))
    Z_eval = StandardScaler().fit(X[:n_train]).transform(X)     # evaluation: scaler from the development period
    recorder.add("Kalman time-varying regression", "Econometric", kalman_forecasts(Z_eval, len(y), best_q)[n_train:],
                 f"q={best_q:g}, updated daily")


# ---------------------------------------------------------------- SARIMAX
SARIMAX_ORDERS = {}             # model name -> (order, seasonal order); used by the leakage self-check


def sarimax_one_step(y, exog, first_row, end_row, order, seasonal, params):
    """True one-step-ahead forecasts for rows first_row..end_row-1, parameters frozen at `params`.
    At each t: forecast y[t] before observing it, then observe y[t] and update the Kalman state (refit=False)."""
    result = SARIMAX(y[:first_row], exog=None if exog is None else exog[:first_row], order=order,
                     seasonal_order=seasonal, trend="c").filter(params)
    forecasts = np.empty(end_row - first_row)
    for t in range(first_row, end_row):
        exog_t = None if exog is None else exog[t:t + 1]
        forecasts[t - first_row] = float(np.asarray(result.get_forecast(steps=1, exog=exog_t).predicted_mean)[0])
        result = result.append(endog=np.asarray([y[t]]), exog=exog_t, refit=False)        # then observe y[t]
    return forecasts


def sarimax_one_step_closed_form(y, exog, first_row, end_row, order, seasonal, params):
    """Same forecasts from a single filter pass; used only by the self-check to confirm both versions agree."""
    model = SARIMAX(y[:end_row], exog=None if exog is None else exog[:end_row], order=order,
                    seasonal_order=seasonal, trend="c")
    return np.asarray(model.filter(params).get_prediction(start=first_row, end=end_row - 1,
                                                          dynamic=False).predicted_mean)


def add_sarimax(y, exog, n_train, recorder, name):
    """ARMA order chosen by AIC on the development period; walk-forward one-step forecasts."""
    scaled_exog = None if exog is None else StandardScaler().fit(exog[:n_train]).transform(exog)
    candidates = []
    orders = [(1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 0), (2, 0, 2)] + ([(0, 0, 0)] if exog is not None else [])
    for order, seasonal in itertools.product(orders, [(0, 0, 0, 0)]):     # no seasonal term: spacing is irregular
        if QUICK and len(candidates) >= 2:
            break
        try:
            fit = SARIMAX(y[:n_train], exog=None if scaled_exog is None else scaled_exog[:n_train], order=order,
                          seasonal_order=seasonal, trend="c").fit(disp=False, maxiter=200)
            candidates.append((fit.aic, order, seasonal))
        except Exception:                                       # some orders fail to converge: skip them
            pass
    _, order, seasonal = min(candidates)
    forecasts = np.empty(len(y) - n_train)
    for block_start in range(n_train, len(y), REFIT_EVERY):
        block_end = min(block_start + REFIT_EVERY, len(y))
        fit = SARIMAX(y[:block_start], exog=None if scaled_exog is None else scaled_exog[:block_start], order=order,
                      seasonal_order=seasonal, trend="c").fit(disp=False, maxiter=200)
        forecasts[block_start - n_train:block_end - n_train] = sarimax_one_step(
            y, scaled_exog, block_start, block_end, order, seasonal, fit.params)
    SARIMAX_ORDERS[name] = (order, seasonal)
    recorder.add(name, "Neural / time-series", forecasts, f"order={order}, seasonal={seasonal} (AIC on development "
                 "period); one-step-ahead, parameters re-estimated every block")


# ---------------------------------------------------------------- N-BEATS
class NBeatsBlock(nn.Module):
    """One N-BEATS block: four dense layers, then a backcast (the part of the input it explains) and a forecast."""

    def __init__(self, n_inputs, lookback, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.backcast, self.forecast = nn.Linear(width, lookback), nn.Linear(width, 1)

    def forward(self, x):
        hidden = self.layers(x)
        return self.backcast(hidden), self.forecast(hidden).squeeze(-1)


class NBeats(nn.Module):
    """N-BEATS (Oreshkin et al., 2020); exogenous inputs appended to each block = N-BEATSx (Olivares et al., 2023)."""

    def __init__(self, n_exog, n_blocks, width):
        super().__init__()
        self.blocks = nn.ModuleList(NBeatsBlock(NBEATS_LOOKBACK + n_exog, NBEATS_LOOKBACK, width)
                                    for _ in range(n_blocks))

    def forward(self, past, exog):
        residual, forecast = past, 0.0
        for block in self.blocks:
            backcast, block_forecast = block(torch.cat([residual, exog], 1) if exog.shape[1] else residual)
            residual, forecast = residual - backcast, forecast + block_forecast
        return forecast


def add_nbeats(y, exog, n_train, n_fit, recorder, name):
    """N-BEATS (rand only) or N-BEATSx (with exogenous inputs). Configuration chosen on the validation block;
    re-trained every REFIT_NBEATS rows with early stopping on the last 15% of the available data."""
    def to_tensors(rows, scale, exog_scaler):
        past = np.stack([y[t - NBEATS_LOOKBACK:t] for t in rows]) / scale
        exog_values = np.zeros((len(rows), 0)) if exog is None else exog_scaler.transform(exog[rows])
        return (torch.tensor(past, dtype=torch.float32), torch.tensor(exog_values, dtype=torch.float32),
                torch.tensor(y[rows] / scale, dtype=torch.float32))

    def train(config, seed, fit_rows, val_rows):
        scale = float(np.std(y[fit_rows]))
        exog_scaler = None if exog is None else StandardScaler().fit(exog[fit_rows])     # training rows only
        past_fit, exog_fit, y_fit = to_tensors(fit_rows, scale, exog_scaler)
        past_val, exog_val, y_val = to_tensors(val_rows, scale, exog_scaler)
        torch.manual_seed(seed)
        model = NBeats(exog_fit.shape[1], config["blocks"], config["width"])
        optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["wd"])
        batch_order = torch.Generator().manual_seed(seed)
        best_loss, best_state, epochs_without_gain = np.inf, None, 0
        for _ in range(NBEATS_EPOCHS):
            model.train()
            permutation = torch.randperm(len(y_fit), generator=batch_order)
            for i in range(0, len(permutation), 128):
                batch = permutation[i:i + 128]
                optimiser.zero_grad()
                loss = nn.functional.mse_loss(model(past_fit[batch], exog_fit[batch]), y_fit[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            model.eval()
            with torch.no_grad():
                val_loss = nn.functional.mse_loss(model(past_val, exog_val), y_val).item()
            if val_loss < best_loss - 1e-6:
                best_loss, best_state, epochs_without_gain = val_loss, {k: t.clone() for k, t in
                                                                        model.state_dict().items()}, 0
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= 12:                   # early stopping
                    break
        model.load_state_dict(best_state)
        return model, best_loss, scale, exog_scaler

    grid = [dict(blocks=b, width=w, lr=lr, wd=wd) for b in (2, 4) for w in (64, 256) for lr in (1e-3, 3e-4)
            for wd in (1e-4, 1e-2)]
    if QUICK:
        grid = grid[:1]
    fit_rows, val_rows = np.arange(NBEATS_LOOKBACK, n_fit), np.arange(n_fit, n_train)
    best_config = grid[int(np.argmin([train(c, 0, fit_rows, val_rows)[1] for c in grid]))]
    forecasts = np.empty(len(y) - n_train)
    for block_start in range(n_train, len(y), REFIT_NBEATS):
        block_end = min(block_start + REFIT_NBEATS, len(y))
        early_stop_start = int(NBEATS_LOOKBACK + 0.85 * (block_start - NBEATS_LOOKBACK))
        seed_forecasts = []
        for seed in NBEATS_SEEDS:
            model, _, scale, exog_scaler = train(best_config, seed, np.arange(NBEATS_LOOKBACK, early_stop_start),
                                                 np.arange(early_stop_start, block_start))
            past, exog_block, _ = to_tensors(np.arange(block_start, block_end), scale, exog_scaler)
            with torch.no_grad():
                seed_forecasts.append(model(past, exog_block).numpy() * scale)
        forecasts[block_start - n_train:block_end - n_train] = np.mean(seed_forecasts, axis=0)
    recorder.add(name, "Neural / time-series", forecasts,
                 f"{best_config}, look-back {NBEATS_LOOKBACK}, re-fitted every {REFIT_NBEATS}")


# ======================================================================
# EVALUATION OF RETURN FORECASTS (Questions 1 and 3)
# ======================================================================
def evaluate_return_forecasts(recorder, actual):
    """One row per model: R2_OOS, errors, direction measures, PT and DM tests (BH-adjusted), plus confusion counts."""
    benchmark_errors = actual - recorder.forecasts[BENCHMARK]
    actual_up = actual > 0                                      # True = the rand weakened
    rows, confusion_rows = [], []
    for name, forecast in recorder.forecasts.items():
        errors = actual - forecast
        predicted_up = forecast > 0
        auc = roc_auc_score(actual_up, forecast) if np.std(forecast) > 0 else np.nan
        pt_stat, pt_p = pt_test(actual_up, predicted_up)
        dm_stat, dm_p = (np.nan, np.nan) if name == BENCHMARK else dm_test(errors, benchmark_errors)
        tn, fp, fn, tp = confusion_matrix(actual_up, predicted_up, labels=[False, True]).ravel()
        rows.append(dict(Model=name, Family=recorder.families[name],
                         R2_OOS=1 - (errors @ errors) / (benchmark_errors @ benchmark_errors),
                         RMSE=float(np.sqrt(np.mean(errors ** 2))), MAE=float(np.mean(np.abs(errors))),
                         Direction_pct=100 * np.mean(predicted_up == actual_up),
                         Balanced_acc=balanced_accuracy_score(actual_up, predicted_up),
                         MCC=matthews_corrcoef(actual_up, predicted_up) if 0 < predicted_up.mean() < 1 else 0.0,
                         AUC=auc, PT_stat=pt_stat, PT_p=pt_p, DM_stat_vs_mean=dm_stat, DM_p=dm_p,
                         Settings=recorder.settings.get(name, "")))
        confusion_rows.append(dict(Model=name, TN_called_stronger_was_stronger=tn, FP_called_weaker_was_stronger=fp,
                                   FN_called_stronger_was_weaker=fn, TP_called_weaker_was_weaker=tp))
    table = pd.DataFrame(rows)
    table["PT_p_BH"], table["DM_p_BH"] = bh(table.PT_p), bh(table.DM_p)
    return table.sort_values("R2_OOS", ascending=False).reset_index(drop=True), pd.DataFrame(confusion_rows)


def hac_regression_with_groups(sample, input_cols, label):
    """Full-sample OLS with Newey-West errors (Table 8): the effect of a one-standard-deviation move in each input,
    with 95% intervals, BH-adjusted p-values, and joint Wald tests for each commodity group."""
    model = sm.OLS(sample["y"], sm.add_constant(sample[input_cols])).fit(cov_type="HAC",
                                                                         cov_kwds={"maxlags": HAC_LAGS})
    input_sd = sample[input_cols].std()
    conf_int = model.conf_int()
    coefs = pd.DataFrame({"Input": [READABLE_NAME[c] for c in input_cols],
                          "Coefficient": model.params[input_cols].values, "HAC_SE": model.bse[input_cols].values,
                          "p_value": model.pvalues[input_cols].values,
                          "Effect_of_1sd_move_pct": (model.params[input_cols] * input_sd).values,
                          "CI95_low_pct": (conf_int.loc[input_cols, 0] * input_sd).values,
                          "CI95_high_pct": (conf_int.loc[input_cols, 1] * input_sd).values})
    coefs["p_value_BH"] = bh(coefs.p_value)
    coefs = coefs.sort_values("Effect_of_1sd_move_pct", key=np.abs, ascending=False).reset_index(drop=True)
    group_rows = []
    for group, members in GROUPS.items():
        present = [c for c in members if c in input_cols]
        if not present:
            continue
        restriction = np.zeros((len(present), len(model.params)))
        for i, col in enumerate(present):
            restriction[i, list(model.params.index).index(col)] = 1
        wald = model.wald_test(restriction, scalar=True)
        group_rows.append(dict(Group=group, Members=", ".join(READABLE_NAME[c] for c in present),
                               Wald_stat=float(wald.statistic), p_value=float(wald.pvalue)))
    groups = pd.DataFrame(group_rows)
    groups["p_value_BH"] = bh(groups.p_value)
    log(f"  {elapsed()} HAC OLS ({label}): in-sample R2 {model.rsquared:.3f}, n={int(model.nobs)}")
    return coefs, groups


# ======================================================================
# QUESTION 3 (PART B) — SAME-DAY LINK
# ======================================================================
def run_same_day_question(returns):
    """All models on same-day inputs; walk-forward evaluation; Newey-West regression with group tests."""
    print(); rule()
    log("  QUESTION 3 (PART B) — SAME-DAY LINK  [2000+, six commodities, dollar index and VIX]")
    rule()
    sample = returns.dropna(subset=SAME_DAY_INPUTS + ["y"]).reset_index(drop=True)
    n_rows = len(sample)
    n_train, n_fit = split_sizes(n_rows)
    X, y = sample[SAME_DAY_INPUTS].values, sample["y"].values
    log(f"  {n_rows:,} complete days | development {sample.Date.iloc[0].date()} → {sample.Date.iloc[n_train-1].date()} | "
        f"evaluation {sample.Date.iloc[n_train].date()} → {sample.Date.iloc[-1].date()} ({n_rows - n_train} days)")
    recorder = ForecastRecorder()
    recorder.add(BENCHMARK, "Benchmark", historical_mean_forecast(y, n_train))
    recorder.add("OLS", "Econometric", walk_forward(LinearRegression(), X, y, n_train))
    add_huber(X, y, n_train, n_fit, recorder)
    add_rolling_regression(X, y, n_train, n_fit, recorder)
    add_kalman(X, y, n_train, n_fit, recorder)
    ml_names = add_ml_models(X, y, n_train, recorder, with_mlp=True)
    add_sarimax(y, X, n_train, recorder, "SARIMAX (ARMA errors + same-day inputs)")
    add_nbeats(y, X, n_train, n_fit, recorder, "N-BEATSx (+ same-day inputs)")
    recorder.add("Ensemble (average of ML models)", "Ensemble",
                 np.mean([recorder.forecasts[k] for k in ml_names], axis=0), f"{len(ml_names)} models, equal weight")
    table, confusion = evaluate_return_forecasts(recorder, y[n_train:])
    coefs, groups = hac_regression_with_groups(sample, SAME_DAY_INPUTS, "same-day sample")
    return dict(sample=sample, n_train=n_train, recorder=recorder, table=table, confusion=confusion,
                coefs=coefs, groups=groups)


def same_day_subsamples(same_day):
    """(1) In-sample fits by VIX regime and era (descriptive). (2) Out-of-sample R2 and direction by regime and year
    (Table 9) for OLS and the ML ensemble, from the walk-forward forecasts."""
    sample = same_day["sample"]
    rows = []
    regimes = [("Regime", "Calm (VIX < 20)", sample.VIX_level < 20),
               ("Regime", "Normal (VIX 20-30)", sample.VIX_level.between(20, 30)),
               ("Regime", "Nervous (VIX > 30)", sample.VIX_level > 30)]
    eras = [("Era", f"{first}-{last}", (sample.Date.dt.year >= first) & (sample.Date.dt.year <= last))
            for first, last in ((2000, 2007), (2008, 2012), (2013, 2019), (2020, 2025))]
    for kind, label, mask in regimes + eras:
        if mask.sum() < 100:
            continue
        fit = sm.OLS(sample.loc[mask, "y"], sm.add_constant(sample.loc[mask, SAME_DAY_INPUTS])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
        rows.append(dict(Type=kind, Subsample=label, Days=int(mask.sum()), In_sample_R2=fit.rsquared,
                         Avg_abs_daily_move_pct=float(sample.loc[mask, "y"].abs().mean()),
                         DXY_coefficient=fit.params["DXY"], DXY_HAC_p=fit.pvalues["DXY"]))
    in_sample = pd.DataFrame(rows)

    test = sample.iloc[same_day["n_train"]:].reset_index(drop=True)
    actual = test["y"].values
    benchmark = same_day["recorder"].forecasts[BENCHMARK]
    rows = []
    splits = (("VIX regime", [("Calm (VIX < 20)", test.VIX_level < 20),
                              ("Normal (VIX 20-30)", test.VIX_level.between(20, 30)),
                              ("Nervous (VIX > 30)", test.VIX_level > 30)]),
              ("Year", [(str(year), test.Date.dt.year == year) for year in sorted(test.Date.dt.year.unique())]))
    for kind, subsets in splits:
        for label, mask in subsets:
            mask = mask.values
            if mask.sum() < 30:
                continue
            for model in ("OLS", "Ensemble (average of ML models)"):
                forecast = same_day["recorder"].forecasts[model]
                errors, benchmark_errors = actual[mask] - forecast[mask], actual[mask] - benchmark[mask]
                rows.append(dict(Split=kind, Subsample=label, Model=model, Days=int(mask.sum()),
                                 R2_OOS=1 - (errors @ errors) / (benchmark_errors @ benchmark_errors),
                                 Direction_pct=100 * np.mean((forecast[mask] > 0) == (actual[mask] > 0))))
    return in_sample, pd.DataFrame(rows)


# ======================================================================
# QUESTION 1 (PART C) — NEXT-DAY DIRECTION under F_{t-1}
# ======================================================================
def run_next_day_question(returns, prices):
    """Models on information known at the day t-1 fix, the SARIMAX leakage self-check and twelve simple rules."""
    print(); rule()
    log("  QUESTION 1 (PART C) — NEXT-DAY DIRECTION under F_{t-1} (rand to the t-1 fix, other markets to the t-2 close)")
    rule()
    sample = returns.dropna(subset=NEXT_DAY_INPUTS + ["y"]).reset_index(drop=True)
    n_rows = len(sample)
    n_train, _ = split_sizes(n_rows)
    X, y = sample[NEXT_DAY_INPUTS].values, sample["y"].values
    log(f"  {n_rows:,} complete days | evaluation {sample.Date.iloc[n_train].date()} → {sample.Date.iloc[-1].date()} "
        f"({n_rows - n_train} days)")
    recorder = ForecastRecorder()
    recorder.add(BENCHMARK, "Benchmark", historical_mean_forecast(y, n_train))
    recorder.add("Benchmark: zero return", "Benchmark", np.zeros(n_rows - n_train))
    recorder.add("Benchmark: momentum (repeat last move)", "Benchmark", sample["rand_lag1"].values[n_train:])

    # Rand-only models need no commodity data, so they run on the FULL fix-day calendar (lag 1 = previous fix day).
    # They are developed on dates before the evaluation period and scored on exactly the same evaluation dates.
    y_full, dates_full = returns["y"].values[1:], returns["Date"].values[1:]
    n_train_full = int(np.searchsorted(dates_full, sample.Date.iloc[n_train].to_datetime64()))
    on_eval_dates = np.isin(dates_full[n_train_full:], sample.Date.iloc[n_train:].values)
    assert on_eval_dates.sum() == n_rows - n_train

    class FullCalendarRecorder:
        """Keeps only the forecasts for the evaluation dates of the complete-day sample."""

        @staticmethod
        def add(name, family, forecast, settings=""):
            recorder.add(name, family, np.asarray(forecast)[on_eval_dates], settings + " | full fix-day calendar")

    add_sarimax(y_full, None, n_train_full, FullCalendarRecorder, "AR / ARMA (rand's own past)")
    recorder.add("ARX (OLS on F_{t-1})", "Econometric", walk_forward(LinearRegression(), X, y, n_train))
    add_sarimax(y, X[:, :-3], n_train, recorder, "SARIMAX (ARMA + lagged inputs)")      # inputs without rand lags
    ml_names = add_ml_models(X, y, n_train, recorder, with_mlp=False)
    add_nbeats(y_full, None, n_train_full, int(0.8 * n_train_full), FullCalendarRecorder, "N-BEATS (rand's own past)")
    recorder.add("Ensemble (average of ML models)", "Ensemble",
                 np.mean([recorder.forecasts[k] for k in ml_names], axis=0), f"{len(ml_names)} models")
    table, confusion = evaluate_return_forecasts(recorder, y[n_train:])
    leak_check = sarimax_leakage_check(y_full, n_train_full)
    rules = simple_rules(returns, prices, sample, n_train, y[n_train:])
    return dict(sample=sample, n_train=n_train, y=y, recorder=recorder, table=table, confusion=confusion,
                leak_check=leak_check, rules=rules)


def sarimax_leakage_check(y_full, n_train_full):
    """(1) Add +50 to one future observation: forecasts before AND at that row must not change.
    (2) The sequential (forecast -> observe -> append) and closed-form implementations must agree."""
    order, seasonal = SARIMAX_ORDERS["AR / ARMA (rand's own past)"]
    first_row, end_row = n_train_full, min(n_train_full + REFIT_EVERY, len(y_full))
    params = SARIMAX(y_full[:first_row], order=order, seasonal_order=seasonal, trend="c").fit(disp=False,
                                                                                              maxiter=200).params
    baseline = sarimax_one_step(y_full, None, first_row, end_row, order, seasonal, params)
    closed_form_gap = float(np.abs(baseline - sarimax_one_step_closed_form(y_full, None, first_row, end_row, order,
                                                                           seasonal, params)).max())
    rows = []
    for k in (0, (end_row - first_row) // 2, end_row - first_row - 2):
        perturbed = y_full.copy()
        perturbed[first_row + k] += 50.0
        change = np.abs(sarimax_one_step(perturbed, None, first_row, end_row, order, seasonal, params) - baseline)
        rows.append(dict(Perturbed_row_in_block=k, Max_change_before_row=float(change[:k].max()) if k > 0 else 0.0,
                         Change_at_perturbed_row=float(change[k]), Max_change_after_row=float(change[k + 1:].max()),
                         Max_diff_sequential_vs_closed_form=closed_form_gap))
    check = pd.DataFrame(rows)
    passed = bool(((check.Max_change_before_row == 0) & (check.Change_at_perturbed_row == 0)).all()) \
        and closed_form_gap < 1e-10
    log(f"  {elapsed()} SARIMAX leakage self-check: {'PASSED' if passed else 'FAILED'} — changes before/at the "
        f"perturbed row: {max(check.Max_change_before_row.max(), check.Change_at_perturbed_row.max()):.1e}; "
        f"sequential vs closed-form: {closed_form_gap:.1e}")
    assert passed, "SARIMAX predictions depend on future observations"
    return check


def simple_rules(returns, prices, sample, n_train, actual):
    """Twelve economic rules scored on the evaluation rows of Question 1. Each predicts True = 'rand weakens'.
    Every rule uses only information known at the day t-1 fix (rand to t-1, other markets to t-2)."""
    rand = pd.Series(prices["usd_zar"].values)                   # rand level, one row per fix day
    vol_5d, vol_66d = returns["y"].rolling(5).std(), returns["y"].rolling(66).std()
    signals = {
        "Momentum: repeat the last move": returns["y"].shift(1) > 0,
        "Momentum: follow the last week": rand.shift(1) / rand.shift(6) > 1,
        "Momentum: follow the last month": rand.shift(1) / rand.shift(23) > 1,
        "Mean reversion: reverse the last move": returns["y"].shift(1) < 0,
        "Mean reversion: reverse the last week": rand.shift(1) / rand.shift(6) < 1,
        "Trend: rate above its 50-day average": rand.shift(1) > rand.rolling(50).mean().shift(1),
        "Risk: VIX rose → rand weakens": returns["VIX"].shift(2) > 0,
        "Dollar: DXY rose → rand weakens": returns["DXY"].shift(2) > 0,
        "Volatility rising → rand weakens": vol_5d.shift(1) > vol_66d.shift(1),
        "Platinum fell → rand weakens": returns["platinum"].shift(2) < 0,
        "Gold fell → rand weakens": returns["Gold"].shift(2) < 0,
        "Oil fell → rand weakens": returns["Brent_Oil"].shift(2) < 0,
    }
    row_of_date = pd.Series(np.arange(len(returns)), index=returns["Date"])
    eval_rows = row_of_date.loc[sample.Date.iloc[n_train:]].values
    actual_up = actual > 0
    rows = []
    for name, signal in signals.items():
        predicted_up = signal.values[eval_rows].astype(bool)
        pt_stat, pt_p = pt_test(actual_up, predicted_up)
        rows.append(dict(Rule=name, Direction_pct=100 * np.mean(predicted_up == actual_up),
                         Balanced_acc=balanced_accuracy_score(actual_up, predicted_up), PT_stat=pt_stat, PT_p=pt_p))
    rules = pd.DataFrame(rows)
    rules["PT_p_BH"] = bh(rules.PT_p)
    return rules


# ======================================================================
# QUESTION 2 (PART D) — NEXT-DAY SIZE OF MOVE (log absolute return)
# ======================================================================
ANNUALISE = np.sqrt(252.0)
HAR_INPUTS = ["log_vol_1d", "log_vol_5d", "log_vol_22d"]


def log_vol(x):
    """Log of an annualised volatility measure, floored at VOL_FLOOR % so the log is always defined."""
    return np.log(np.clip(x, VOL_FLOOR, None))


def build_volatility_data(returns, prices):
    """One row per fix day t: target y = ln max(sqrt(252)·|r_{t+1}|, 1), today's value, and inputs known at day t.
    Returns (data with complete rows only, names of the input columns). Also used by the paper's figure script."""
    r = returns["y"]
    data = pd.DataFrame({"Date": returns["Date"]})
    data["y"] = log_vol(ANNUALISE * r.shift(-1).abs())                      # target: tomorrow's move
    data["today"] = log_vol(ANNUALISE * r.abs())                             # today's move (persistence benchmark)
    for window in (1, 5, 22, 66):
        data[f"log_vol_{window}d"] = log_vol(np.sqrt(252 * (r ** 2).rolling(window).mean()))
    data["log_ewma_vol"] = log_vol(np.sqrt(252 * (r ** 2).ewm(alpha=0.06, adjust=False).mean()))
    for lag in range(1, 5):
        data[f"log_absret_lag{lag}"] = log_vol(ANNUALISE * r.shift(lag).abs())
    data["log_vix_prev"] = np.log(prices["VIX"]).shift(1)
    data["vix_change_prev"] = returns["VIX"].shift(1)
    data["dxy_absret_prev"] = returns["DXY"].abs().shift(1)
    for col in COMMODITIES:
        data[f"absret_{col}_prev"] = returns[col].abs().shift(1)
    data["gap_to_next_fix_days"] = (returns["Date"].shift(-1) - returns["Date"]).dt.days   # weekends and holidays
    data["weekday"] = returns["Date"].dt.dayofweek
    input_cols = [c for c in data.columns if c not in ("Date", "y", "today")]
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return data, input_cols


def garch_expected_target(sigma_daily):
    """E[ln max(sqrt(252)·sigma·|z|, FLOOR)] with z ~ N(0,1): maps a GARCH volatility onto the log target."""
    z_grid = np.linspace(1e-6, 8, 4001)
    weights = 2 * norm.pdf(z_grid)
    weights /= weights.sum()
    annual = ANNUALISE * np.asarray(sigma_daily)[:, None] * z_grid[None, :]
    return np.log(np.clip(annual, VOL_FLOOR, None)) @ weights


def add_garch_models(returns, data, n_train, recorder):
    """GARCH(1,1) and GJR-GARCH(1,1), re-estimated every block, variance recursion with frozen parameters."""
    rand_returns = pd.Series(returns["y"].values, index=returns["Date"]).dropna()
    n_rows = len(data)
    for name, sign, asym_order in (("GARCH(1,1)", 1.0, 0), ("GJR-GARCH(1,1) (asymmetry: rand weakening)", -1.0, 1)):
        series = sign * rand_returns                    # GJR on -r: its 'negative shock' = a rand-weakening day
        forecasts, last_settings = np.empty(n_rows - n_train), None
        for block_start in range(n_train, n_rows, REFIT_EVERY):
            block_end = min(block_start + REFIT_EVERY, n_rows)
            cutoff = data.Date.iloc[block_start - 1]
            fit = arch_model(series[series.index <= cutoff], mean="Zero", vol="GARCH", p=1, o=asym_order, q=1,
                             rescale=False).fit(disp="off")
            omega, alpha, beta = fit.params["omega"], fit.params["alpha[1]"], fit.params["beta[1]"]
            gamma = fit.params.get("gamma[1]", 0.0)
            variance, variance_path = float(series[series.index <= cutoff].var()), np.empty(len(series))
            for i, x in enumerate(series.values):       # sigma^2_{t+1|t}, parameters fixed within the block
                variance = omega + (alpha + gamma * (x < 0)) * x * x + beta * variance
                variance_path[i] = variance
            sigma = np.sqrt(pd.Series(variance_path, index=series.index).reindex(
                data.Date.iloc[block_start:block_end]).values)
            forecasts[block_start - n_train:block_end - n_train] = garch_expected_target(sigma)
            last_settings = (f"alpha={alpha:.3f}, beta={beta:.3f}" + (f", gamma={gamma:.3f}" if asym_order else "")
                             + " (last block)")
        recorder.add(name, "Econometric", forecasts, last_settings + "; mapped analytically under normal innovations")


def run_volatility_question(returns, prices):
    """HAR-type, GARCH and ML forecasts of tomorrow's log absolute return; evaluation against the mean and HAR."""
    print(); rule()
    log("  QUESTION 2 (PART D) — NEXT-DAY SIZE OF MOVE (daily volatility proxy, not realised volatility)")
    rule()
    data, input_cols = build_volatility_data(returns, prices)
    n_rows = len(data)
    n_train, _ = split_sizes(n_rows)
    X, y, today = data[input_cols].values, data["y"].values, data["today"].values
    log(f"  {n_rows:,} complete days | evaluation {data.Date.iloc[n_train].date()} → {data.Date.iloc[-1].date()} "
        f"({n_rows - n_train} days)")
    recorder = ForecastRecorder()
    recorder.add(BENCHMARK, "Benchmark", historical_mean_forecast(y, n_train))
    recorder.add("Benchmark: persistence (tomorrow = today)", "Benchmark", today[n_train:])
    recorder.add("HAR-type (1-, 5-, 22-day volatility)", "Econometric",
                 walk_forward(LinearRegression(), data[HAR_INPUTS].values, y, n_train))
    recorder.add("HAR-type-X (+ all inputs)", "Econometric", walk_forward(LinearRegression(), X, y, n_train))
    add_garch_models(returns, data, n_train, recorder)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 40), cv=TIME_SERIES_CV)).fit(
        X[:n_train], y[:n_train])
    alpha = ridge[-1].alpha_
    recorder.add("Ridge", "Machine learning",
                 walk_forward(make_pipeline(StandardScaler(), RidgeCV(alphas=[alpha])), X, y, n_train), f"alpha={alpha:.3g}")
    for name, estimator, space in (
            ("Random Forest", RandomForestRegressor(random_state=SEED, n_jobs=1), FOREST_SPACE),
            ("LightGBM", LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1), LIGHTGBM_SPACE)):
        best, settings = tune_random_search(estimator, space, X, y, n_train)
        recorder.add(name, "Machine learning", walk_forward(best, X, y, n_train), settings)
    recorder.add("Ensemble (HAR-type-X + Ridge + RF + LightGBM)", "Ensemble",
                 np.mean([recorder.forecasts[k] for k in ("HAR-type-X (+ all inputs)", "Ridge", "Random Forest",
                                                          "LightGBM")], axis=0))

    # evaluation: R2_OOS against the mean; "bigger or smaller than today?" as a direction-style diagnostic
    actual, today_eval = y[n_train:], today[n_train:]
    actual_bigger = actual > today_eval
    errors_mean = actual - recorder.forecasts[BENCHMARK]
    errors_har = actual - recorder.forecasts["HAR-type (1-, 5-, 22-day volatility)"]
    rows = []
    for name, forecast in recorder.forecasts.items():
        errors = actual - forecast
        predicted_bigger = forecast > today_eval
        pt_stat, pt_p = pt_test(actual_bigger, predicted_bigger)
        most_confident = np.argsort(-np.abs(forecast - today_eval))[: len(forecast) // 3]
        dm_vs_mean = (np.nan, np.nan) if name == BENCHMARK else dm_test(errors, errors_mean)
        dm_vs_har = (np.nan, np.nan) if name.startswith("HAR-type (") else dm_test(errors, errors_har)
        varies = 0 < predicted_bigger.mean() < 1
        rows.append(dict(Model=name, Family=recorder.families[name],
                         R2_OOS_log=1 - (errors @ errors) / (errors_mean @ errors_mean),
                         RMSE_log=float(np.sqrt(np.mean(errors ** 2))), MAE_log=float(np.mean(np.abs(errors))),
                         Bigger_smaller_pct=100 * np.mean(predicted_bigger == actual_bigger),
                         Balanced_acc=balanced_accuracy_score(actual_bigger, predicted_bigger) if varies else 0.5,
                         MCC=matthews_corrcoef(actual_bigger, predicted_bigger) if varies else 0.0,
                         PT_stat=pt_stat, PT_p=pt_p,
                         Accuracy_top_confidence_tercile_pct=100 * np.mean(
                             predicted_bigger[most_confident] == actual_bigger[most_confident]),
                         DM_stat_vs_mean=dm_vs_mean[0], DM_p_vs_mean=dm_vs_mean[1],
                         DM_stat_vs_HAR=dm_vs_har[0], DM_p_vs_HAR=dm_vs_har[1], Settings=recorder.settings[name]))
    table = pd.DataFrame(rows)
    for col in ("PT_p", "DM_p_vs_mean", "DM_p_vs_HAR"):
        table[col + "_BH"] = bh(table[col])
    table = table.sort_values("R2_OOS_log", ascending=False).reset_index(drop=True)
    return dict(data=data, input_cols=input_cols, n_train=n_train, X=X, y=y, recorder=recorder, table=table)


# ======================================================================
# OUTPUT: console tables, CSV files, figures, summary
# ======================================================================
RETURN_COLUMNS = ["R2_OOS", "Direction_pct", "Balanced_acc", "MCC", "AUC", "PT_p_BH", "DM_stat_vs_mean", "DM_p_BH"]


def show(table, key, columns, title):
    """Print a results table to the console/log."""
    log(f"\n  {title}")
    rule("-")
    widths = {c: max(11, len(c) + 2) for c in columns}
    log("  " + f"{key:<46}" + "".join(f"{c:>{widths[c]}}" for c in columns))
    for _, row in table.iterrows():
        cells = []
        for c in columns:
            value = row[c]
            cells.append(f"{value:>{widths[c]}.4g}" if isinstance(value, (float, np.floating)) and not pd.isna(value)
                         else f"{'—' if pd.isna(value) else value:>{widths[c]}}")
        log("  " + f"{str(row[key])[:45]:<46}" + "".join(cells))


def save_tables(same_day, in_sample, oos_subsamples, next_day, volatility):
    """Write every results table and the evaluation-period forecasts. File names are kept stable because the
    robustness stage and the paper build read them ('partB_sampleA' = the same-day question)."""
    files = {"partB_sampleA_models.csv": same_day["table"], "partB_sampleA_confusion.csv": same_day["confusion"],
             "partB_sampleA_hac_coefficients.csv": same_day["coefs"],
             "partB_sampleA_group_tests.csv": same_day["groups"],
             "partB_descriptive_in_sample.csv": in_sample,
             "partB_out_of_sample_by_regime_and_year.csv": oos_subsamples,
             "partC_models.csv": next_day["table"], "partC_confusion.csv": next_day["confusion"],
             "partC_economic_rules.csv": next_day["rules"], "partD_models.csv": volatility["table"],
             "check_sarimax_no_future_data.csv": next_day["leak_check"]}
    for file_name, table in files.items():
        table.to_csv(OUT / file_name, index=False)
    same_sample, n_train = same_day["sample"], same_day["n_train"]
    pd.DataFrame({"Date": same_sample.Date.iloc[n_train:].values, "actual": same_sample["y"].values[n_train:],
                  **same_day["recorder"].forecasts}).to_csv(OUT / "partB_sampleA_predictions.csv", index=False)
    next_sample, n_train = next_day["sample"], next_day["n_train"]
    pd.DataFrame({"Date": next_sample.Date.iloc[n_train:].values, "actual": next_day["y"][n_train:],
                  **next_day["recorder"].forecasts}).to_csv(OUT / "partC_predictions.csv", index=False)
    vol_data, n_train = volatility["data"], volatility["n_train"]
    pd.DataFrame({"Date": vol_data.Date.iloc[n_train:].values, "actual_log_avol": volatility["y"][n_train:],
                  **volatility["recorder"].forecasts}).to_csv(OUT / "partD_predictions.csv", index=False)
    return len(files) + 3


def finish(fig, ax, title, subtitle, file_name, grid="x"):
    """Title, subtitle, light grid, save at 300 dpi and close."""
    ax.set_title(title, loc="left", pad=20)
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8, color=INK_LIGHT, va="bottom")
    ax.grid(axis=grid, color=GRID_COLOUR, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / file_name, dpi=300)
    plt.close(fig)


def dot_plot(table, value, title, subtitle, file_name, reference=50.0, x_label="Direction correct (%)"):
    """One dot per model, coloured by model family, with a line from the reference value."""
    table = table.sort_values(value).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(table) + 1.7))
    for i, (v, family) in enumerate(zip(table[value], table.Family)):
        ax.plot([reference, v], [i, i], color=AXIS_COLOUR, linewidth=2, solid_capstyle="round", zorder=1)
        ax.scatter(v, i, s=70, color=FAMILY_COLOUR[family], edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(v + (0.7 if v >= reference else -0.7), i, f"{v:.1f}", va="center",
                ha="left" if v >= reference else "right", fontsize=8, color=INK)
    ax.set_yticks(range(len(table)), table.Model, fontsize=8, color=INK)
    ax.axvline(reference, color=INK_LIGHT, linewidth=1, linestyle="--", zorder=0)
    ax.text(reference, len(table) - 0.3, " coin flip (50%)", fontsize=7.5, color=INK_LIGHT, va="bottom")
    ax.set_xlim(min(40.0, table[value].min() - 4), table[value].max() + 16)
    ax.set_ylim(-0.7, len(table) + 0.3)
    ax.set_xlabel(x_label)
    ax.legend(handles=[Patch(color=FAMILY_COLOUR[f], label=f) for f in FAMILY_COLOUR if f in set(table.Family)],
              frameon=False, loc="lower right", fontsize=8)
    finish(fig, ax, title, subtitle, file_name)


def coin_flip_line(ax):
    """Dashed 50% line labelled at the right edge."""
    ax.axhline(50, color=INK_LIGHT, linewidth=1, linestyle="--")
    ax.text(1.005, 50, "coin flip", transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData),
            fontsize=7.5, color=INK_LIGHT, va="center")


def make_figures(returns, same_day, oos_subsamples, next_day, volatility):
    """The seven diagnostic figures in outputs_v2/figures (the paper's own figures are drawn by the paper build)."""
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS_COLOUR, "axes.labelcolor": INK_LIGHT,
                         "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    same_sample, n_train = same_day["sample"], same_day["n_train"]
    eval_text = (f"walk-forward evaluation {same_sample.Date.iloc[n_train].date()} – {same_sample.Date.iloc[-1].date()}, "
                 f"{len(same_sample) - n_train} days")

    # fig1 — same-day models: direction matched
    dot_plot(same_day["table"], "Direction_pct", "Contemporaneous association: how often the rand's daily direction is matched",
             f"2000+ | same-day commodity, dollar and VIX changes | {eval_text}", "fig1_contemporaneous_models.png")

    # fig2 — Newey-West effects with 95% intervals; filled = significant after BH, hollow = not
    coefs = same_day["coefs"].sort_values("Effect_of_1sd_move_pct").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(coefs) + 1.6))
    for i, row in coefs.iterrows():
        colour = RED if row.Effect_of_1sd_move_pct > 0 else BLUE
        significant = row.p_value_BH < 0.05
        ax.plot([row.CI95_low_pct, row.CI95_high_pct], [i, i], color=colour, linewidth=2, solid_capstyle="round")
        ax.scatter(row.Effect_of_1sd_move_pct, i, s=70, color=colour if significant else "white", edgecolor=colour,
                   linewidth=2, zorder=3)
        positive = row.Effect_of_1sd_move_pct >= 0
        ax.text(row.CI95_high_pct + 0.012 if positive else row.CI95_low_pct - 0.012, i,
                f"{row.Effect_of_1sd_move_pct:+.3f}", va="center", ha="left" if positive else "right", fontsize=8,
                color=INK)
    ax.set_yticks(range(len(coefs)), coefs.Input, fontsize=8, color=INK)
    ax.axvline(0, color=AXIS_COLOUR, linewidth=1)
    limit = float(np.abs(coefs[["CI95_low_pct", "CI95_high_pct"]].values).max()) * 1.3
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Change in USD/ZAR (%) for a 1-standard-deviation daily move in the input")
    ax.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=RED, markeredgecolor=RED,
                              label="Rand weakens"),
                       Line2D([], [], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=BLUE,
                              label="Rand strengthens"),
                       Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=INK_LIGHT,
                              label="Not significant (BH 5%)")], frameon=False, fontsize=8, loc="lower right")
    finish(fig, ax, "Contemporaneous association: effect of each input on USD/ZAR",
           "Full sample | Newey-West OLS, 95% confidence intervals | filled = significant after BH correction",
           "fig2_hac_coefficients.png")

    # fig3 — rolling one-year correlations (descriptive)
    fig, ax = plt.subplots(figsize=(9, 4))
    end_labels = []
    for col, label, colour in (("DXY", "US dollar (DXY)", BLUE), ("VIX", "VIX change", ORANGE),
                               ("platinum", "Platinum", AQUA), ("Silver", "Silver", YELLOW)):
        rolling_corr = returns[col].rolling(252, min_periods=180).corr(returns["y"])
        ax.plot(returns.Date, rolling_corr, color=colour, linewidth=2, label=label)
        end_labels.append([float(rolling_corr.dropna().iloc[-1]), label])
    end_labels.sort()
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 0.07)
    for y_value, label in end_labels:
        ax.text(returns.Date.iloc[-1] + pd.Timedelta(days=40), y_value, label, color=INK, fontsize=8, va="center")
    ax.axhline(0, color=AXIS_COLOUR, linewidth=1)
    ax.set_xlim(returns.Date.iloc[0], returns.Date.iloc[-1] + pd.Timedelta(days=700))
    ax.set_ylabel("Correlation with USD/ZAR (rolling 1 year)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    finish(fig, ax, "The rand's daily co-movement with the dollar, fear and metals varies over time",
           "Descriptive | above 0: rises with USD/ZAR (rand weaker); below 0: rand stronger when it rises",
           "fig3_rolling_correlations.png", grid="y")

    # fig4 — direction accuracy: same day vs next day, for matching model types
    pairs = [("OLS", "ARX (OLS on F_{t-1})", "Linear (OLS / ARX)"), ("Random Forest", "Random Forest", "Random Forest"),
             ("XGBoost", "XGBoost", "XGBoost"),
             ("Ensemble (average of ML models)", "Ensemble (average of ML models)", "ML ensemble"),
             ("SARIMAX (ARMA errors + same-day inputs)", "SARIMAX (ARMA + lagged inputs)", "SARIMAX"),
             ("N-BEATSx (+ same-day inputs)", "N-BEATS (rand's own past)", "N-BEATSx / N-BEATS")]
    same_day_acc = same_day["table"].set_index("Model").Direction_pct
    next_day_acc = next_day["table"].set_index("Model").Direction_pct
    fig, ax = plt.subplots(figsize=(9, 4))
    positions = np.arange(len(pairs))
    same_values = [same_day_acc[a] for a, _, _ in pairs]
    next_values = [next_day_acc[b] for _, b, _ in pairs]
    ax.bar(positions - 0.2, same_values, width=0.38, color=BLUE, label="Contemporaneous (same day)",
           edgecolor="white", linewidth=1)
    ax.bar(positions + 0.2, next_values, width=0.38, color=ORANGE,
           label=r"Next day (information set $\mathcal{F}_{t-1}$)", edgecolor="white", linewidth=1)
    for x, v in zip(positions - 0.2, same_values):
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    for x, v in zip(positions + 0.2, next_values):
        ax.text(x, v - 5, f"{v:.1f}", ha="center", fontsize=8, color="#ffffff")
    coin_flip_line(ax)
    ax.set_xticks(positions, [p[2] for p in pairs], fontsize=8, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Direction correct (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, ax, "Direction accuracy: contemporaneous relationship vs next-day forecast",
           "Walk-forward evaluation", "fig4_contemporaneous_vs_next_day.png", grid="y")

    # fig5 — Question 2: "bigger or smaller than today?"
    vol_data, vol_n_train = volatility["data"], volatility["n_train"]
    dot_plot(volatility["table"].rename(columns={"Bigger_smaller_pct": "Direction"}), "Direction",
             "Next-day absolute return: 'bigger or smaller than today?'",
             f"walk-forward evaluation {vol_data.Date.iloc[vol_n_train].date()} – {vol_data.Date.iloc[-1].date()}, "
             f"{len(vol_data) - vol_n_train} days", "fig5_absolute_return_models.png", x_label="Correct (%)")

    # fig6 — monthly actual vs HAR-type-X forecast (mean forecast via Duan smearing on development residuals)
    X, y = volatility["X"], volatility["y"]
    har_x = LinearRegression().fit(X[:vol_n_train], y[:vol_n_train])
    smearing = float(np.mean(np.exp(y[:vol_n_train] - har_x.predict(X[:vol_n_train]))))
    monthly = pd.DataFrame({"Date": vol_data.Date.iloc[vol_n_train:].values, "actual": np.exp(y[vol_n_train:]),
                            "pred": np.exp(volatility["recorder"].forecasts["HAR-type-X (+ all inputs)"]) * smearing}
                           ).set_index("Date").resample("ME").mean()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(monthly.index, monthly.actual, color=BLUE, linewidth=2, label="Actual")
    ax.plot(monthly.index, monthly.pred, color=ORANGE, linewidth=2, label="Forecast (HAR-type-X, walk-forward)")
    for col, label in (("actual", "Actual"), ("pred", "Forecast")):
        ax.text(monthly.index[-1] + pd.Timedelta(days=20), monthly[col].iloc[-1], label, fontsize=8, color=INK,
                va="center")
    ax.set_xlim(monthly.index[0], monthly.index[-1] + pd.Timedelta(days=150))
    ax.set_ylabel("Next-day absolute return\n(annualised %, monthly average)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, ax, "Forecast vs actual size of the rand's next-day moves",
           "Evaluation period; daily forecasts averaged by month", "fig6_absolute_return_over_time.png", grid="y")

    # fig7 — same-day direction matched, by VIX regime (out of sample)
    by_regime = oos_subsamples[oos_subsamples.Split == "VIX regime"]
    regimes = list(dict.fromkeys(by_regime.Subsample))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    positions = np.arange(len(regimes))
    for k, (model, colour, label) in enumerate((("OLS", BLUE, "OLS"),
                                               ("Ensemble (average of ML models)", YELLOW, "ML ensemble"))):
        values = [by_regime[(by_regime.Subsample == s) & (by_regime.Model == model)].Direction_pct.iloc[0]
                  for s in regimes]
        ax.bar(positions + (k - 0.5) * 0.38, values, width=0.38, color=colour, label=label, edgecolor="white",
               linewidth=1)
        for x, v in zip(positions + (k - 0.5) * 0.38, values):
            ax.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    n_days = [int(by_regime[by_regime.Subsample == s].Days.iloc[0]) for s in regimes]
    ax.set_xticks(positions, [f"{s}\n{d} days" for s, d in zip(regimes, n_days)], fontsize=8, color=INK)
    coin_flip_line(ax)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Direction correct (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, ax, "Out-of-sample contemporaneous fit by market mood",
           "Walk-forward evaluation period | small groups (few days) are less reliable",
           "fig7_out_of_sample_by_regime.png", grid="y")


def write_summary(same_day, in_sample, next_day, volatility):
    """results_summary.md: the main numbers of the three questions, in the paper's numbering."""
    same_models = same_day["table"][same_day["table"].Family != "Benchmark"]
    next_models = next_day["table"][next_day["table"].Family != "Benchmark"]
    vol_models = volatility["table"][volatility["table"].Family != "Benchmark"]
    ols = same_day["table"].set_index("Model").loc["OLS"]
    har = volatility["table"].set_index("Model").loc["HAR-type (1-, 5-, 22-day volatility)"]
    next_significant = next_models[next_models.PT_p_BH < 0.05]
    significant_inputs = same_day["coefs"][same_day["coefs"].p_value_BH < 0.05]
    regimes = in_sample[in_sample.Type == "Regime"]
    rules = next_day["rules"]
    n_eval = len(same_day["sample"]) - same_day["n_train"]
    next_actual = next_day["y"][next_day["n_train"]:]
    lines = [
        "# USD/ZAR and commodity prices — results summary (main pipeline)",
        "",
        f"*Generated by estimation_and_evaluation.py. Walk-forward (expanding window, re-estimation every {REFIT_EVERY} fix days) "
        "evaluation on the last 20% of each sample; all tuning on the development period only. "
        "p-values are Benjamini–Hochberg adjusted within each table; model comparisons are exploratory.*",
        "",
        "## Design",
        "- **Question 3 (Part B) — same-day link.** r_t = α + β·r_t(DXY) + δ·ΔVIX_t + φ·VIX_t + Σ γ_j·r_j,t + ε_t. "
        "Commodity/DXY/VIX changes are close-to-close; the rand is the noon fix. The windows overlap but are not "
        "identical, so this is an association between daily returns, not a forecast.",
        "- **Question 1 (Part C) — next-day direction** with the information set F_t-1: the rand up to the t-1 fix and "
        "other markets up to the t-2 close.",
        "- **Question 2 (Part D) — next-day size of move:** y_t = ln max(√252·|r_t+1|, 1), a daily volatility proxy "
        "(not realised volatility, which needs intraday data). 'HAR-type' = HAR structure on rolling daily volatility.",
        f"- **Sample:** 2000+, six commodities ({', '.join(READABLE_NAME[c] for c in COMMODITIES)}) with the dollar index "
        f"and the VIX. Missing returns are not filled (listwise deletion): {len(same_day['sample']):,} complete days.",
        "",
        "## Question 3 — Same-day link",
        f"- Out-of-sample evaluation of the same-day relationship (not a real-time forecast), {n_eval} evaluation days: "
        f"{len(same_models)} models reach R²_OOS **{100*same_models.R2_OOS.min():.1f}–{100*same_models.R2_OOS.max():.1f}%** "
        f"and match the rand's daily direction on **{same_models.Direction_pct.min():.1f}–{same_models.Direction_pct.max():.1f}%** "
        f"of days (OLS: R²_OOS {100*ols.R2_OOS:.1f}%, direction {ols.Direction_pct:.1f}%, MCC {ols.MCC:.2f}, "
        f"AUC {ols.AUC:.2f}; best R²_OOS: {same_models.loc[same_models.R2_OOS.idxmax()].Model}).",
        "- Inputs significant after BH correction (Newey–West OLS, full sample; effect of a 1-std move on USD/ZAR, "
        "+ = rand weaker): " + "; ".join(f"{r.Input} {r.Effect_of_1sd_move_pct:+.3f}% [{r.CI95_low_pct:+.3f}, "
                                         f"{r.CI95_high_pct:+.3f}]" for _, r in significant_inputs.iterrows()) + ".",
        "- Joint group tests (HAC Wald, BH-adjusted p): " + "; ".join(
            f"{r.Group} p={r.p_value_BH:.2g}" for _, r in same_day["groups"].iterrows()) + ".",
        "- Descriptive, **in-sample** regime fits: " + "; ".join(
            f"{r.Subsample} R² {100*r.In_sample_R2:.0f}%" for _, r in regimes.iterrows())
        + ". Out-of-sample by regime and year: partB_out_of_sample_by_regime_and_year.csv and fig7.",
        "",
        "## Question 1 — Next-day direction",
        f"- {len(next_models)} models under F_t-1: direction **{next_models.Direction_pct.min():.1f}–"
        f"{next_models.Direction_pct.max():.1f}%**, R²_OOS {100*next_models.R2_OOS.min():.1f}% to "
        f"{100*next_models.R2_OOS.max():.1f}%; {len(next_significant)} model(s) with BH-adjusted Pesaran–Timmermann "
        f"p < 0.05. The rand weakened on {100*np.mean(next_actual > 0):.1f}% of evaluation days.",
        f"- 12 simple economic rules: direction {rules.Direction_pct.min():.1f}–{rules.Direction_pct.max():.1f}%, "
        f"smallest BH-adjusted PT p = {rules.PT_p_BH.min():.2f}.",
        "",
        "## Question 2 — Next-day size of move",
        f"- 'Bigger or smaller than today?': models score **{vol_models.Bigger_smaller_pct.min():.1f}–"
        f"{vol_models.Bigger_smaller_pct.max():.1f}%** (HAR-type {har.Bigger_smaller_pct:.1f}%; mean benchmark "
        f"{volatility['table'].set_index('Model').loc[BENCHMARK].Bigger_smaller_pct:.1f}%).",
        f"- Best R²_OOS on the log target: {vol_models.loc[vol_models.R2_OOS_log.idxmax()].Model} "
        f"({100*vol_models.R2_OOS_log.max():.1f}%); HAR-type {100*har.R2_OOS_log:.1f}%. The variance-scale comparison "
        "with EWMA and GARCH (paper Table 6) is in outputs_rob/R5_variance_forecasts.csv.",
        "",
        "## Limitations",
        "- Daily data only: timing mismatch between the noon fix and end-of-day commodity prices; no intraday "
        "realised volatility.",
        "- Listwise deletion removes days where any input is missing; SARIMAX and N-BEATS lags on the deleted sample "
        "mean 'previous observed row'.",
        "- Hyperparameters are tuned once on the development period and held fixed during walk-forward "
        "re-estimation; N-BEATS uses a fixed validation block rather than rolling-origin cross-validation.",
    ]
    (OUT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    rule()
    log(f"  USD/ZAR & COMMODITIES — MAIN PIPELINE   |   {'QUICK smoke test' if QUICK else 'full run'}")
    rule()
    prices = load_fix_day_prices()
    returns = build_daily_returns(prices)
    log(f"  Fix days {prices.Date.iloc[0].date()} → {prices.Date.iloc[-1].date()}: {len(prices):,}")

    same_day = run_same_day_question(returns)
    in_sample, oos_subsamples = same_day_subsamples(same_day)
    next_day = run_next_day_question(returns, prices)
    volatility = run_volatility_question(returns, prices)

    print(); rule()
    log("  RESULTS")
    rule()
    show(same_day["table"], "Model", RETURN_COLUMNS, "QUESTION 3 — same-day link (walk-forward, evaluation period)")
    show(same_day["coefs"], "Input", ["Effect_of_1sd_move_pct", "CI95_low_pct", "CI95_high_pct", "p_value_BH"],
         "QUESTION 3 — Newey-West OLS, full sample (effect of a 1-std daily move on USD/ZAR %, + = rand weaker)")
    show(same_day["groups"], "Group", ["Wald_stat", "p_value_BH"], "QUESTION 3 — joint tests by commodity group (HAC)")
    show(in_sample, "Subsample", ["Days", "In_sample_R2", "Avg_abs_daily_move_pct", "DXY_coefficient"],
         "QUESTION 3 — DESCRIPTIVE, IN-SAMPLE regime and era fits (not comparable with out-of-sample R²)")
    show(oos_subsamples, "Subsample", ["Days", "R2_OOS", "Direction_pct"],
         "QUESTION 3 — OUT-OF-SAMPLE by VIX regime and by year (OLS first row, ML ensemble second row)")
    show(next_day["table"], "Model", RETURN_COLUMNS, "QUESTION 1 — next-day direction under F_{t-1} (walk-forward)")
    show(next_day["rules"], "Rule", ["Direction_pct", "Balanced_acc", "PT_stat", "PT_p_BH"],
         "QUESTION 1 — simple economic rules")
    show(volatility["table"], "Model", ["R2_OOS_log", "Bigger_smaller_pct", "Balanced_acc", "MCC", "PT_p_BH",
                                        "Accuracy_top_confidence_tercile_pct", "DM_stat_vs_HAR", "DM_p_vs_HAR_BH"],
         "QUESTION 2 — next-day size of move (walk-forward)")

    n_files = save_tables(same_day, in_sample, oos_subsamples, next_day, volatility)
    make_figures(returns, same_day, oos_subsamples, next_day, volatility)
    write_summary(same_day, in_sample, next_day, volatility)
    log(f"\n  {elapsed()} Saved {n_files} tables, 7 figures and results_summary.md to {OUT}")
    log("  [DONE]")


if __name__ == "__main__":
    main()
