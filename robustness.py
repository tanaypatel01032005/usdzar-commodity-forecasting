"""
robustness.py  —  Stage 4 of the pipeline: robustness checks
=============================================================
Reads the same data with the same settings as the main pipeline (via shared.py), plus the main pipeline's
forecast files in outputs_v2/. Writes outputs_rob/.

  R1  Data checks (same-day OLS and next-day ARX): the main specification; inputs winsorised at the 0.5th and
      99.5th percentiles of the development period; futures returns dropped on the last two and first two fix
      days of each month (the window in which front-month contracts roll).                 -> Table 10, Panel A
  R2  Timing alignment: same-day OLS with and without the previous day's commodity, DXY and VIX returns.
                                                                                            -> Table 10, Panel B
  R3  Summarising the commodities: six entered separately, their first principal component (estimated on the
      development period) instead, or the dollar index and VIX only.                       -> Table 10, Panel C
  R4  In-sample fit of the same-day regression in the development and evaluation periods (text, Section 6.4).
  R5  Next-day variance forecasts on the variance scale: MSE on squared returns and QLIKE, against EWMA
      (RiskMetrics, lambda = 0.94), a 22-day random walk, HAR and GARCH models; Diebold-Mariano tests;
      Hansen-Lunde-Nason model confidence sets.                                            -> Table 6
  R6  Hansen (2005) superior predictive ability for the next-day models (Question 1); Pesaran-Timmermann tests
      for the same-day models (Question 3).                                                -> Tables 5 and 7

    python robustness.py
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from arch.bootstrap import MCS, SPA
from sklearn.linear_model import LinearRegression

from shared import (COMMODITIES, HAC_LAGS, MARKET_INPUTS, NEXT_DAY_INPUTS, QUICK, REFIT_EVERY, SAME_DAY_INPUTS, SEED,
                    bh, build_daily_returns, development_size, dm_test_on_loss, historical_mean_forecast,
                    load_fix_day_prices, out_dir, pt_test, walk_forward)

warnings.filterwarnings("ignore")
OUT = out_dir("outputs_rob")
OUT.mkdir(parents=True, exist_ok=True)
MAIN_OUTPUTS = out_dir("outputs_v2")
BOOTSTRAP_DRAWS = 200 if QUICK else 2000
EWMA = "EWMA (RiskMetrics, lambda = 0.94)"

# ---------------------------------------------------------------- data, exactly as in the main pipeline
prices = load_fix_day_prices()
returns = build_daily_returns(prices)
month = returns.Date.dt.to_period("M")
day_in_month = returns.groupby(month).cumcount()
days_to_month_end = returns.groupby(month).cumcount(ascending=False)
ROLL_WINDOW = (day_in_month <= 1) | (days_to_month_end <= 1)      # last two and first two fix days of each month


def ols_walk_forward_check(sample, input_cols, label, transform_inputs=None):
    """Same-day or next-day OLS on complete rows, walk-forward; returns R2_OOS and direction accuracy (in %)."""
    sample = sample.dropna(subset=input_cols + ["y"]).reset_index(drop=True)
    n_train = development_size(len(sample))
    X, y = sample[input_cols].values, sample.y.values
    if transform_inputs is not None:
        X = transform_inputs(sample, n_train)
    forecast = walk_forward(LinearRegression(), X, y, n_train)
    actual, benchmark = y[n_train:], historical_mean_forecast(y, n_train)
    return dict(Check=label, N=len(sample), Eval_days=len(sample) - n_train, Eval_start=sample.Date.iloc[n_train].date(),
                R2_OOS_pct=100 * (1 - np.sum((actual - forecast) ** 2) / np.sum((actual - benchmark) ** 2)),
                Direction_pct=100 * np.mean((forecast > 0) == (actual > 0)))


def winsorised_inputs(sample, input_cols, n_train):
    """Clip each input at its 0.5% and 99.5% development-period quantiles (the VIX level is left as it is)."""
    X = sample[input_cols].copy()
    for col in input_cols:
        if col == "VIX_level":
            continue
        low, high = X[col].iloc[:n_train].quantile([0.005, 0.995])
        X[col] = X[col].clip(low, high)
    return X.values


# ---------------------------------------------------------------- R1 data checks
rows = []
without_roll_days = returns.copy()
without_roll_days.loc[ROLL_WINDOW, COMMODITIES] = np.nan
for question, input_cols in (("Same day (Question 3)", SAME_DAY_INPUTS), ("Next day, ARX (Question 1)", NEXT_DAY_INPUTS)):
    rows.append(dict(Question=question, **ols_walk_forward_check(returns, input_cols, "Main specification")))
    rows.append(dict(Question=question, **ols_walk_forward_check(
        returns, input_cols, "Inputs winsorised at 0.5% / 99.5%",
        transform_inputs=lambda sample, n, cols=input_cols: winsorised_inputs(sample, cols, n))))
    data = without_roll_days.copy()
    if question.startswith("Next"):                  # re-lag the commodity returns after removing the roll days
        for col in COMMODITIES:
            data[col + "_t2"] = data[col].shift(2)
    rows.append(dict(Question=question, **ols_walk_forward_check(
        data, input_cols, "Roll window removed (last 2 and first 2 fix days)")))
r1_data_checks = pd.DataFrame(rows)

# ---------------------------------------------------------------- R2 alignment: add previous-day inputs
PREVIOUS_DAY = [c + "_t1" for c in COMMODITIES + ["DXY", "VIX"]]
for col in COMMODITIES + ["DXY", "VIX"]:
    returns[col + "_t1"] = returns[col].shift(1)
aligned = returns.dropna(subset=SAME_DAY_INPUTS + PREVIOUS_DAY + ["y"]).reset_index(drop=True)
r2_alignment = pd.DataFrame([ols_walk_forward_check(aligned, SAME_DAY_INPUTS, "Same-day inputs (main)"),
                             ols_walk_forward_check(aligned, SAME_DAY_INPUTS + PREVIOUS_DAY,
                                                    "Same-day + previous-day inputs")])
safe_names = [c.replace(" ", "_") for c in PREVIOUS_DAY]                # statsmodels' test strings need no spaces
inputs_both_days = aligned[SAME_DAY_INPUTS + PREVIOUS_DAY].rename(columns=lambda c: c.replace(" ", "_"))
fit_both_days = sm.OLS(aligned.y, sm.add_constant(inputs_both_days)).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
joint_test = fit_both_days.wald_test(" = 0, ".join(safe_names) + " = 0", scalar=True)
r2_alignment["HAC_joint_test_previous_day_p"] = [np.nan, float(joint_test.pvalue)]
r2_alignment["In_sample_R2"] = [sm.OLS(aligned.y, sm.add_constant(aligned[SAME_DAY_INPUTS])).fit().rsquared,
                                fit_both_days.rsquared]
r2b_previous_day = pd.DataFrame({"Input": PREVIOUS_DAY, "Coef": fit_both_days.params[safe_names].values,
                                 "t_HAC": fit_both_days.tvalues[safe_names].values,
                                 "p_value": fit_both_days.pvalues[safe_names].values})
r2b_previous_day["p_value_BH"] = bh(r2b_previous_day.p_value)


# ---------------------------------------------------------------- R3 summarising the commodities
def first_principal_component(sample, cols, n_train):
    """First principal component of standardised returns, estimated on the development rows.
    Returns the component for every row and its share of the development-period variance."""
    Z = sample[cols].values
    mean, sd = Z[:n_train].mean(0), Z[:n_train].std(0)
    standardised = (Z - mean) / sd
    loadings = np.linalg.svd(standardised[:n_train], full_matrices=False)[2][0]
    loadings = loadings * np.sign(loadings.sum())                 # sign: commodities rising together = positive
    share = (standardised[:n_train] @ loadings).var() / standardised[:n_train].var(0).sum()
    return standardised @ loadings, share


same_day = returns.dropna(subset=SAME_DAY_INPUTS + ["y"]).reset_index(drop=True)
n_train_same = development_size(len(same_day))
same_day["PC1_core"], pc1_share = first_principal_component(same_day, COMMODITIES, n_train_same)
r3_commodities = pd.DataFrame([
    ols_walk_forward_check(same_day, SAME_DAY_INPUTS, "Six commodities entered separately (main)"),
    ols_walk_forward_check(same_day, ["PC1_core"] + MARKET_INPUTS,
                           f"First principal component of the six commodities ({100 * pc1_share:.0f}% of variance)"),
    ols_walk_forward_check(same_day, MARKET_INPUTS, "Dollar index and VIX only")])

# ---------------------------------------------------------------- R4 in-sample fit by period
rows = []
for label, part in (("Full sample", same_day), ("Development period", same_day.iloc[:n_train_same]),
                    ("Evaluation period", same_day.iloc[n_train_same:])):
    rows.append(dict(Period=label, Start=part.Date.iloc[0].date(), End=part.Date.iloc[-1].date(), N=len(part),
                     In_sample_R2=sm.OLS(part.y, sm.add_constant(part[SAME_DAY_INPUTS])).fit().rsquared))
r4_in_sample = pd.DataFrame(rows)

# ---------------------------------------------------------------- R5 variance forecasts (Table 6)
# Forecast origins = the evaluation dates of the main pipeline's Question 2 (partD_predictions.csv).
vol_predictions = pd.read_csv(MAIN_OUTPUTS / "partD_predictions.csv", parse_dates=["Date"])
rand = returns[["Date", "y"]].dropna().reset_index(drop=True)
r, dates = rand.y.values, rand.Date.values
origin = np.searchsorted(dates, vol_predictions.Date.values.astype("datetime64[ns]"))   # forecast made at origin ...
assert np.all(dates[origin] == vol_predictions.Date.values.astype("datetime64[ns]"))
first_origin, last_origin = origin.min(), origin.max()
target = r[origin + 1] ** 2                                                              # ... for the next day
squared = pd.Series(r ** 2)
variance_forecasts = {"Historical mean": squared.expanding().mean().values[origin],
                      "Random walk on 22-day variance": squared.rolling(22).mean().values[origin]}
ewma = np.empty(len(r))
ewma[0] = r[:250].var()
for i in range(1, len(r)):
    ewma[i] = 0.94 * ewma[i - 1] + 0.06 * r[i] ** 2              # EWMA variance after observing r[i] = forecast of i+1
variance_forecasts[EWMA] = ewma[origin]

# HAR on squared returns (variance scale) and the HAR-type model on log absolute returns, refit every block
har_inputs = pd.DataFrame({"v1": squared, "v5": squared.rolling(5).mean(), "v22": squared.rolling(22).mean()})
har_target = squared.shift(-1)
log_abs = np.log(np.clip(np.sqrt(252) * np.abs(r), 1.0, None))
har_log_inputs = pd.DataFrame({name: np.log(np.clip(np.sqrt(252 * har_inputs[col]), 1.0, None))
                               for name, col in (("l1", "v1"), ("l5", "v5"), ("l22", "v22"))})
har_log_target = pd.Series(log_abs).shift(-1)
har_variance, har_log_mapped = np.empty(len(origin)), np.empty(len(origin))
block_starts = list(range(first_origin, last_origin + 1, REFIT_EVERY))
for block_start in block_starts:
    block_end = min(block_start + REFIT_EVERY, last_origin + 1)
    train_rows = np.arange(22, block_start)                       # targets r[i+1] known by the origin block_start
    complete = ~np.isnan(har_inputs.values[train_rows]).any(1)
    har = LinearRegression().fit(har_inputs.values[train_rows][complete], har_target.values[train_rows][complete])
    har_log = LinearRegression().fit(har_log_inputs.values[train_rows][complete],
                                     har_log_target.values[train_rows][complete])
    residuals = har_log_target.values[train_rows][complete] - har_log.predict(har_log_inputs.values[train_rows][complete])
    smearing = np.mean(np.exp(residuals) ** 2)                    # E[exp(2u)]: back from log |r| to the variance
    in_block = (origin >= block_start) & (origin < block_end)
    har_variance[in_block] = np.clip(har.predict(har_inputs.values[origin[in_block]]), 1e-4, None)
    har_log_mapped[in_block] = np.exp(2 * har_log.predict(har_log_inputs.values[origin[in_block]])) * smearing / 252
variance_forecasts["HAR on squared returns"] = har_variance
variance_forecasts["HAR-type on log absolute returns (mapped)"] = har_log_mapped

for name, garch_spec in (("GARCH(1,1), normal", dict(p=1, q=1, dist="normal")),
                         ("GARCH(1,1), Student t", dict(p=1, q=1, dist="t")),
                         ("GJR-GARCH(1,1), Student t", dict(p=1, o=1, q=1, dist="t"))):
    forecast = np.empty(len(origin))
    for block_start in block_starts:
        block_end = min(block_start + REFIT_EVERY, last_origin + 1)
        estimated = arch_model(r[:block_start + 1], mean="Constant", vol="GARCH", **garch_spec).fit(disp="off")
        frozen = arch_model(r[:block_end + 1], mean="Constant", vol="GARCH", **garch_spec).fix(estimated.params)
        block_forecast = frozen.forecast(start=block_start, horizon=1, reindex=False).variance.values[:, 0]
        in_block = (origin >= block_start) & (origin < block_end)
        forecast[in_block] = block_forecast[origin[in_block] - block_start]
    variance_forecasts[name] = forecast

variance_forecasts = pd.DataFrame(variance_forecasts)
mse_loss = (variance_forecasts.sub(target, axis=0)) ** 2
qlike_loss = np.log(variance_forecasts).add(variance_forecasts.rdiv(target, axis=0))      # QLIKE: ln h + r^2 / h

rows = []
for loss_name, losses in (("MSE on squared returns", mse_loss), ("QLIKE", qlike_loss)):
    confidence_set = MCS(losses.values, size=0.10, reps=BOOTSTRAP_DRAWS, block_size=10, method="R", seed=SEED)
    confidence_set.compute()
    mcs_p = pd.Series(confidence_set.pvalues.values.ravel(),
                      index=[variance_forecasts.columns[int(i)] for i in confidence_set.pvalues.index])
    for model in variance_forecasts.columns:
        # Note: this table's DM tests use HAC_LAGS (5) Newey-West lags; the return tables use floor(n^(1/3)).
        dm_ewma, p_ewma = (dm_test_on_loss(losses[model] - losses[EWMA], bandwidth=HAC_LAGS)
                           if model != EWMA else (np.nan, np.nan))
        dm_mean, p_mean = (dm_test_on_loss(losses[model] - losses["Historical mean"], bandwidth=HAC_LAGS)
                           if model != "Historical mean" else (np.nan, np.nan))
        rows.append(dict(Loss=loss_name, Model=model, Mean_loss=losses[model].mean(),
                         Relative_to_EWMA=losses[model].mean() / losses[EWMA].mean(),
                         DM_vs_EWMA=dm_ewma, DM_vs_EWMA_p=p_ewma, DM_vs_mean=dm_mean, DM_vs_mean_p=p_mean,
                         MCS_p=mcs_p[model], In_MCS_90=bool(mcs_p[model] >= 0.10)))
r5_variance = pd.DataFrame(rows)
for loss_name in r5_variance.Loss.unique():
    this_loss = r5_variance.Loss == loss_name
    r5_variance.loc[this_loss, "DM_vs_EWMA_p_BH"] = bh(r5_variance.loc[this_loss, "DM_vs_EWMA_p"].values)
    r5_variance.loc[this_loss, "DM_vs_mean_p_BH"] = bh(r5_variance.loc[this_loss, "DM_vs_mean_p"].values)
r5_meta = dict(eval_start=str(pd.Timestamp(dates[first_origin]).date()),
               eval_end=str(pd.Timestamp(dates[last_origin]).date()), n=len(origin))

# ---------------------------------------------------------------- R6 SPA (Question 1) and PT (Question 3)
next_day = pd.read_csv(MAIN_OUTPUTS / "partC_predictions.csv", parse_dates=["Date"])
actual = next_day["actual"].values
models = [c for c in next_day.columns if c not in ("Date", "actual") and not c.startswith("Benchmark")]
mean_forecast = next_day["Benchmark: historical mean"].values
rows = []
for loss_name, loss in (("Squared error", lambda f: (actual - f) ** 2),
                        ("Direction (1 = wrong sign)", lambda f: (np.sign(f) != np.sign(actual)).astype(float))):
    spa = SPA(loss(mean_forecast), np.column_stack([loss(next_day[m].values) for m in models]),
              reps=BOOTSTRAP_DRAWS, block_size=10, seed=SEED)
    spa.compute()
    rows.append(dict(Loss=loss_name, Benchmark="Historical mean", Models=len(models),
                     SPA_p_consistent=float(spa.pvalues["consistent"]), SPA_p_lower=float(spa.pvalues["lower"]),
                     SPA_p_upper=float(spa.pvalues["upper"])))
r6_spa = pd.DataFrame(rows)

same_day_predictions = pd.read_csv(MAIN_OUTPUTS / "partB_sampleA_predictions.csv", parse_dates=["Date"])
rows = []
for model in [c for c in same_day_predictions.columns if c not in ("Date", "actual") and not c.startswith("Benchmark")]:
    pt_stat, pt_p = pt_test(same_day_predictions.actual.values > 0, same_day_predictions[model].values > 0)
    rows.append(dict(Model=model, PT_stat=pt_stat, PT_p=pt_p))
r6b_pt = pd.DataFrame(rows)
r6b_pt["PT_p_BH"] = bh(r6b_pt.PT_p)

# ---------------------------------------------------------------- save
files = {"R1_data_checks.csv": r1_data_checks, "R2_alignment_previous_day.csv": r2_alignment,
         "R2b_previous_day_coefficients.csv": r2b_previous_day, "R3_choice_of_commodities.csv": r3_commodities,
         "R4_in_sample_fit_by_period.csv": r4_in_sample, "R5_variance_forecasts.csv": r5_variance,
         "R6_spa_next_day.csv": r6_spa, "R6b_pt_same_day.csv": r6b_pt}
for file_name, table in files.items():
    table.to_csv(OUT / file_name, index=False)
pd.Series(r5_meta).to_csv(OUT / "R5_meta.csv")
summary = ["# Robustness checks\n"]
for file_name, table in files.items():
    summary.append(f"## {file_name}\n\n{table.round(4).to_markdown(index=False)}\n")
summary.append(f"R5 evaluation: {r5_meta}\n")
(OUT / "robustness_summary.md").write_text("\n".join(summary))
print("\n".join(summary))
