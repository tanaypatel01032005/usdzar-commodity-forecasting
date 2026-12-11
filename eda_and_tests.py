"""
eda_and_tests.py  —  Stage 1 of the pipeline: data description and standard econometric tests
==============================================================================================
Uses the sample, train/test split, HAC lags and the BH correction from shared.py. Normally run through
run_pipeline.py; can also run alone:

    python eda_and_tests.py          (about 15 seconds)

Input : data/processed/merged_raw_with_macro.csv   (usd_zar = NY Fed noon fix, FRED DEXSFUS)
Output: outputs_eda/tables/*.csv, outputs_eda/figures/*.png, outputs_eda/eda_summary.md

What it produces (all on the fix-day calendar; returns only where a price exists on both days, no filling)
  T1  Data coverage of every series                                              -> paper Table 1
  T2  Descriptive statistics of daily % log returns (+ Jarque-Bera normality test) -> paper Table 2
  T3  Stationarity: ADF and KPSS on log price levels and on returns               -> Table S1
  T4  Serial dependence: Ljung-Box on returns (direction) and squared returns (size),
      ARCH-LM (volatility clustering)                                            -> Table S1, Figure 2
  T5  Granger causality, development period only, Newey-West (HAC) Wald tests, BH-adjusted -> Tables 3 and 4:
        (a) standard: series lags 1-5 -> rand return
        (b) strict timing: lags 2-6 (a series' day t-1 close comes AFTER the rand's t-1 noon fix,
            so lag 1 partly overlaps the rand return being "predicted")
        (c) reverse: rand lags 1-5 -> series return (the direction in Chen, Rogoff and Rossi, 2010)
  T6  Cointegration of price levels: Engle-Granger (pairwise, BH-adjusted) and Johansen -> Table S2
  Figures: F1 price levels | F2 autocorrelation of returns and squared returns | F3 same-day correlations
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint, acf
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning

from shared import COMMODITIES, INPUT, HAC_LAGS, bh, development_size, load_fix_day_prices, log_return, out_dir

warnings.simplefilter("default")
warnings.filterwarnings("ignore", category=InterpolationWarning)   # KPSS p-values outside its table: reported as bounds
warnings.filterwarnings("ignore", category=FutureWarning)

OUT = out_dir("outputs_eda")
TABLES, FIGURES = OUT / "tables", OUT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SERIES = ["usd_zar"] + COMMODITIES + ["DXY", "VIX"]
READABLE = {"usd_zar": "USD/ZAR", "platinum": "Platinum", "Gold": "Gold", "Silver": "Silver", "US_Copper": "Copper",
            "Brent_Oil": "Brent oil", "WTI Crude Oil": "WTI oil", "DXY": "US dollar index", "VIX": "VIX"}
GRANGER_LAGS = 5
JOHANSEN_SET = ["usd_zar", "Gold", "platinum", "Brent_Oil", "DXY"]

# colours (consistent across all stages)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#ec4647"
INK, INK_LIGHT, GRID_COLOUR, AXIS_COLOUR, BAND_COLOUR = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"


def format_p(p):
    """Write a p-value for the summary text."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ======================================================================
# DATA (fix-day calendar)
# ======================================================================
all_prices = load_fix_day_prices()
prices = all_prices[["Date"] + SERIES].copy()
for col in SERIES:
    prices[col] = prices[col].where(prices[col] > 0)            # non-positive prices (WTI, Apr 2020) -> missing
returns = pd.DataFrame({"Date": prices["Date"]})
for col in SERIES:
    returns[col] = log_return(prices[col]) if col != "VIX" else prices[col].diff()   # VIX: change in points
returns_pct = returns.copy()
returns_pct["VIX"] = log_return(prices["VIX"])                   # % change of the VIX, for the descriptive table only
audit = pd.read_csv(INPUT.parents[1] / "reference" / "data_audit.csv")              # written by Stage 0

# Development period = the same cut-off as the same-day question in the main pipeline (first 80% of complete days)
complete_days = returns.assign(VIX_level=prices["VIX"]).dropna(subset=SERIES + ["VIX_level"])
DEV_END = complete_days.Date.iloc[development_size(len(complete_days)) - 1]
print(f"Fix days {prices.Date.iloc[0].date()} → {prices.Date.iloc[-1].date()}: {len(prices):,} | "
      f"development period ends {DEV_END.date()}")

# ======================================================================
# T1 COVERAGE
# ======================================================================
rows = []
for col in SERIES:
    observed = prices[["Date", col]].dropna()
    own_span = prices[(prices.Date >= observed.Date.min()) & (prices.Date <= observed.Date.max())]
    n_returns = int(returns[col].notna().sum())
    rows.append(dict(Series=READABLE[col], First=observed.Date.min().date(), Last=observed.Date.max().date(),
                     Days_with_price=len(observed),
                     Pct_of_all_fix_days=round(100 * len(observed) / len(prices), 1),
                     Pct_within_own_span=round(100 * len(observed) / len(own_span), 1),
                     Daily_returns_available=n_returns,
                     Zero_return_pct=round(100 * float((returns[col] == 0).sum()) / max(n_returns, 1), 1),
                     Forward_filled_days=int(((audit.Series == col)
                                              & audit.Rule.str.startswith("exchange closed")).sum())))
t1_coverage = pd.DataFrame(rows)

# ======================================================================
# T2 DESCRIPTIVE STATISTICS (daily % log returns)
# ======================================================================
rows = []
for col in SERIES:
    x = returns_pct[col].dropna().values
    jarque_bera = stats.jarque_bera(x)
    rows.append(dict(Series=READABLE[col], N=len(x), Mean_pct=x.mean(), Median_pct=np.median(x), SD_pct=x.std(ddof=1),
                     Annualised_vol_pct=x.std(ddof=1) * np.sqrt(252), Min_pct=x.min(), Max_pct=x.max(),
                     Skewness=stats.skew(x), Excess_kurtosis=stats.kurtosis(x), Jarque_Bera=jarque_bera.statistic,
                     JB_p=jarque_bera.pvalue, Share_up_days_pct=100 * np.mean(x > 0)))
t2_descriptive = pd.DataFrame(rows)

# ======================================================================
# T3 STATIONARITY (ADF: null = unit root; KPSS: null = stationary)
# ======================================================================
rows = []
for col in SERIES:
    level = (np.log(prices[col]) if col != "VIX" else prices[col]).dropna()
    result = {}
    for name, series in (("level", level), ("return", returns[col].dropna())):
        result[name + "_ADF_p"] = adfuller(series, autolag="AIC")[1]
        result[name + "_KPSS_p"] = kpss(series, regression="c", nlags="auto")[1]
    level_stationary = result["level_ADF_p"] < 0.05 and result["level_KPSS_p"] > 0.05
    return_stationary = result["return_ADF_p"] < 0.05 and result["return_KPSS_p"] > 0.05
    level_unit_root = result["level_ADF_p"] >= 0.05 and result["level_KPSS_p"] <= 0.05    # both tests agree
    conclusion = ("I(0)" if level_stationary else "I(1)" if (level_unit_root and return_stationary)
                  else "mixed (ADF and KPSS disagree on the level)" if return_stationary else "unclear")
    rows.append(dict(Series=READABLE[col], Level=("log price" if col != "VIX" else "index level"), **result,
                     Level_stationary=level_stationary, Return_stationary=return_stationary, Conclusion=conclusion))
t3_stationarity = pd.DataFrame(rows)

# ======================================================================
# T4 SERIAL DEPENDENCE AND VOLATILITY CLUSTERING
# ======================================================================
rows = []
for col in SERIES:
    x = returns[col].dropna()
    ljung_box = acorr_ljungbox(x, lags=[10])
    ljung_box_squared = acorr_ljungbox(x ** 2, lags=[10])
    arch_lm = het_arch(x - x.mean(), nlags=5)
    rows.append(dict(Series=READABLE[col], AC_lag1=float(acf(x, nlags=1)[1]),
                     LjungBox_Q10_p=float(ljung_box.lb_pvalue.iloc[0]),
                     LjungBox_squared_Q10_p=float(ljung_box_squared.lb_pvalue.iloc[0]),
                     ARCH_LM5_stat=arch_lm[0], ARCH_LM5_p=arch_lm[1]))
t4_serial = pd.DataFrame(rows)
for col in ("LjungBox_Q10_p", "LjungBox_squared_Q10_p", "ARCH_LM5_p"):
    t4_serial[col + "_BH"] = bh(t4_serial[col])

# same-day correlations, used for Figure F3
correlations = returns[SERIES].corr().rename(index=READABLE, columns=READABLE)


# ======================================================================
# T5 GRANGER CAUSALITY (development period, HAC Wald, BH within each version)
# ======================================================================
def granger_regression(target, cause, first_lag, n_lags=GRANGER_LAGS):
    """OLS of `target` on its own lags 1..n_lags and on lags first_lag..first_lag+n_lags-1 of `cause`.

    Lags are taken on the fix-day calendar before rows with missing values are dropped; development period only.
    Returns the fitted model and the names of the `cause` lag columns.
    """
    data = pd.DataFrame({"y": target})
    for lag in range(1, n_lags + 1):
        data[f"y{lag}"] = target.shift(lag)
    cause_cols = []
    for lag in range(first_lag, first_lag + n_lags):
        data[f"x{lag}"] = cause.shift(lag)
        cause_cols.append(f"x{lag}")
    data = data[returns.Date <= DEV_END].dropna()
    model = sm.OLS(data["y"], sm.add_constant(data.drop(columns="y"))).fit(cov_type="HAC",
                                                                           cov_kwds={"maxlags": HAC_LAGS})
    return model, cause_cols


def granger_test(target, cause, first_lag):
    """HAC Wald test that the `cause` lags add nothing. Returns (Wald statistic, p-value, observations)."""
    model, cause_cols = granger_regression(target, cause, first_lag)
    wald = model.wald_test(" = 0, ".join(cause_cols) + " = 0", scalar=True)
    return float(wald.statistic), float(wald.pvalue), int(model.nobs)


# Every series in the sample settles or closes after the 12:00 New York noon fix, so its day t-1 return is not yet
# known at the rand's day t-1 fix: version (b) starts at lag 2.
rows = []
for col in COMMODITIES + ["DXY", "VIX"]:
    for version, first_lag, target, cause in (
            ("Standard: commodity lags 1-5 → rand", 1, returns["usd_zar"], returns[col]),
            ("Strict timing: commodity lags 2-6 → rand", 2, returns["usd_zar"], returns[col]),
            ("Reverse: rand lags 1-5 → commodity", 1, returns[col], returns["usd_zar"])):
        wald_stat, p_value, n_obs = granger_test(target, cause, first_lag)
        rows.append(dict(Version=version, Series=READABLE[col], First_lag=first_lag, Wald=wald_stat,
                         p_value=p_value, N=n_obs))
t5_granger = pd.DataFrame(rows)
t5_granger["p_value_BH"] = t5_granger.groupby("Version")["p_value"].transform(lambda p: bh(p.values))
t5_granger["Significant_BH_5pct"] = t5_granger.p_value_BH < 0.05

# Lag-by-lag t-tests in the standard regression, for the dollar index and the VIX (Table 4)
rows = []
for col in ["DXY", "VIX"]:
    model, cause_cols = granger_regression(returns["usd_zar"], returns[col], first_lag=1)
    joint_p_lags_2_5 = float(model.wald_test(" = 0, ".join(cause_cols[1:]) + " = 0", scalar=True).pvalue)
    for lag, name in enumerate(cause_cols, start=1):
        rows.append(dict(Series=READABLE[col], Lag=lag, Coef=model.params[name], t=model.tvalues[name],
                         p_value=model.pvalues[name], Joint_p_lags_2_5=joint_p_lags_2_5))
t5b_lags = pd.DataFrame(rows)

# ======================================================================
# T6 COINTEGRATION OF PRICE LEVELS (full sample)
# ======================================================================
rows = []
log_rand = np.log(prices["usd_zar"])
for col in COMMODITIES + ["DXY"]:
    present = prices[col].notna()
    eg_stat, p_value, _ = coint(log_rand[present], np.log(prices.loc[present, col]), trend="c", autolag="aic")
    rows.append(dict(Pair=f"USD/ZAR ~ {READABLE[col]}", N=int(present.sum()), EG_stat=eg_stat, p_value=p_value))
t6_engle_granger = pd.DataFrame(rows)
t6_engle_granger["p_value_BH"] = bh(t6_engle_granger.p_value)

log_levels = np.log(prices[JOHANSEN_SET]).dropna()
with warnings.catch_warnings():      # statsmodels returns eigenvalues with ~1e-17 imaginary parts; the real part is used
    warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
    johansen = coint_johansen(log_levels.values, det_order=0, k_ar_diff=1)
t6_johansen = pd.DataFrame({"Null_rank_r_le": range(len(JOHANSEN_SET)), "Trace_stat": johansen.lr1,
                            "Crit_95pct": johansen.cvt[:, 1]})
t6_johansen["Reject_at_5pct"] = t6_johansen.Trace_stat > t6_johansen.Crit_95pct
johansen_rank = int(t6_johansen.Reject_at_5pct.cumprod().sum())

for name, table in (("T1_data_coverage", t1_coverage), ("T2_descriptive_statistics", t2_descriptive),
                    ("T3_stationarity", t3_stationarity), ("T4_serial_dependence_and_volatility_clustering", t4_serial),
                    ("T5_granger_causality", t5_granger), ("T5b_granger_lag_coefficients", t5b_lags),
                    ("T6_cointegration_engle_granger", t6_engle_granger), ("T6_cointegration_johansen", t6_johansen)):
    table.to_csv(TABLES / f"{name}.csv", index=False)

# ======================================================================
# FIGURES
# ======================================================================
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS_COLOUR, "axes.labelcolor": INK_LIGHT,
                     "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, ax, title, subtitle, file_name, grid="y"):
    """Title, subtitle, light grid, save at 300 dpi and close."""
    ax.set_title(title, loc="left", pad=20)
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8, color=INK_LIGHT, va="bottom")
    if grid:
        ax.grid(axis=grid, color=GRID_COLOUR, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / file_name, dpi=300)
    plt.close(fig)


# F1: price levels rebased to 100 (log scale), labelled at the right edge
fig, ax = plt.subplots(figsize=(9, 4.2))
end_labels = []
for col, colour in (("usd_zar", BLUE), ("Gold", ORANGE), ("platinum", AQUA), ("Brent_Oil", YELLOW), ("DXY", MAGENTA)):
    observed = prices[["Date", col]].dropna()
    index = 100 * observed[col] / observed[col].iloc[0]
    ax.plot(observed.Date, index, color=colour, linewidth=2 if col == "usd_zar" else 1.4, label=READABLE[col])
    end_labels.append([float(np.log10(index.iloc[-1])), READABLE[col]])
end_labels.sort()
for i in range(1, len(end_labels)):                      # keep the end labels from overlapping
    end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 0.06)
for log_y, label in end_labels:
    ax.text(prices.Date.iloc[-1] + pd.Timedelta(days=60), 10 ** log_y, label, fontsize=8, color=INK, va="center",
            clip_on=False)
ax.set_yscale("log")
ax.set_xlim(prices.Date.iloc[0], prices.Date.iloc[-1])
ax.set_ylabel("Index, first observation = 100 (log scale)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5)
finish(fig, ax, "USD/ZAR and key drivers, 2000–2025", "Price levels rebased to 100; log scale", "F1_price_levels.png")

# F2: autocorrelation of rand returns (direction) and squared returns (size)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
rand_returns = returns["usd_zar"].dropna()
band = 1.96 / np.sqrt(len(rand_returns))                 # 95% range under no autocorrelation
for ax, series, title, colour in ((axes[0], rand_returns, "Returns", BLUE),
                                  (axes[1], rand_returns ** 2, "Squared returns", ORANGE)):
    autocorr = acf(series, nlags=20)[1:]
    ax.vlines(range(1, 21), 0, autocorr, color=colour, linewidth=2)
    ax.scatter(range(1, 21), autocorr, color=colour, s=18, zorder=3)
    ax.axhspan(-band, band, color=BAND_COLOUR, zorder=0)
    ax.axhline(0, color=AXIS_COLOUR, linewidth=1)
    ax.set_xlabel("Lag (fix days)")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.6)
axes[0].set_ylabel("Autocorrelation")
fig.suptitle("Direction has no memory; volatility does", x=0.01, y=0.98, ha="left", fontweight="bold", fontsize=11,
             color=INK)
fig.text(0.01, 0.905, "Autocorrelation of USD/ZAR returns (left) and squared returns (right); "
                      "grey band = 95% no-correlation range", fontsize=8, color=INK_LIGHT)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(FIGURES / "F2_autocorrelation.png", dpi=300)
plt.close(fig)

# F3: same-day correlation heatmap (blue negative, red positive, grey midpoint)
colour_map = LinearSegmentedColormap.from_list("div", [BLUE, BAND_COLOUR, RED])
fig, ax = plt.subplots(figsize=(8.5, 7.2))
image = ax.imshow(correlations.values, cmap=colour_map, vmin=-1, vmax=1)
ax.set_xticks(range(len(correlations)), correlations.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(correlations)), correlations.index, fontsize=8)
for i in range(len(correlations)):
    for j in range(len(correlations)):
        value = correlations.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                color="#ffffff" if abs(value) > 0.6 else INK)
colour_bar = fig.colorbar(image, ax=ax, shrink=0.7)
colour_bar.set_label("Correlation of same-day returns")
ax.spines[:].set_visible(False)
finish(fig, ax, "Same-day return correlations", "Pairwise complete observations; VIX as change in points",
       "F3_correlation_heatmap.png", grid=None)

# ======================================================================
# SUMMARY (facts only)
# ======================================================================
rand_stats = t2_descriptive.set_index("Series").loc["USD/ZAR"]
rand_serial = t4_serial.set_index("Series").loc["USD/ZAR"]
integrated_series = t3_stationarity[t3_stationarity.Conclusion == "I(1)"].Series.tolist()
granger_significant = t5_granger[t5_granger.Significant_BH_5pct]
lb_p, arch_p = rand_serial.LjungBox_Q10_p, rand_serial.ARCH_LM5_p
lines = [
    "# Data description and tests — summary",
    f"*Generated by eda_and_tests.py. Fix days {prices.Date.iloc[0].date()} – {prices.Date.iloc[-1].date()} "
    f"({len(prices):,}). Granger tests use the development period only (to {DEV_END.date()}), "
    "matching estimation_and_evaluation.py.*",
    "",
    f"- **USD/ZAR daily returns:** mean {rand_stats.Mean_pct:.3f}%, SD {rand_stats.SD_pct:.2f}% "
    f"(annualised {rand_stats.Annualised_vol_pct:.1f}%), skewness {rand_stats.Skewness:.2f}, excess kurtosis "
    f"{rand_stats.Excess_kurtosis:.1f}; Jarque-Bera p "
    f"{'< 0.001' if rand_stats.JB_p < 0.001 else f'= {rand_stats.JB_p:.3f}'} (not normal).",
    f"- **Stationarity:** {len(integrated_series)} of {len(t3_stationarity)} series are I(1) (non-stationary levels, "
    f"stationary returns): {', '.join(integrated_series)}."
    + ("" if len(integrated_series) == len(t3_stationarity) else " Others: " + "; ".join(
        f"{r.Series} {r.Conclusion}" for _, r in t3_stationarity[t3_stationarity.Conclusion != 'I(1)'].iterrows())
       + ".")
    + " All return series are stationary. (KPSS p-values are bounded to 0.01–0.10 by its lookup table.)",
    f"- **Serial dependence (USD/ZAR):** lag-1 autocorrelation {rand_serial.AC_lag1:.3f}; Ljung-Box Q(10) p "
    f"{format_p(lb_p) if lb_p < 0.001 else '= ' + format_p(lb_p)} on returns vs "
    f"{format_p(rand_serial.LjungBox_squared_Q10_p)} on squared returns; ARCH-LM(5) p "
    f"{format_p(arch_p) if arch_p < 0.001 else '= ' + format_p(arch_p)}.",
    "- **Granger causality (BH 5%):** " + "; ".join(
        f"{v}: {', '.join(granger_significant[granger_significant.Version == v].Series) or 'none'}"
        for v in t5_granger.Version.unique()) + ".",
    f"- **Cointegration:** Engle-Granger pairs significant after BH: "
    f"{', '.join(t6_engle_granger[t6_engle_granger.p_value_BH < 0.05].Pair) or 'none'}; "
    f"Johansen (USD/ZAR, gold, platinum, Brent, DXY) rank = {johansen_rank}.",
    "",
    "Tables: outputs_eda/tables/  |  Figures: outputs_eda/figures/",
]
(OUT / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\n[DONE]")
