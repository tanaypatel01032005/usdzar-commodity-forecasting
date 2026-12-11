"""
extra_checks.py  —  Stage 6 of the pipeline: three checks on the choice of inputs
================================================================================
E1  Why coal, iron ore, chrome, manganese and palladium are not in the sample: their first date, the share of rand
    fix days with a price, and the share of days on which the price did not change (a sign of stale quotes).
E2  Does the US 10-year Treasury yield (Yahoo ^TNX close, daily change in percentage points) add anything?
    Same day: OLS out-of-sample R2 with and without it (same rows) and its full-sample Newey-West t-statistic.
    Next day: the ARX model with and without its day t-2 change. Granger: lags 1-5 and 2-6, development period.
E3  Palladium from 2010, when its daily prices are complete: same-day OLS out-of-sample R2 with and without it.

    python extra_checks.py          (a few seconds)
Output: outputs_rob/E1_excluded_commodities.csv, E2_us_yield.csv, E2_us_yield_facts.csv, E3_palladium.csv,
        outputs_rob/extra_checks_summary.md
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from shared import (HAC_LAGS, NEXT_DAY_INPUTS, ROOT, SAME_DAY_INPUTS, build_daily_returns, development_size,
                    dm_test, historical_mean_forecast, load_fix_day_prices, log_return, out_dir, walk_forward)

warnings.filterwarnings("ignore")
OUT = out_dir("outputs_rob")
OUT.mkdir(exist_ok=True)
DEV_END = "2021-07-02"                      # last day of the development period of the main sample
# The merged download file, before Stage 0: it still holds the series that were left out of the study
DOWNLOADED = ROOT / "data" / "processed" / "merged_raw_with_macro_original.csv"


def to_number(column):
    """Prices in the download file can carry thousands separators ("1,234.5"); turn them into numbers."""
    return pd.to_numeric(column.astype(str).str.replace(",", "", regex=False), errors="coerce")


downloaded = pd.read_csv(DOWNLOADED, parse_dates=["Date"])

# ---------------------------------------------------------------- E1 excluded commodities
download_fix_days = downloaded[to_number(downloaded.usd_zar).notna()].reset_index(drop=True)
EXCLUDED = [("Newcastle coal", "Coal (Newcastle)"), ("Coal", "Coal (second series)"),
            ("Iron_ore_62Fe", "Iron ore 62% Fe"), ("Chromium", "Chrome"), ("Manganese", "Manganese"),
            ("Palladium", "Palladium")]
rows = []
for column, label in EXCLUDED:
    price = to_number(download_fix_days[column])
    has_price = price.notna()
    first, last = download_fix_days.Date[has_price].min(), download_fix_days.Date[has_price].max()
    inside_span = (download_fix_days.Date >= first) & (download_fix_days.Date <= last)
    price_changes = np.log(price[has_price]).diff().dropna()
    rows.append(dict(Series=label, First=first.date(), Last=last.date(),
                     Fix_days_with_price_pct=100 * has_price[inside_span].mean(),
                     Before_2010_pct=100 * has_price[download_fix_days.Date < "2010-01-01"].mean(),
                     Unchanged_price_days_pct=100 * float((price_changes == 0).mean())))
e1 = pd.DataFrame(rows)
e1.to_csv(OUT / "E1_excluded_commodities.csv", index=False)

# ---------------------------------------------------------------- the study's returns, plus the two extra series
prices = load_fix_day_prices().merge(downloaded[["Date", "US10Y_Yield"]], on="Date", how="left")
prices["US10Y_Yield"] = to_number(prices["US10Y_Yield"])
returns = build_daily_returns(prices)
returns["US10Y"] = prices["US10Y_Yield"].diff()                    # change in percentage points
returns["US10Y_t2"] = returns["US10Y"].shift(2)
palladium = to_number(downloaded.set_index("Date").Palladium.reindex(prices.Date)).reset_index(drop=True)
returns["Palladium"] = log_return(palladium)


def ols_out_of_sample(sample, input_cols, needed_cols):
    """Walk-forward OLS on the rows where every `needed_cols` value exists, scored against the historical mean.

    Passing the same `needed_cols` with and without an extra input keeps the rows identical, so the two
    R2 values differ only because of the extra input.
    """
    complete = sample.dropna(subset=needed_cols + ["y"]).reset_index(drop=True)
    y = complete.y.values
    n_train = development_size(len(y))
    forecast = walk_forward(LinearRegression(), complete[input_cols].values, y, n_train)
    actual, benchmark = y[n_train:], historical_mean_forecast(y, n_train)
    dm_stat, dm_p = dm_test(actual - forecast, actual - benchmark)
    return dict(Days=len(actual),
                R2_OOS_pct=100 * (1 - ((actual - forecast) ** 2).sum() / ((actual - benchmark) ** 2).sum()),
                Direction_pct=100 * np.mean((forecast > 0) == (actual > 0)), DM_vs_mean=dm_stat, DM_p=dm_p)


def us_yield_granger_p(first_lag):
    """Wald p-value that five lags of the yield change (from `first_lag`) add nothing to five rand lags (HAC)."""
    data = pd.DataFrame({"y": returns.y})
    for k in range(1, 6):
        data[f"y{k}"] = returns.y.shift(k)
    yield_lags = []
    for k in range(first_lag, first_lag + 5):
        data[f"x{k}"] = returns.US10Y.shift(k)
        yield_lags.append(f"x{k}")
    data = data[returns.Date <= DEV_END].dropna()
    fit = sm.OLS(data.y, sm.add_constant(data.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return float(fit.wald_test(" = 0, ".join(yield_lags) + " = 0", scalar=True).pvalue)


# ---------------------------------------------------------------- E2 US 10-year yield
rows = []
for question, main_inputs, extra in (("Same day (OLS)", SAME_DAY_INPUTS, ["US10Y"]),
                                     ("Next day (ARX)", NEXT_DAY_INPUTS, ["US10Y_t2"])):
    needed = main_inputs + extra
    rows.append(dict(Question=question, Inputs="Main", **ols_out_of_sample(returns, main_inputs, needed)))
    rows.append(dict(Question=question, Inputs="Main + US 10-year yield change",
                     **ols_out_of_sample(returns, needed, needed)))
e2 = pd.DataFrame(rows)

full_sample = returns.dropna(subset=SAME_DAY_INPUTS + ["US10Y", "y"])
hac_fit = sm.OLS(full_sample.y, sm.add_constant(full_sample[SAME_DAY_INPUTS + ["US10Y"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
facts = dict(us10y_t=float(hac_fit.tvalues["US10Y"]),
             us10y_1sd_effect_pct=float(hac_fit.params["US10Y"] * full_sample.US10Y.std()),
             granger_p_lags_1_5=us_yield_granger_p(1), granger_p_lags_2_6=us_yield_granger_p(2))
e2.to_csv(OUT / "E2_us_yield.csv", index=False)
pd.Series(facts).to_csv(OUT / "E2_us_yield_facts.csv")

# ---------------------------------------------------------------- E3 palladium, 2010-2025
since_2010 = returns[returns.Date >= "2010-01-01"].reset_index(drop=True)
with_palladium = SAME_DAY_INPUTS + ["Palladium"]
e3 = pd.DataFrame([dict(Inputs="Main, 2010-2025", **ols_out_of_sample(since_2010, SAME_DAY_INPUTS, with_palladium)),
                   dict(Inputs="Main + palladium, 2010-2025",
                        **ols_out_of_sample(since_2010, with_palladium, with_palladium))])
e3.to_csv(OUT / "E3_palladium.csv", index=False)

# ---------------------------------------------------------------- summary
lines = ["# Extra checks on the choice of inputs", "",
         "**E1. Excluded commodities** (merged download file, rand fix days)", "", e1.round(1).to_markdown(index=False), "",
         "**E2. US 10-year Treasury yield** (daily change, percentage points)", "", e2.round(3).to_markdown(index=False), "",
         "**E3. Palladium, 2010-2025** (same-day OLS, same rows)", "", e3.round(3).to_markdown(index=False), "",
         f"Full-sample same-day OLS (Newey-West): t = {facts['us10y_t']:.2f}, one-standard-deviation effect "
         f"{facts['us10y_1sd_effect_pct']:.3f}% on USD/ZAR. Granger, development period: lags 1-5 p = "
         f"{facts['granger_p_lags_1_5']:.2f}, lags 2-6 p = {facts['granger_p_lags_2_6']:.2f}."]
(OUT / "extra_checks_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
