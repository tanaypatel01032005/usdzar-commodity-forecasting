"""
fix_data.py  —  Stage 0 of the pipeline: documented data preparation
=====================================================================
The study uses one sample: the USD/ZAR noon fix, six commodities (platinum, gold, silver, copper, Brent, WTI),
the US dollar index and the VIX. Every change below is rule-based and logged to data/reference/data_audit.csv.

1. Copper. The copper column (US_Copper) of the supplied file mixes two price series (481 fix days with a jump
   of more than 15% that reverses the next day). It is replaced with the COMEX copper front-month continuous
   contract (Yahoo Finance HG=F, daily close, USD per lb).
2. Bad prices. Platinum on 24-26 April 2000 (+13%, +32%, -57%, then back to its earlier level) is removed by hand.
   An automatic check then removes any price that jumps by more than 15% (log) and is reversed by more than 15%
   the next day, returning to within 3% of the earlier price. Real crisis-day reversals (Brent 18 Mar 2020,
   WTI 22 Sep 2008) fall below the threshold.
3. Exchange closures. When a commodity's exchange is shut (NYSE holidays for US-traded contracts, England bank
   holidays for Brent) but the rand is quoted, the last traded price is carried forward (at most 4 consecutive
   days); the return on such a day is zero. The number of forward-filled days is logged.
4. Roll window. Column `roll_day` marks the first fix day of each month; the robustness stage uses it to drop the
   last two and first two fix days of each month for every futures series.

Nothing else is changed: no interpolation, no filling of other gaps.

    python fix_data.py

Inputs : data/processed/merged_raw_with_macro_original.csv   (the merged download file; never modified)
         data/raw_yahoo/HG_F_yahoo_daily_close.csv            (Yahoo Finance HG=F, 30 Aug 2000 - 31 Dec 2025)
         data/reference/market_closures.csv                    (exchange holidays, from the `holidays` package)
Output : data/processed/merged_raw_with_macro.csv             (the file every later stage reads; only the
                                                               series used in the study)
         data/reference/data_audit.csv                         (every value changed, with the rule that changed it)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ORIGINAL_FILE = ROOT / "data" / "processed" / "merged_raw_with_macro_original.csv"
COPPER_FILE = ROOT / "data" / "raw_yahoo" / "HG_F_yahoo_daily_close.csv"
CLOSURES_FILE = ROOT / "data" / "reference" / "market_closures.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "merged_raw_with_macro.csv"
AUDIT_FILE = ROOT / "data" / "reference" / "data_audit.csv"

SPIKE_SIZE = np.log(1.15)          # bad-tick rule: a jump of more than 15% ...
RETURN_BAND = np.log(1.03)         # ... reversed next day to within 3% of the earlier price
# A two-day bad patch the one-price rule cannot catch: 497.8 -> 565.3 -> 775.0 -> 438.1 -> 462.1 -> 500.0
REMOVE_BY_HAND = {"platinum": ["2000-04-24", "2000-04-25", "2000-04-26"]}
MAX_CARRY_DAYS = 4                 # longest closure in the sample: NYSE 11-14 Sep 2001
PRICE_COLUMNS = ["platinum", "Gold", "Silver", "US_Copper", "Brent_Oil", "WTI Crude Oil", "DXY", "VIX"]
# Holiday calendar of each price: "US" = NYSE holidays, "UK" = England bank holidays plus NYSE holidays
VENUE = {"Gold": "US", "Silver": "US", "US_Copper": "US", "platinum": "US", "WTI Crude Oil": "US",
         "DXY": "US", "VIX": "US", "Brent_Oil": "UK"}


def to_number(column):
    """Strip thousands separators and convert to float (text that is not a number becomes missing)."""
    return pd.to_numeric(column.astype(str).str.replace(",", "", regex=False), errors="coerce")


prices = pd.read_csv(ORIGINAL_FILE)
dates = pd.to_datetime(prices["Date"])
for col in PRICE_COLUMNS:
    prices[col] = to_number(prices[col])
audit_log = []


def record_change(col, changed_rows, rule, new_values=None):
    """Add one audit-log line per changed value: date, series, rule, old value and new value."""
    for i in np.where(changed_rows)[0]:
        audit_log.append(dict(Date=dates[i].date(), Series=col, Rule=rule, Old=prices.at[i, col],
                              New=(np.nan if new_values is None else new_values[i])))


# ---------------------------------------------------------------- 1. replace copper
yahoo_copper = pd.read_csv(COPPER_FILE, parse_dates=["Date"]).set_index("Date")["HG_F_close_usd_per_lb"]
n_before = prices["US_Copper"].notna().sum()
prices["US_Copper"] = dates.map(yahoo_copper).values
print(f"1. US_Copper replaced: {n_before:,} original values -> {prices['US_Copper'].notna().sum():,} Yahoo HG=F closes.")

# ---------------------------------------------------------------- 2. bad prices: by hand, then the automatic check
for col, bad_dates in REMOVE_BY_HAND.items():
    bad_rows = dates.isin(pd.to_datetime(bad_dates)) & prices[col].notna()
    record_change(col, bad_rows, "bad prices removed by hand")
    prices.loc[bad_rows, col] = np.nan
    print(f"2. {col}: removed {int(bad_rows.sum())} bad prices by hand ({bad_dates[0]} to {bad_dates[-1]}).")

for col in PRICE_COLUMNS:
    observed = prices[col].dropna()
    if col == "VIX" or len(observed) < 3:            # the VIX is an index, not a traded price
        continue
    log_price = np.log(observed.where(observed > 0))
    jump_in = log_price.diff()                                   # move into the suspect price
    jump_out = log_price.shift(-1) - log_price                   # move out of it the next day
    net_move = log_price.shift(-1) - log_price.shift(1)          # day before -> day after
    is_bad_tick = ((jump_in.abs() > SPIKE_SIZE) & (jump_out.abs() > SPIKE_SIZE)
                   & (np.sign(jump_in) != np.sign(jump_out)) & (net_move.abs() < RETURN_BAND))
    bad_rows = prices.index.isin(is_bad_tick[is_bad_tick].index)
    if bad_rows.any():
        record_change(col, bad_rows, "isolated bad tick")
        prices.loc[bad_rows, col] = np.nan
        print(f"2. {col}: removed {int(bad_rows.sum())} isolated bad ticks.")

# ---------------------------------------------------------------- 3. carry the last price over exchange closures
closures = pd.read_csv(CLOSURES_FILE, parse_dates=["Date"])
closed_days = {"US": set(closures.loc[closures.calendar == "NYSE", "Date"]), "UK": set(closures["Date"])}
is_fix_day = to_number(prices["usd_zar"]).notna()                # rows the pipeline uses (rand quoted)
for col, venue in VENUE.items():
    series = prices[col].copy()
    last_observed = series.last_valid_index()
    carried = series.ffill(limit=MAX_CARRY_DAYS)
    fill_rows = series.isna() & carried.notna() & dates.isin(closed_days[venue]) & (prices.index <= last_observed)
    record_change(col, fill_rows & is_fix_day, "exchange closed: last traded price", carried.values)
    series[fill_rows] = carried[fill_rows]
    prices[col] = series
    in_span = (prices.index >= series.first_valid_index()) & (prices.index <= last_observed) & is_fix_day
    print(f"3. {col:15s} forward-filled {int((fill_rows & is_fix_day).sum()):3d} closure days | "
          f"still missing on rand days inside its span: {int((series.isna() & in_span).sum())}")

# ---------------------------------------------------------------- 4. roll-window flag (first fix day of each month)
fix_dates = dates.where(is_fix_day)
month = fix_dates.dt.to_period("M")
first_fix_of_month = is_fix_day & (month != month.where(is_fix_day).ffill().shift(1))
prices["roll_day"] = first_fix_of_month.astype(int)
print(f"4. roll_day flags {int(first_fix_of_month.sum())} fix days (first fix day of each month).")

# ---------------------------------------------------------------- save
prices = prices[["Date", "usd_zar"] + PRICE_COLUMNS + ["roll_day"]]          # only the series used in the study
prices.to_csv(OUTPUT_FILE, index=False)
pd.DataFrame(audit_log).to_csv(AUDIT_FILE, index=False)
print(f"Wrote {OUTPUT_FILE.relative_to(ROOT)} and {AUDIT_FILE.relative_to(ROOT)} ({len(audit_log):,} logged changes)")
