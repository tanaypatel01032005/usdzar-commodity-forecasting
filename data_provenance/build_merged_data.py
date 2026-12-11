"""
build_merged_data.py  —  Stage -1 of the pipeline: from the downloaded price files to the merged input file
==========================================================================================================
Rebuilds data/processed/merged_raw_with_macro_original.csv (the file Stage 0, fix_data.py, starts from) from the
files as downloaded, and checks that every series the study uses is identical to it, value for value.

Sources (all downloaded by the authors from Investing.com and Yahoo Finance; see data/raw_downloads/):
  _usd_zar.csv                 USD/ZAR noon buying rate (FRED series DEXSFUS)
  1_*.csv ... 31_*.csv         one file per commodity, as downloaded (Investing.com or Yahoo Finance)
  appended_columns_jul2026.csv 11 series (incl. WTI and rhodium) that were added to the merged file in July 2026
                               without their download files being kept; they are taken from the merged file as is
  macro_raw.csv                US dollar index (DX-Y.NYB), VIX (^VIX) and US 10-year yield (^TNX) daily closes from
                               Yahoo Finance, written by original_scripts/fetch_macro_data.py (needs internet access);
                               that script carries a level forward on US holidays (never more than 3 days in a row)

Steps (as in original_scripts/merge_raw_data.py and the join cell of the project's final_unified_pipeline notebook)
  1. Monday-Friday calendar, 1 Jan 2000 - 31 Dec 2025.
  2. Left-join USD/ZAR, then each numbered file in numeric order, taking its 'Price' column (or its only column).
     Dates are parsed in the file's own format, commas are removed, the first of any repeated date is kept.
     Nothing is filled or interpolated.
  3. Append the 11 later series.
  4. Left-join DXY, VIX and US10Y_Yield from macro_raw.csv.

    python data_provenance/build_merged_data.py
Output: data/processed/merged_raw_with_macro_rebuilt.csv and data/reference/rebuild_check.csv (pass/fail per series).
The rebuilt file is for checking only; the study reads merged_raw_with_macro_original.csv.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_downloads"
OUT = ROOT / "data" / "processed" / "merged_raw_with_macro_rebuilt.csv"
USED = ROOT / "data" / "processed" / "merged_raw_with_macro_original.csv"


def parse_dates(text):
    """Dates in each file's own format (the downloads use four different ones); the first format that fits wins."""
    for date_format in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return pd.to_datetime(text, format=date_format)
        except (ValueError, TypeError):
            pass
    return pd.to_datetime(text)


def to_number(column):
    """Prices as numbers: thousands separators and % signs removed; anything else unreadable becomes missing."""
    if not pd.api.types.is_numeric_dtype(column):          # text columns (object or pandas string dtype)
        column = column.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(column, errors="coerce")


# ---------------------------------------------------------------- 1. weekday calendar, 2. USD/ZAR
merged = pd.DataFrame({"Date": pd.bdate_range("2000-01-01", "2025-12-31", freq="B").normalize()})
rand = pd.read_csv(RAW / "_usd_zar.csv")
rand = rand.iloc[:, :2].set_axis(["Date", "usd_zar"], axis=1)
rand["Date"], rand["usd_zar"] = parse_dates(rand.Date).dt.normalize(), to_number(rand.usd_zar)
merged = merged.merge(rand, on="Date", how="left")

# ---------------------------------------------------------------- 2. each numbered commodity file, in numeric order
NUMBERED_FILE = re.compile(r"^(\d+)_(.+)\.csv$", re.IGNORECASE)              # e.g. "3_Gold.csv"
commodity_files = sorted((f for f in RAW.iterdir() if NUMBERED_FILE.match(f.name)),
                         key=lambda f: int(NUMBERED_FILE.match(f.name).group(1)))
for path in commodity_files:
    series_name = NUMBERED_FILE.match(path.name).group(2).replace(" ", "_").strip("_")
    download = pd.read_csv(path, low_memory=False)
    date_col = next((c for c in download.columns if "date" in c.lower()), download.columns[0])
    value_cols = [c for c in download.columns if c != date_col]
    price_col = (value_cols[0] if len(value_cols) == 1
                 else next((c for c in value_cols if c.strip().lower() == "price"), value_cols[0]))
    series = download[[date_col, price_col]].set_axis(["Date", series_name], axis=1)
    series["Date"], series[series_name] = parse_dates(series.Date).dt.normalize(), to_number(series[series_name])
    merged = merged.merge(series.drop_duplicates(subset="Date", keep="first"), on="Date", how="left")

# ---------------------------------------------------------------- 3. the later series, 4. dollar index, VIX, US yield
later_series = pd.read_csv(RAW / "appended_columns_jul2026.csv", parse_dates=["Date"])
merged = merged.merge(later_series, on="Date", how="left")
macro = pd.read_csv(RAW / "macro_raw.csv", parse_dates=["Date"])[["Date", "DXY", "VIX", "US10Y_Yield"]]
merged = merged.merge(macro, on="Date", how="left")
merged["Date"] = merged.Date.dt.strftime("%Y-%m-%d")
OUT.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(OUT, index=False)

# ---------------------------------------------------------------- check against the file used in the study
# The nine series the study uses must match exactly (to CSV rounding). Four unused series (nickel, lead, tin,
# aluminium) cannot match: their download files in data/raw_downloads were replaced by shorter downloads after the
# merged file was built (the merged file has nickel from 2000, the current download starts in 2008).
STUDY = ["usd_zar", "platinum", "Gold", "Silver", "US_Copper", "Brent_Oil", "WTI Crude Oil", "DXY", "VIX"]
KNOWN = ["Nickel", "Lead", "Tin", "Aluminium"]
used = pd.read_csv(USED)
used_values = used.drop(columns="Date").apply(lambda c: pd.to_numeric(c.astype(str).str.replace(",", ""), errors="coerce"))
rebuilt_values = merged.drop(columns="Date").apply(lambda c: pd.to_numeric(c.astype(str).str.replace(",", ""), errors="coerce"))
gaps = (used_values.isna() != rebuilt_values.isna()).sum()                      # days missing in only one file
largest_difference = (np.abs(used_values - rebuilt_values) / np.abs(used_values)).max().fillna(0)
rows = pd.DataFrame({"same_missing_pattern": gaps == 0, "max_relative_difference": largest_difference})
rows.to_csv(ROOT / "data" / "reference" / "rebuild_check.csv")


def all_match(series_names):
    return bool(rows.loc[series_names, "same_missing_pattern"].all()
                and (rows.loc[series_names, "max_relative_difference"] < 1e-6).all())


study_ok = all_match(STUDY)
others = [c for c in rows.index if c not in STUDY + KNOWN]
others_ok = all_match(others)
ok = list(used.columns) == list(merged.columns) and (used.Date == merged.Date).all() and study_ok and others_ok
print(f"Rebuilt {merged.shape[0]:,} rows x {merged.shape[1]} columns -> {OUT.relative_to(ROOT)}")
print(f"The 9 study series: identical = {study_ok} (largest relative difference "
      f"{rows.loc[STUDY, 'max_relative_difference'].max():.1e}, CSV rounding)")
print(f"The other {len(others)} unused series: identical = {others_ok}")
print("Known differences (unused, download files replaced later): "
      + ", ".join(f"{c} ({int(gaps[c])} days)" for c in KNOWN))
print("CHECK PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
