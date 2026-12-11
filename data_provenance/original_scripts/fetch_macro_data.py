"""
Fetch Macroeconomic Data for USD/ZAR Modeling
=============================================
Fetches DXY, VIX, US 10Y Treasury Yield from Yahoo Finance.
Placeholder stubs for FRED API (Interest Rates, CPI).

All macro data is saved to data/processed/macro/ — completely isolated
from the existing commodity pipeline.
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

MACRO_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "macro"
MACRO_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# YAHOO FINANCE FETCHERS
# ==============================================================================
def fetch_yahoo_series(ticker, name, start="2000-01-01", end="2025-12-31"):
    """Fetch a single series from Yahoo Finance, return as daily DataFrame."""
    import yfinance as yf
    if end is None:
        end = "2025-12-31"
    
    print(f"Fetching {name} ({ticker}) from Yahoo Finance [{start} to {end}]...")
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    
    if data.empty:
        print(f"  WARNING: No data returned for {ticker}")
        return pd.DataFrame()
    
    # Use Close price; flatten MultiIndex if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    df = data[["Close"]].copy()
    df.columns = [name]
    df.index.name = "Date"
    
    # Compute log returns
    df[f"{name}_logret"] = np.log(df[name] / df[name].shift(1))
    
    print(f"  Got {len(df)} rows for {name}")
    return df

def fetch_all_yahoo_macro(start="2000-01-01", end="2025-12-31"):
    """Fetch DXY, VIX, US 10Y Treasury from Yahoo Finance."""
    tickers = {
        "DX-Y.NYB": "DXY",         # US Dollar Index
        "^VIX":     "VIX",          # CBOE Volatility Index
        "^TNX":     "US10Y_Yield",  # US 10-Year Treasury Yield
    }
    
    frames = []
    for ticker, name in tickers.items():
        try:
            df = fetch_yahoo_series(ticker, name, start=start, end=end)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  ERROR fetching {name}: {e}")
    
    if not frames:
        print("ERROR: No macro data could be fetched!")
        return pd.DataFrame()
    
    # Merge all on Date index (outer join to keep max coverage)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f, how="outer")
    
    # Forward-fill only price levels (NOT log returns)
    level_cols = [c for c in merged.columns if "_logret" not in c]
    merged[level_cols] = merged[level_cols].ffill()
    
    # Recompute log returns after ffill to avoid NaN gaps
    for col in level_cols:
        logret_col = f"{col}_logret"
        if logret_col in merged.columns:
            merged[logret_col] = np.log(merged[col] / merged[col].shift(1))
    
    merged = merged.dropna()
    return merged

# ==============================================================================
# FRED API PLACEHOLDER — Requires API key
# ==============================================================================
def fetch_fred_series(series_id, name, api_key=None, start="2000-01-01"):
    """
    PLACEHOLDER: Fetch a series from the FRED API.
    
    To use this function:
    1. Get a free API key from https://fred.stlouisfed.org/docs/api/api_key.html
    2. pip install fredapi
    3. Pass the key as api_key parameter or set FRED_API_KEY env var
    
    Useful series IDs:
    - "FEDFUNDS":  Federal Funds Effective Rate
    - "INTDSRZAM193N": South Africa Discount Rate  
    - "CPIAUCSL": US CPI (All Urban Consumers)
    - "FPCPITOTLZGZAF": South Africa CPI (Annual %)
    - "T10Y2Y": US 10Y-2Y Treasury Spread (recession indicator)
    - "DTWEXBGS": Trade Weighted US Dollar Index (alternative to DXY)
    """
    if api_key is None:
        api_key = os.environ.get("FRED_API_KEY", None)
    
    if api_key is None:
        print(f"  FRED API key not set. Skipping {name} ({series_id}).")
        print(f"  Set FRED_API_KEY env var or pass api_key parameter.")
        return pd.DataFrame()
    
    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)
        data = fred.get_series(series_id, observation_start=start)
        df = pd.DataFrame({name: data})
        df.index.name = "Date"
        print(f"  Fetched {len(df)} rows for {name} from FRED")
        return df
    except ImportError:
        print("  fredapi not installed. Run: pip install fredapi")
        return pd.DataFrame()
    except Exception as e:
        print(f"  ERROR fetching {name} from FRED: {e}")
        return pd.DataFrame()

def fetch_fred_macro(api_key=None):
    """Fetch interest rate and inflation data from FRED (placeholder)."""
    series = {
        "FEDFUNDS": "US_FedFunds_Rate",
        "INTDSRZAM193N": "SA_Discount_Rate",
        "CPIAUCSL": "US_CPI",
        "FPCPITOTLZGZAF": "SA_CPI_Annual",
    }
    
    frames = []
    for series_id, name in series.items():
        df = fetch_fred_series(series_id, name, api_key=api_key)
        if not df.empty:
            frames.append(df)
    
    if not frames:
        return pd.DataFrame()
    
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f, how="outer")
    
    # Monthly data → forward-fill to daily
    merged = merged.ffill()
    return merged

# ==============================================================================
# DERIVED MACRO FEATURES (computed from fetched data)
# ==============================================================================
def compute_macro_features(macro_df):
    """
    Compute economically-motivated features from raw macro data.
    All features use ONLY lagged/historical data — NO future leakage.
    """
    df = macro_df.copy()
    
    # --- DXY features (USD strength) ---
    if "DXY_logret" in df.columns:
        for lag in [1, 2, 3, 5]:
            df[f"DXY_logret_lag_{lag}"] = df["DXY_logret"].shift(lag)
        for w in [5, 10, 21]:
            df[f"DXY_mom_{w}"] = df["DXY_logret"].rolling(w).sum()
            df[f"DXY_vol_{w}"] = df["DXY_logret"].rolling(w).std()
    
    # --- VIX features (risk sentiment) ---
    if "VIX" in df.columns:
        df["VIX_level_lag1"] = df["VIX"].shift(1)
        df["VIX_change_1d"] = df["VIX"].pct_change().shift(1)
        for w in [5, 10, 21]:
            df[f"VIX_ma_{w}"] = df["VIX"].shift(1).rolling(w).mean()
        # VIX regime: above/below 20 (fear threshold)
        df["VIX_high_regime"] = (df["VIX"].shift(1) > 20).astype(float)
        # VIX term structure proxy: short MA vs long MA
        if "VIX_ma_5" in df.columns and "VIX_ma_21" in df.columns:
            df["VIX_term_structure"] = df["VIX_ma_5"] / (df["VIX_ma_21"] + 1e-8)
    
    # --- US 10Y Yield features (monetary conditions) ---
    if "US10Y_Yield_logret" in df.columns:
        for lag in [1, 2, 5]:
            df[f"US10Y_logret_lag_{lag}"] = df["US10Y_Yield_logret"].shift(lag)
        for w in [5, 10, 21]:
            df[f"US10Y_mom_{w}"] = df["US10Y_Yield_logret"].rolling(w).sum()
    
    if "US10Y_Yield" in df.columns:
        df["US10Y_level_lag1"] = df["US10Y_Yield"].shift(1)
        # Yield change regime
        df["US10Y_rising"] = (df["US10Y_Yield"].diff().shift(1) > 0).astype(float)
    
    # --- Interest rate differential (if FRED data available) ---
    if "SA_Discount_Rate" in df.columns and "US_FedFunds_Rate" in df.columns:
        df["Rate_Differential"] = df["SA_Discount_Rate"] - df["US_FedFunds_Rate"]
        df["Rate_Diff_change"] = df["Rate_Differential"].diff().shift(1)
    
    # --- Cross-asset interactions (DXY × VIX) ---
    if "DXY_logret" in df.columns and "VIX_change_1d" in df.columns:
        df["DXY_VIX_interaction"] = df["DXY_logret"].shift(1) * df["VIX_change_1d"]
    
    # Drop raw level columns (keep only derived features + log returns)
    drop_cols = [c for c in ["DXY", "VIX", "US10Y_Yield"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    
    return df.dropna()

# ==============================================================================
# MAIN: Fetch, compute, and save
# ==============================================================================
def main():
    print("=" * 70)
    print("  MACRO DATA PIPELINE — Isolated from main project data")
    print("=" * 70)
    
    # 1. Fetch Yahoo Finance data
    yahoo_macro = fetch_all_yahoo_macro(start="1999-06-01")
    
    if yahoo_macro.empty:
        print("FATAL: Could not fetch any Yahoo Finance data. Aborting.")
        return
    
    # 2. Try FRED data (will skip if no API key)
    fred_macro = fetch_fred_macro()
    
    # 3. Merge Yahoo + FRED
    if not fred_macro.empty:
        macro_raw = yahoo_macro.join(fred_macro, how="left")
        macro_raw = macro_raw.ffill()
    else:
        macro_raw = yahoo_macro
    
    # Save raw macro data
    raw_path = MACRO_DATA_DIR / "macro_raw.csv"
    macro_raw.to_csv(raw_path)
    print(f"\nSaved raw macro data to {raw_path} ({len(macro_raw)} rows)")
    
    # 4. Compute derived features
    macro_features = compute_macro_features(macro_raw)
    
    feat_path = MACRO_DATA_DIR / "macro_features.csv"
    macro_features.to_csv(feat_path)
    print(f"Saved macro features to {feat_path} ({len(macro_features)} rows, {len(macro_features.columns)} features)")
    print(f"Feature columns: {list(macro_features.columns)}")
    
    print("\n[SUCCESS] Macro data pipeline complete. Files saved to data/processed/macro/")

if __name__ == "__main__":
    main()
