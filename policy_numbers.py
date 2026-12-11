"""
policy_numbers.py  —  Same-day co-movement of USD/ZAR with platinum and copper (Resources Policy version, Section 8.2)
=====================================================================================================================
A simple regression of the daily USD/ZAR return on one metal's same-day return, over the full sample (every day on
which both returns exist). It gives the plain "a 1% fall in the metal goes with an x% weaker rand" figure.
The partial effects, holding the dollar index and the VIX fixed, are in the main HAC table (Stage 2).

    python policy_numbers.py                                       (from the research package folder)
    RESULTS_DIR=/path/to/research_package python policy_numbers.py (from anywhere else)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(os.environ.get("RESULTS_DIR", Path(__file__).resolve().parent))
sys.path.insert(0, str(PACKAGE))
from shared import load_fix_day_prices, log_return  # noqa: E402  (needs the package folder on the path first)

prices = load_fix_day_prices(PACKAGE / "data" / "processed" / "merged_raw_with_macro.csv")
rand_return = log_return(prices["usd_zar"])

for column, metal in (("platinum", "Platinum"), ("US_Copper", "Copper")):
    pair = pd.DataFrame({"rand": rand_return, "metal": log_return(prices[column])}).dropna()
    slope = np.polyfit(pair.metal, pair.rand, 1)[0]              # rand % change per 1% change in the metal
    print(f"{metal}: simple same-day beta {slope:.3f} (n={len(pair)}); a 1% fall in {metal.lower()} goes with a "
          f"{abs(slope):.2f}% weaker rand")
