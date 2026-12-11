# USD/ZAR and commodity prices — research package

## How the pipeline fits together
```
run_pipeline.py                  ← one command runs everything, in order
 ├─ Stage -1 data_provenance/build_merged_data.py  rebuilds the merged input from the downloads and checks it → data/reference/rebuild_check.csv
 ├─ Stage 0  fix_data.py                    documented data preparation   → data/processed/, data/reference/data_audit.csv
 ├─ Stage 1  eda_and_tests.py              data description and tests    → outputs_eda/
 ├─ Stage 2  estimation_and_evaluation.py   (MAIN)    Q1 next-day direction, Q2 next-day volatility, Q3 same-day link → outputs_v2/
 ├─ Stage 3  feature_engineering_test.py   robustness: engineered + fractionally differenced features, next day → outputs_fe/
 ├─ Stage 4  robustness.py                 robustness: data, alignment, commodity summary, variance losses, SPA → outputs_rob/
 ├─ Stage 5  second_window.py              earlier test window, 2015-2021 → outputs_rob/W_*
 ├─ Stage 6  extra_checks.py               excluded commodities' data quality; US 10-year yield → outputs_rob/E*
 └─ PAPER_RESULTS.md                       all stage summaries combined, in paper order

shared.py                        ← settings, variable lists, data loading, walk-forward and tests, used by every stage
```
`shared.py` is the single source of truth. The commodity list (`COMMODITIES`), the input lists for each question (`SAME_DAY_INPUTS`, `NEXT_DAY_INPUTS`), the train/test split, refit interval, seed, HAC lags, the data loading (`load_fix_day_prices`, `build_daily_returns`), the walk-forward loop and the Pesaran–Timmermann, Diebold–Mariano and Benjamini–Hochberg tests are defined only there, and every stage imports them, so changing a setting there changes it everywhere. Each script opens with a docstring saying what it does, which paper section it feeds and which files it writes, and the main pipeline is split into one function per question (`run_next_day_question`, `run_volatility_question`, `run_same_day_question`).

## Data access
This repository ships the code, the data-preparation rules and the provenance log, but not the raw price downloads themselves: the commodity, dollar-index and VIX series come from Investing.com and Yahoo Finance, and their terms of use do not allow redistributing the downloaded files. To run the pipeline from scratch:

1. Download the series listed in `data_provenance/original_scripts/` (tickers and sources are documented there and in Data provenance, below). `fetch_macro_data.py` pulls the dollar index, VIX and US 10-year yield from Yahoo Finance directly; the commodity series and USD/ZAR need to be downloaded by hand from Investing.com, Yahoo Finance and FRED (series DEXSFUS) respectively, using the exact tickers and date range (3 January 2000 – 31 December 2025) given in the paper's Table 1 and in `data/reference/data_audit.csv`.
2. Place the downloaded files under `data/raw_downloads/` using the same filenames the scripts expect (see `original_scripts/merge_raw_data.py`).
3. Run `data_provenance/build_merged_data.py` to rebuild `data/processed/merged_raw_with_macro.csv` and check it against the provenance log.

USD/ZAR is only available publicly (FRED), so it can be redistributed; it is **not** included here to keep the repository to code and documentation, but it needs no special permission to re-download.

## Run
```
pip install numpy pandas scipy statsmodels scikit-learn xgboost lightgbm arch matplotlib torch tabulate
python run_pipeline.py                    # full study (after the data steps above)
python run_pipeline.py --stages eda,fe    # only some stages (existing outputs are reused in the report)
python run_pipeline.py --quick            # ~7 min wiring test; writes to *_quick folders, never overwrites results
```
Each script can also be run on its own. If a stage fails, the run stops and the error is in `logs/<stage>.log`.
Input: `data/processed/merged_raw_with_macro.csv`, built by Stage 0 from the merged download file (see Data access and Data provenance). USD/ZAR is the New York Fed noon fix; commodity, dollar index and VIX values are daily closes.

## What goes where in the paper

| Paper section | File |
|---|---|
| Data | `outputs_eda/tables/T1_data_coverage.csv`, `figures/F1_price_levels.png` |
| Descriptive statistics | `T2_descriptive_statistics.csv` |
| Stationarity (ADF, KPSS) | `T3_stationarity.csv` |
| Why direction is hard but size is not | `T4_serial_dependence_and_volatility_clustering.csv`, `figures/F2_autocorrelation.png` |
| Same-day correlations | `figures/F3_correlation_heatmap.png` |
| Granger causality (standard, timing-matched, reverse) and lag-by-lag split | `T5_granger_causality.csv`, `T5b_granger_lag_coefficients.csv` |
| Cointegration (Engle–Granger, Johansen) | `T6_cointegration_*.csv` |
| Q1 next-day direction | `outputs_v2/partC_*`, `fig4` |
| Q2 next-day volatility | `outputs_v2/partD_*`, `fig5`, `fig6`, `outputs_rob/R5_variance_forecasts.csv` |
| Q3 same-day relationship | `outputs_v2/partB_*`, `fig1`–`fig3`, `fig7` |
| Robustness: engineered and fractionally differenced features, next day (Table S5) | `outputs_fe/tables/FE1_results.csv`, `figures/FE_F1_direction_accuracy.png` |
| Next-day variance on MSE and QLIKE, EWMA benchmark, model confidence set | `outputs_rob/R5_variance_forecasts.csv` |
| Robustness: winsorising, roll window, previous-day inputs, commodity principal component, SPA, same-day PT | `outputs_rob/R1`–`R4`, `R6*` |
| Earlier test window, 2015-2021 (Section 7.5, Table S7) | `outputs_rob/W_second_window_*.csv` |
| Appendix: tuned settings | `outputs_fe/tables/FE2_tuned_hyperparameters.csv` |

Each folder also has a short summary (`eda_summary.md`, `results_summary.md`, `fe_summary.md`).

## Main findings in plain English
- **Sample:** one sample, 2000–2025: the USD/ZAR noon fix, six commodities with daily prices for the whole period (platinum, gold, silver, copper, Brent, WTI), the US dollar index and the VIX.
- **Same day:** commodities, the dollar index and VIX explain about 30% of the out-of-sample variance of the rand's daily move and match its direction on about 72% of days. This is a relationship, not a forecast. It holds with winsorised inputs, without the roll window, with previous-day inputs added, and with a single commodity principal component instead of the six commodities.
- **Next day, direction:** no model or rule beats "always predict the more common direction"; Hansen's SPA test does not reject (p = 0.20). Technical features and fractionally differenced price levels don't help either.
- **Granger:** no commodity has a lagged effect in any version. In the standard test (lags 1–5) the dollar index and VIX are significant after BH adjustment (p = 0.045), but only through lag 1, whose close is set after the noon fix; lags 2–5 add nothing, and the lags 2–6 version is far from significant.
- **Next day, size:** volatility clusters, so next-day variance beats a constant by a wide margin, but in the main window no model beats a simple EWMA under MSE or QLIKE.
- **Earlier test window (2015-2021, trained on data before 2015):** same-day OLS R² 21.8% (30.2% in the main window), commodities again add about 5 points over the dollar and VIX; next-day direction again at chance. Variance: the gain over a constant is much smaller, and GARCH models beat EWMA by a small but significant margin (QLIKE 0.011-0.014 lower, p_BH = 0.023), in every year, not only 2020. Tuned ML models are not re-run here because their settings were chosen on data that overlaps this window.

## Data provenance (Stage -1)
All prices were downloaded by the authors from Investing.com and Yahoo Finance (USD/ZAR from FRED). All series were downloaded on 30 July 2026. The downloaded files are not redistributed here (see Data access, above); once placed under `data/raw_downloads/` with the filenames below, the pipeline reproduces the study exactly:
- `_usd_zar.csv` and `1_*.csv` … `31_*.csv`: one file per series. Platinum, gold, silver and Brent are continuous front-month futures prices from Investing.com and Yahoo Finance; copper (HG=F) and WTI (CL=F) are Yahoo Finance series.
- `macro_raw.csv`: dollar index (DX-Y.NYB), VIX (^VIX) and US 10-year yield (^TNX) from Yahoo Finance, written by `data_provenance/original_scripts/fetch_macro_data.py` (needs internet).
- `appended_columns_jul2026.csv`: 11 series, including WTI and rhodium, that were added to the merged file in July 2026; their download files were not kept, so they are taken from the merged file.

`data_provenance/build_merged_data.py` repeats the original merge (`original_scripts/merge_raw_data.py` plus the join of the macro series): a Monday–Friday calendar, each file's `Price` column, nothing filled. It checks the rebuilt file against `data/reference/rebuild_check.csv`, the audit log kept from the authors' own rebuild. Every series the study uses was identical (to CSV rounding) when this was last run. Four unused series (nickel, lead, tin, aluminium) differed because their download files were later replaced by shorter downloads. The check only reports; it changes nothing.

The original project's own preprocessing (`Preprocess.py`) and feature engineering (`feature_engineering.py`) are not used: the first replaces whole series with Kalman-filtered values and fills gaps by interpolation (which uses the next price); the second uses same-day closes, a 5-day overlapping target and a VIX beta estimated on the full sample.

## Data note
Stage 0 (`fix_data.py`) applies explicit rules and logs every change (date, series and rule) in `data/reference/data_audit.csv`; the old/new price values themselves are not published here, for the same redistribution reason as the raw downloads:
- **Copper:** the supplied column mixed two price series (481 days with >15% jumps that reversed); replaced with Yahoo Finance COMEX copper (HG=F, `data/raw_yahoo/`).
- **Bad prices:** platinum 24–26 April 2000 is removed by hand. An automatic check (a price that jumps >15% and reverses >15% to within 3% of its earlier level) finds no other bad price. No prices from other sources are spliced in.
- **Exchange-closed days** (NYSE holidays for US-traded contracts; England bank holidays for Brent; `data/reference/market_closures.csv`): the last traded price is carried forward (at most 4 days).
- **Roll window:** `roll_day` marks the first fix day of each month; the robustness stage drops the last two and first two fix days of each month for every futures series.
- Stage 0 writes only the series used in the study.

**Timing:** every series is priced after the 12:00 New York fix — COMEX/NYMEX metals (12:58–13:30 ET), crude oil (14:30 ET), dollar index and VIX closes. See the paper's Table 1.

The original file, `data/processed/merged_raw_with_macro_original.csv`, is not included in this repository for the same reason as the raw downloads (Investing.com and Yahoo Finance data may not be redistributed); it is rebuilt by Stage -1 once the raw files are in place.

## Other limitations
- The main test period was looked at during development, and only two test windows are used; SPA and model confidence sets guard against model search but not against the researchers' own choices.
- Coal and iron ore, two large exports, are not included: their daily prices start only in 2008 and 2010.
- Yahoo metals and oil are unadjusted front-month contracts; dropping the whole roll window leaves results unchanged.
- Daily data only.
