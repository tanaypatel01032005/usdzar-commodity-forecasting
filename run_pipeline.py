"""
run_pipeline.py  —  One command for the whole study
====================================================

    python run_pipeline.py                     full run, all stages in order
    python run_pipeline.py --stages eda,fe     only some stages (any outputs already present are reused for the report)
    python run_pipeline.py --quick             smoke test of the wiring (writes to *_quick folders, never overwrites results)

Stages (each one is a separate script; a failure stops the run)
 -1  raw    data_provenance/build_merged_data.py  rebuilds the merged input file from the files as downloaded and
                                                  checks it against the file used (check only; changes nothing)
  0  data   fix_data.py                   documented data preparation (copper, bad prices, closures, roll window)
  1  eda    eda_and_tests.py              data description, stationarity, ARCH, Granger, cointegration -> outputs_eda/
  2  main   estimation_and_evaluation.py             MAIN PIPELINE: Q1 next-day direction, Q2 next-day volatility,
                                          Q3 same-day link -> outputs_v2/
  3  fe     feature_engineering_test.py   robustness: engineered and fractionally differenced features -> outputs_fe/
  4  rob    robustness.py                 robustness: data, alignment, commodity summary, variance losses, SPA -> outputs_rob/
  5  window second_window.py              earlier test window, 2015-2021 (paper Section 7.5, Table S7) -> outputs_rob/
  6  extra  extra_checks.py               excluded commodities' data quality; the US 10-year yield -> outputs_rob/E*

Every stage takes its settings, sample, walk-forward scheme and tests from shared.py, so all stages agree.
After the stages run, the stage summaries are combined into PAPER_RESULTS.md.
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "processed" / "merged_raw_with_macro.csv"

ALL_STAGES = "raw,data,eda,main,fe,rob,window,extra"
# Each stage: (key, script, output folder, title, files that must exist after it runs)
STAGES = [
    ("raw", "data_provenance/build_merged_data.py", "data/reference", "Stage -1 — Rebuild the merged input from the downloads",
     ["rebuild_check.csv"]),
    ("data", "fix_data.py", "data/processed", "Stage 0 — Data preparation",
     ["merged_raw_with_macro.csv"]),
    ("eda", "eda_and_tests.py", "outputs_eda", "Stage 1 — Data description and tests",
     ["eda_summary.md", "tables/T3_stationarity.csv", "tables/T5_granger_causality.csv"]),
    ("main", "estimation_and_evaluation.py", "outputs_v2", "Stage 2 — Main pipeline (Questions 1-3)",
     ["results_summary.md", "partB_sampleA_models.csv", "partC_models.csv", "partD_models.csv"]),
    ("fe", "feature_engineering_test.py", "outputs_fe", "Stage 3 — Robustness: engineered features",
     ["fe_summary.md", "tables/FE1_results.csv"]),
    ("rob", "robustness.py", "outputs_rob", "Stage 4 — Robustness checks",
     ["robustness_summary.md", "R5_variance_forecasts.csv"]),
    ("window", "second_window.py", "outputs_rob", "Stage 5 — Earlier test window (2015-2021)",
     ["W_second_window_summary.md", "W_second_window_variance.csv"]),
    ("extra", "extra_checks.py", "outputs_rob", "Stage 6 — Excluded commodities and the US 10-year yield",
     ["extra_checks_summary.md", "E2_us_yield.csv"]),
]
# The summary file of each stage that goes into the combined report (stages -1 and 0 have none)
SUMMARY_FILE = {"eda": "eda_summary.md", "main": "results_summary.md", "fe": "fe_summary.md",
                "rob": "robustness_summary.md", "window": "W_second_window_summary.md",
                "extra": "extra_checks_summary.md"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=ALL_STAGES, help=f"comma-separated subset of: {ALL_STAGES}")
    ap.add_argument("--quick", action="store_true", help="fast smoke test; writes to *_quick folders")
    args = ap.parse_args()

    chosen = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(chosen) - {s[0] for s in STAGES}
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(sorted(unknown))}. Use {ALL_STAGES}.")
    if not INPUT.exists():
        sys.exit(f"Input data not found: {INPUT}")

    # Every stage reads QUICK from the environment (see shared.py)
    env = dict(os.environ, QUICK="1" if args.quick else "0", PYTHONUNBUFFERED="1")
    sfx = "_quick" if args.quick else ""
    logs = ROOT / f"logs{sfx}"
    logs.mkdir(exist_ok=True)

    # ---- run the chosen stages in order, echoing and logging their output ----
    for key, script, out, title, must in STAGES:
        if key not in chosen:
            continue
        print(f"\n{'=' * 80}\n{title}   ({script})\n{'=' * 80}", flush=True)
        t0 = time.time()
        with open(logs / f"{key}.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, str(ROOT / script)], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        if proc.returncode != 0:
            sys.exit(f"\n{title} FAILED (exit {proc.returncode}). See {logs / (key + '.log')}. Later stages not run.")
        # stages -1 and 0 write to data/ and never use a *_quick folder
        missing = [m for m in must if not (ROOT / (out + (sfx if key not in ("data", "raw") else "")) / m).exists()]
        if missing:
            sys.exit(f"\n{title} finished but expected outputs are missing: {missing}")
        print(f"\n{title}: done in {time.time() - t0:.0f} s", flush=True)

    # ---- combined report, in paper order ----
    parts = [f"# USD/ZAR and commodity prices — combined results{' (QUICK smoke test, not for the paper)' if args.quick else ''}",
             f"*Generated by run_pipeline.py on {datetime.now():%Y-%m-%d %H:%M}. Input: {INPUT.relative_to(ROOT)} (built by Stage 0).*",
             "",
             "> **Data note:** the copper column of the supplied file was corrupted (481 days with >15% moves that reversed "
             "the next day). Stage 0 replaces it with Yahoo Finance COMEX copper (HG=F), removes three bad platinum prices "
             "(April 2000), carries the last traded price over exchange closures and flags the roll window; every "
             "change is logged in data/reference/data_audit.csv (see README). The study uses one sample: six "
             "commodities, the US dollar index and the VIX, 2000-2025.",
             ""]
    for key, script, out, title, _ in STAGES:
        if key not in SUMMARY_FILE:
            continue
        f = ROOT / (out + sfx) / SUMMARY_FILE[key]
        parts.append(f"\n---\n\n## {title}\n")
        if f.exists():
            body = f.read_text(encoding="utf-8").split("\n")
            parts.append("\n".join(l for l in body if not l.startswith("# ")))   # drop the stage's own H1
        else:
            parts.append(f"*Not available — run `python run_pipeline.py --stages {key}`.*")
    report = ROOT / f"PAPER_RESULTS{sfx}.md"
    report.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"\nCombined report: {report.name}\nLogs: {logs.name}/")


if __name__ == "__main__":
    main()
