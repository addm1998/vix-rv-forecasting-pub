# Does the VIX Forecast Stock-Market Volatility Better than GARCH Models?

*ECON 5371 Time Series Analysis and Forecasting, UTEP, Fall 2026. Research project.*

## Question and headline findings
The VIX is the stock market's own forecast of how volatile the S&P 500 will be over the next 30 days, read from option prices. This project asks whether that market forecast predicts the volatility that actually follows (the realized volatility of S&P 500 returns over the next 21 trading days) more accurately, out of sample, than statistical models that only look at past returns: GARCH, GJR-GARCH and EGARCH (with an AR(1) mean) and the HAR-RV model of realized volatility. Because the VIX and GJR-GARCH turn out to carry partly different information, it then tests whether a real-time combination of the two beats both. It also asks whether the VIX's systematic overshoot (the *variance risk premium*) is predictable and can be removed, and whether the forecast ranking changes between calm and stressed market regimes (two-state Markov regime-switching model).

The results, with every table and figure, are in the paper and on the dashboard:

- **Live dashboard:** https://addm1998.github.io/vix-rv-forecasting-pub/
- **Paper:** [`paper/draft_v2.pdf`](paper/draft_v2.pdf) (bibliography: [`paper/references.bib`](paper/references.bib))
- **Slides:** [`presentation/main.pdf`](presentation/main.pdf)

## Data sources
| Series | Provider | URL / access | Frequency |
|---|---|---|---|
| VIX daily close (`VIXCLS`) | Cboe, via FRED (St. Louis Fed) | https://fred.stlouisfed.org/series/VIXCLS | Daily |
| S&P 500 daily OHLC (`^GSPC`) | S&P Dow Jones Indices, via Yahoo Finance (`yfinance`) | https://finance.yahoo.com/quote/%5EGSPC/history/ | Daily |
| NBER recession indicator (`USREC`) | FRED (St. Louis Fed) | https://fred.stlouisfed.org/series/USREC | Monthly |

No API keys are required. `code/01_data_memo.py` downloads all files into `data/raw/` and records URLs, retrieval time and SHA-256 hashes in `data/raw/download_log.json`. The files in `data/raw/` are the exact vintage used in the paper (retrieved October 2, 2026, sample ending September 30, 2026); the script reuses them unless `FORCE_DOWNLOAD = True`. Scripts 02–05 never touch the internet and never modify `data/raw/`.

**Data note.** The raw files are included only so that the results can be reproduced exactly. The VIX is a Cboe index distributed through FRED, and the S&P 500 prices come from Yahoo Finance; both remain subject to their providers' terms of use, and the code in this repository does not grant any right to redistribute the data. Use the provider links above for any use beyond reproducing this study. Re-downloading later may return revised history and change results.

## Requirements
- **Python 3.13** (the committed outputs were produced with Python 3.13.18, recorded as `\pyVersion` in `output/tables/memo_numbers.tex`), with the exact library versions pinned in `requirements.txt`: pandas 3.0.5, numpy 2.5.3, matplotlib 3.11.2, statsmodels 0.15.0, scipy 1.18.1, arch 8.0.0, requests 2.34.2, yfinance 1.7.0 (only needed if the raw data are re-downloaded).
- **Dashboard only:** the [Quarto CLI](https://quarto.org/docs/get-started/) 1.11.9 (installed separately from Python) and the second block of `requirements.txt` (plotly 7.2.0, ipykernel 7.4.0, nbformat 5.11.1, nbclient 0.11.0, pyyaml 6.0.4), which `pip install -r requirements.txt` installs too. With the environment active, `quarto check jupyter` should report its Python.
- No LaTeX installation is needed: the paper and slides are provided as PDFs, and their LaTeX sources are not part of this repository.

## Setup
Create a virtual environment once, from the repository root.

macOS / Linux:
```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check with `python --version` (3.13.x) and `pip list`. Activate the environment in every new shell (`source .venv/bin/activate`, or `.venv\Scripts\Activate.ps1` on Windows). If `python3.13` is missing, install it from https://www.python.org/downloads/, with Homebrew (`brew install python@3.13`), or with conda (`conda create -y -n py313 -c conda-forge --override-channels python=3.13`, then use that environment's `python3.13` to create the `.venv`).

## Replication
From the repository root, with the environment active:
```bash
python code/01_data_memo.py      # about 6 seconds
python code/02_forecasts.py      # about 2 minutes (EGARCH simulation forecasts dominate)
python code/03_evaluation.py     # about 2 seconds
python code/04_extensions.py     # about 15 seconds
python code/05_combination.py    # about 2 seconds
quarto render dashboard/         # about 7-15 seconds -> dashboard/_site/index.html
```
Run times were measured on a Mac with Python 3.13.18 in a fresh virtual environment; the whole pipeline takes about 2.5 minutes. Run the scripts in this order: each one reads files written by the previous one. They can be launched from any working directory; they locate the repository through the `.project-root` marker file. Scripts can also be run cell by cell (`# %%` markers) in Positron or VS Code with the repository root as the workspace.

`code/project_utils.py` and `code/dashboard_utils.py` are not run directly: the first holds the shared definitions (evaluation sample, loss functions, Newey–West standard errors, Diebold–Mariano test, subsample dates, figure style) imported by scripts 02–05; the second holds the loaders, labels and chart style imported by the dashboard.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `code/01_data_memo.py` | internet (only if `data/raw/` files are missing) or `data/raw/*` | `data/raw/*` (if missing), `data/clean/daily_panel.csv`, `output/tables/tab_summary_stats.{tex,csv}`, `output/tables/memo_numbers.tex`, `output/figures/fig_raw_series.pdf`, `fig_vix_vs_rv.pdf`, `fig_return_diagnostics.pdf`, `fig_vol_diagnostics.pdf` |
| 2 | `code/02_forecasts.py` | `data/clean/daily_panel.csv`, `data/raw/yahoo_gspc.csv` (read only) | `data/clean/oos_forecasts.csv` (VIX, random-walk, GARCH, GJR, EGARCH and HAR-RV forecasts; main design plus expanding-window, constant-mean and volatility-scale-HAR robustness versions), `output/tables/alignment_checks.csv`, `garch_fit_log.csv`, `garch_nonconverged.csv`, `har_fit_log.csv`, `tab_garch_initial.{tex,csv}`, `tab_garch_paths.{tex,csv}`, `tab_har.{tex,csv}`, `output/figures/fig_garch_params.pdf`, block 02 of `output/tables/results_numbers.tex` |
| 3 | `code/03_evaluation.py` | `data/clean/oos_forecasts.csv` | `data/clean/oos_losses.csv`, `output/tables/tab_oos_losses`, `tab_mz`, `tab_encompassing`, `tab_enc_robust`, `tab_dm`, `tab_subsample`, `tab_subsample_dm`, `tab_robust_expanding`, `tab_robust_mean`, `tab_robust_har`, `tab_mz_nonoverlap` (each `.tex` and `.csv`), `output/figures/fig_oos_forecasts.pdf`, `fig_cum_loss.pdf`, block 03 of `results_numbers.tex` |
| 4 | `code/04_extensions.py` | `data/clean/daily_panel.csv`, `data/clean/oos_forecasts.csv` | `data/clean/oos_extensions.csv`, `output/tables/tab_vrp_predict`, `tab_vrp_losses`, `tab_vrp_subsample`, `tab_regime_params`, `tab_regime_losses` (each `.tex` and `.csv`), `regime_fit_log.csv`, `output/figures/fig_vrp.pdf`, `fig_regimes.pdf`, block 04 of `results_numbers.tex` |
| 5 | `code/05_combination.py` | `data/clean/oos_forecasts.csv` | `data/clean/oos_combination.csv`, `output/tables/tab_combination`, `tab_combination_sub` (each `.tex` and `.csv`), `output/figures/fig_combination.pdf`, block 05 of `results_numbers.tex` |
| 6 | `dashboard/index.qmd` (Quarto; imports `code/dashboard_utils.py`) | `data/clean/*.csv`, `data/raw/fred_usrec.csv`, `output/tables/*.csv`, `output/tables/results_numbers.tex`, `memo_numbers.tex` (read only; nothing is estimated) | `dashboard/_site/index.html` (not committed) |

Every number quoted in the paper is a LaTeX macro from `output/tables/memo_numbers.tex` or `output/tables/results_numbers.tex`, every table body is a `.tex` file from `output/tables/`, and every figure is a PDF from `output/figures/`, so the paper cannot disagree with the code output.

### What "reproducible" means here
1. The raw data are shipped and every random element (the EGARCH simulation forecasts) uses a fixed seed.
2. Every number in `memo_numbers.tex` and `results_numbers.tex` is identical when the scripts are re-run (`\pyVersion` records the interpreter and differs if you use another patch release).
3. The CSV files agree across machines and Python patch versions within a relative tolerance of 1e-8 (round-off in the GARCH optimizer can change the last decimals). A rerun on a clean Python 3.13.18 environment reproduced every CSV and every LaTeX file byte for byte.
   The figure PDFs are regenerated with the same content, but text layout can differ by a pixel or two across machines and every file embeds a creation timestamp, so they are not byte-identical.
4. The dashboard needs the internet only to load plotly.js 4.1.1 from `cdn.plot.ly` when the page is viewed.

### Forecast design (also in the paper's Methodology section)
- Target: annualized realized volatility of S&P 500 daily log returns over the next 21 trading days (`rv21_fwd`, defined in script 01).
- Initial estimation window: the first 2,500 S&P 500 trading days (January 2, 1990 to November 19, 1999). First forecast origin: November 19, 1999; last: August 31, 2026 (6,734 daily origins).
- Window scheme: rolling window of the most recent 2,500 daily returns (main results); expanding window from January 2, 1990 (robustness check, appendix).
- Refit frequency: GARCH-family parameters re-estimated every 21 trading days; between refits the conditional variance is updated daily with fixed parameters. Every fit's convergence flag is checked and logged (`output/tables/garch_nonconverged.csv`).
- GARCH-family models: AR(1) mean, normal innovations, returns in percent (`arch` package). The AR(1) mean was chosen on the initial window only (BIC and Ljung–Box tests); the constant-mean specification is a robustness check. EGARCH multi-step forecasts by simulation (5,000 paths per origin, fixed seed).
- HAR-RV (Corsi 2009): OLS of next-21-day realized variance on 1-, 5- and 22-day averages of daily squared returns; same rolling window and refit frequency, using only training pairs whose target is already observed.
- Forecast combinations of the VIX and GJR-GARCH (script 05), fixed before they were computed: equal weights; a real-time weight on the VIX (in [0, 1], least squares on the 756 most recent known origins); a real-time encompassing regression on the same window.
- Evaluation: MSE and QLIKE on variances; Mincer–Zarnowitz and encompassing regressions with Newey–West (21 lags), plus non-overlapping (levels and logs) and by-subsample encompassing; Diebold–Mariano tests with Newey–West (20 lags), no small-sample correction.
- Regime model: two-state Markov switching model of log VIX, re-estimated every 252 trading days on past data only; forecasting comparisons use filtered (real-time) probabilities.

## Folder structure
```
code/            Python scripts, numbered in run order, plus project_utils.py and dashboard_utils.py
data/raw/        original downloads, unmodified, plus download_log.json (URLs, retrieval time, SHA-256)
data/clean/      processed panel and out-of-sample forecasts, losses and combinations
output/figures/  figures (PDF) generated by the code
output/tables/   tables (LaTeX + CSV) and the two macro files memo_numbers.tex, results_numbers.tex
dashboard/       Quarto dashboard: index.qmd, _quarto.yml, styles.scss, plotly-defer.html
paper/           draft_v2.pdf (the paper) and references.bib
presentation/    main.pdf (slides)
requirements.txt pinned Python libraries
```

## Dashboard
An interactive Quarto dashboard of the main results, at https://addm1998.github.io/vix-rv-forecasting-pub/:
- **Overview:** the answer in one line, three headline numbers with small charts, the findings, and zoomed views of the five stress episodes.
- **Data:** raw and transformed series, the distributions of the VIX and realized volatility, summary statistics.
- **Models:** initial-window GARCH-family estimates, parameter paths across re-estimations, HAR-RV coefficients, convergence.
- **Forecasts:** every forecast against realized volatility, its forecast error (linked zoom), zoomed views of each stress episode that follow the legend, and a forecast-vs-realized scatter for each model.
- **Evaluation:** losses, Diebold–Mariano tests (with a chart of the statistics), cumulative loss by episode, Mincer–Zarnowitz and encompassing regressions, a subsample heatmap, forecast combinations.

It only reads the files written by the scripts above, and its headline numbers come from the same LaTeX macro files as the paper, so the two cannot disagree. Build it locally with `quarto render dashboard/`. The site is published to the `gh-pages` branch with `quarto publish gh-pages dashboard/`. plotly.js is loaded from the official CDN when the page is opened.

## Citation, author and licence
Author: All Diaz. Please cite the paper (`paper/draft_v2.pdf`) and this repository: https://github.com/addm1998/vix-rv-forecasting-pub.

Licence: the code and original text are released under the MIT License (see [`LICENSE`](LICENSE)). The data in `data/raw/` and the data derived from them remain subject to the terms of their providers (see the Data note above).
