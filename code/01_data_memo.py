# =============================================================================
# 01_data_memo.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Step 1 of the replication pipeline. This script
#             (1) downloads the raw data from public sources,
#             (2) builds the analysis series (returns, realized volatility,
#                 implied-minus-realized spread, variance risk premium),
#             (3) computes summary statistics and unit-root tests,
#             (4) draws the figures of the raw and transformed series, and
#             (5) writes every number quoted in the data memo to a LaTeX
#                 macro file, so the memo text can never disagree with the
#                 code output.
#
# INPUTS  : Internet access to FRED and Yahoo Finance -- ONLY if the raw files
#           are missing from data/raw/ or FORCE_DOWNLOAD = True. Otherwise the
#           script reads the committed raw files, which is what makes the
#           results reproducible to the decimal.
#
# OUTPUTS : data/raw/fred_vixcls.csv        VIX daily close (FRED, unmodified)
#           data/raw/fred_usrec.csv         NBER recession indicator (FRED)
#           data/raw/yahoo_gspc.csv         S&P 500 daily OHLC (Yahoo Finance)
#           data/raw/download_log.json      URLs, retrieval time, SHA-256 hashes
#           data/clean/daily_panel.csv      analysis panel used downstream
#           output/tables/tab_summary_stats.tex   LaTeX table body (booktabs)
#           output/tables/tab_summary_stats.csv   same table, machine-readable
#           output/tables/memo_numbers.tex        \newcommand macros for the memo
#           output/figures/fig_raw_series.pdf     Figure 1: raw series
#           output/figures/fig_vix_vs_rv.pdf      Figure 2: VIX vs realized vol
#           output/figures/fig_return_diagnostics.pdf  Figure 3: return histogram, Q-Q, ACF
#           output/figures/fig_vol_diagnostics.pdf     Figure 4: VIX histogram, scatter, spread
#
# USAGE   : In Positron, open the repository root as the workspace and run this
#           file cell by cell (the "# %%" markers) or all at once. From a
#           terminal at the repository root:   python code/01_data_memo.py
# =============================================================================

# %% 0. Imports ---------------------------------------------------------------
# Standard library first, then third-party packages. Every third-party package
# is pinned to an exact version in requirements.txt (replicability).
# from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scipy
import statsmodels
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller

# %% 1. Configuration ---------------------------------------------------------
# All analyst choices live here so they are visible in one place and can be
# cited in the paper. Changing one of these changes every downstream result.

# Sample window. VIX (current methodology, back-calculated by Cboe) begins on
# 1990-01-02. The end date is FIXED (not "today") so that a re-download months
# from now still reproduces the same sample.
SAMPLE_START = "1990-01-02"
SAMPLE_END = "2026-09-30"

# S&P 500 prices are downloaded from slightly before SAMPLE_START ("burn-in")
# so that the first return and the first trailing 21-day realized volatility
# are already defined on 1990-01-02.
SPX_DOWNLOAD_START = "1989-11-01"

# Realized-volatility window: 21 trading days ~ the 30 calendar days that the
# VIX looks ahead. 252 trading days per year for annualization.
RV_WINDOW = 21
TRADING_DAYS = 252

# Set to True to re-download even if raw files exist (this overwrites data/raw
# and may change results if the providers revised history).
FORCE_DOWNLOAD = False

# Public data endpoints. FRED's fredgraph.csv endpoint needs no API key.
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}&coed={end}"
YAHOO_TICKER = "^GSPC"
# FRED silently stalls requests that send a browser-like "Mozilla/..." agent
# string, so identify the script plainly instead.
HTTP_HEADERS = {"User-Agent": "python-requests (academic research; ECON-5371 UTEP)"}


def find_project_root(start: Path) -> Path:
    """Return the repository root: the first folder at or above `start`
    that contains the marker file `.project-root`.

    Works both when the file is run as a script (start = folder of this file)
    and when cells are run interactively in Positron (start = working dir).
    """
    for folder in [start, *start.parents]:
        if (folder / ".project-root").exists():
            return folder
    raise FileNotFoundError(
        "Could not find the repository root (.project-root marker). "
        "Open the repository folder as your Positron workspace."
    )


# __file__ does not exist when code is sent to an interactive console,
# so fall back to the current working directory in that case.
try:
    _START_DIR = Path(__file__).resolve().parent
except NameError:
    _START_DIR = Path.cwd()

ROOT = find_project_root(_START_DIR)
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "output" / "figures"
TAB = ROOT / "output" / "tables"
for _folder in (RAW, CLEAN, FIG, TAB):
    _folder.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    "vix": RAW / "fred_vixcls.csv",
    "usrec": RAW / "fred_usrec.csv",
    "spx": RAW / "yahoo_gspc.csv",
}
LOG_FILE = RAW / "download_log.json"

# Plots are shown in Positron's Plots pane when running interactively, but not
# when the file runs as a batch script (which would otherwise block on a window).
# INTERACTIVE = hasattr(sys, "ps1") or "ipykernel" in sys.modules

print(f"Repository root: {ROOT}")


# %% 2. Download raw data (skipped if the raw files already exist) ------------
# Raw files are saved byte-for-byte as received (FRED) or exactly as returned
# by the API (Yahoo), and never edited afterwards: data/raw/ holds the
# original, unmodified downloads.


def sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file, so anyone can verify that the raw
    data they hold is identical to the data used in the paper."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_fred(series_id: str, dest: Path, start: str, end: str) -> dict:
    """Download one FRED series as CSV and save the response unmodified.

    Returns a metadata record (URL, retrieval time) for the download log.
    """
    url = FRED_CSV_URL.format(sid=series_id, start=start, end=end)
    response = requests.get(url, headers=HTTP_HEADERS, timeout=60)
    response.raise_for_status()
    # Guard against HTML error pages being saved as "data".
    first_line = response.text.splitlines()[0].lower()
    if series_id.lower() not in first_line:
        raise ValueError(f"Unexpected FRED response for {series_id}: {first_line[:80]}")
    dest.write_bytes(response.content)
    return {"provider": "FRED, Federal Reserve Bank of St. Louis",
            "series_id": series_id, "url": url}


def download_yahoo(ticker: str, dest: Path, start: str, end: str, tries: int = 3) -> dict:
    """Download daily OHLC prices from Yahoo Finance with yfinance and save
    them exactly as returned (no adjustment, no cleaning).

    Yahoo occasionally rate-limits requests, so the call is retried with a
    pause. yfinance's `end` is exclusive, hence the +1 day.
    """
    import yfinance as yf  # imported here: only needed when downloading

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for attempt in range(1, tries + 1):
        try:
            prices = yf.Ticker(ticker).history(
                start=start, end=end_exclusive, interval="1d",
                auto_adjust=False, actions=False,
            )
            if prices.empty:
                raise ValueError("empty response")
            prices.to_csv(dest)
            return {"provider": "Yahoo Finance via yfinance " + yf.__version__,
                    "series_id": ticker,
                    "url": f"https://finance.yahoo.com/quote/{ticker.replace('^', '%5E')}/history/",
                    "request": {"start": start, "end_exclusive": end_exclusive,
                                "interval": "1d", "auto_adjust": False}}
        except Exception as err:  # network / rate-limit errors
            print(f"  Yahoo attempt {attempt}/{tries} failed: {err}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"Could not download {ticker} from Yahoo Finance.")


need_download = FORCE_DOWNLOAD or not all(p.exists() for p in RAW_FILES.values())

if need_download:
    print("Downloading raw data ...")
    log = {"retrieved_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "files": {}}
    jobs = {
        "vix": lambda: download_fred("VIXCLS", RAW_FILES["vix"], SAMPLE_START, SAMPLE_END),
        # Monthly NBER recession dummy, used only to shade recessions in figures.
        "usrec": lambda: download_fred("USREC", RAW_FILES["usrec"], "1989-01-01", SAMPLE_END),
        "spx": lambda: download_yahoo(YAHOO_TICKER, RAW_FILES["spx"], SPX_DOWNLOAD_START, SAMPLE_END),
    }
    for key, job in jobs.items():
        meta = job()
        meta["file"] = RAW_FILES[key].name
        meta["sha256"] = sha256(RAW_FILES[key])
        log["files"][key] = meta
        print(f"  saved {RAW_FILES[key].name}")
    LOG_FILE.write_text(json.dumps(log, indent=2))
else:
    print("Raw files found in data/raw/ -- using them (set FORCE_DOWNLOAD = True to refresh).")

download_log = json.loads(LOG_FILE.read_text())

# Integrity check: warn if a raw file no longer matches the hash recorded at
# download time (i.e., someone edited data/raw/ by hand).
for key, meta in download_log["files"].items():
    if sha256(RAW_FILES[key]) != meta["sha256"]:
        print(f"WARNING: {RAW_FILES[key].name} differs from the logged download.")


# %% 3. Load raw files into tidy pandas objects -------------------------------


def read_fred(path: Path, series_id: str) -> pd.Series:
    """Read a FRED CSV into a float Series indexed by date.

    FRED marks missing days (market holidays) with '.' or a blank cell; those
    are converted to NaN rather than dropped, so the gaps stay visible.
    """
    df = pd.read_csv(path)
    date_col = df.columns[0]  # 'observation_date' (current) or 'DATE' (older)
    values = pd.to_numeric(df[series_id], errors="coerce").to_numpy()
    return pd.Series(values, index=pd.DatetimeIndex(pd.to_datetime(df[date_col])),
                     name=series_id)


def read_yahoo(path: Path) -> pd.DataFrame:
    """Read the Yahoo CSV and convert its timezone-stamped dates
    (e.g. '1990-01-02 00:00:00-05:00') to plain New York calendar dates."""
    df = pd.read_csv(path)
    dates = (pd.to_datetime(df["Date"], utc=True)
               .dt.tz_convert("America/New_York")
               .dt.tz_localize(None)
               .dt.normalize())
    df = df.drop(columns="Date")
    df.index = pd.DatetimeIndex(dates, name="date")
    return df

vix_raw = read_fred(RAW_FILES["vix"], "VIXCLS")
usrec = read_fred(RAW_FILES["usrec"], "USREC")
spx_raw = read_yahoo(RAW_FILES["spx"])

print(f"VIX : {vix_raw.index.min():%Y-%m-%d} to {vix_raw.index.max():%Y-%m-%d}, "
      f"{vix_raw.notna().sum():,} non-missing of {len(vix_raw):,} rows")
print(f"S&P : {spx_raw.index.min():%Y-%m-%d} to {spx_raw.index.max():%Y-%m-%d}, "
      f"{len(spx_raw):,} rows")


# %% 4. Build the analysis series ---------------------------------------------
# Every transformation below is stated (and justified) in the data memo.
#
# Returns and realized volatility are computed on the S&P 500's OWN trading
# calendar BEFORE merging with the VIX. If we merged first, a day missing from
# one source would silently turn a 1-day return into a 2-day return.

spx = spx_raw["Close"].astype(float).rename("spx_close")

# (a) Daily log return in percent: r_t = 100 * ln(P_t / P_{t-1}).
#     Prices are non-stationary; log returns are (approximately) stationary
#     and additive over time, which realized variance needs.
ret = (100 * np.log(spx).diff()).rename("ret")

# (b) Realized volatility, annualized, in percent (same units as the VIX):
#     RV_t = sqrt( (252/21) * sum of 21 squared daily returns ).
#     Returns are not demeaned: at daily frequency the mean is negligible
#     relative to the variance, which is the standard convention.
sum_sq_21 = (ret**2).rolling(RV_WINDOW).sum()
rv21_trail = np.sqrt(TRADING_DAYS / RV_WINDOW * sum_sq_21).rename("rv21_trail")
# Forward-looking version covers days t+1 ... t+21: this is the TARGET the VIX
# (quoted at the close of day t) is trying to forecast.
rv21_fwd = rv21_trail.shift(-RV_WINDOW).rename("rv21_fwd")

spx_frame = pd.concat([spx, ret, rv21_trail, rv21_fwd], axis=1)

# (c) Merge with the VIX on dates where BOTH markets report a close, inside the
#     fixed sample window. Diagnostics on the mismatched dates go to the memo.
window = slice(SAMPLE_START, SAMPLE_END)
spx_in = spx_frame.loc[window]
vix_in = vix_raw.loc[window]
n_spx_no_vix = int(spx_in.index.difference(vix_in.dropna().index).size)
n_vix_no_spx = int(vix_in.dropna().index.difference(spx_in.index).size)

panel = spx_in.join(vix_in.rename("vix"), how="inner").dropna(subset=["spx_close", "vix"])

# (d) Implied-side transformations.
panel["log_vix"] = np.log(panel["vix"])                     # for regime models
panel["iv_rv_spread"] = panel["vix"] - panel["rv21_fwd"]    # vol points
panel["vrp"] = panel["vix"]**2 - panel["rv21_fwd"]**2       # variance risk premium, %^2

panel.index.name = "date"
panel.to_csv(CLEAN / "daily_panel.csv", float_format="%.6f")
print(f"Clean panel: {len(panel):,} days, {panel.index.min():%Y-%m-%d} to {panel.index.max():%Y-%m-%d}")
print(f"Forward RV defined on {panel['rv21_fwd'].notna().sum():,} days "
      f"(the last {RV_WINDOW} days have no complete future window).")


# %% 5. Summary statistics + unit-root tests -----------------------------------
# One row per series. ADF = augmented Dickey-Fuller test (H0: unit root,
# i.e. the series does NOT revert to a mean); lag length chosen by AIC.
# Persistence rho(1) is the first-order autocorrelation.

TABLE_ROWS = [
    # (column, label in LaTeX, ADF deterministic terms)
    ("spx_close",    r"S\&P 500 index (close)$^{\dagger}$",           "ct"),
    ("ret",          r"Daily log return (\%)",                        "c"),
    ("vix",          r"VIX (index points)",                           "c"),
    ("rv21_trail",   r"Realized vol., trailing 21 days (\%)",         "c"),
    ("rv21_fwd",     r"Realized vol., next 21 days (\%)",             "c"),
    ("iv_rv_spread", r"VIX $-$ next-21-day realized vol. (pts)",      "c"),
    ("vrp",          r"Variance risk premium (\%$^2$)",               "c"),
]


def describe(x: pd.Series, adf_trend: str, log_for_adf: bool = False) -> dict:
    """Summary statistics, first-order autocorrelation and ADF p-value
    for one series (missing values dropped)."""
    x = x.dropna()
    adf_input = np.log(x) if log_for_adf else x
    with warnings.catch_warnings():  # silence a statsmodels FutureWarning about
        warnings.simplefilter("ignore", FutureWarning)  # its return type
        adf_stat, adf_p, *_ = adfuller(adf_input, regression=adf_trend, autolag="AIC")
    return {
        "N": len(x), "Mean": x.mean(), "SD": x.std(), "Min": x.min(),
        "Median": x.median(), "Max": x.max(), "Skew": x.skew(),
        "Ex. kurt.": x.kurt(),             # pandas reports EXCESS kurtosis
        "rho1": x.autocorr(lag=1),
        "ADF stat": adf_stat, "ADF p": adf_p,
    }


stats_rows = {}
for col, label, trend in TABLE_ROWS:
    # The price level is tested in logs with a trend (prices grow exponentially).
    stats_rows[col] = describe(panel[col], trend, log_for_adf=(col == "spx_close"))
summary = pd.DataFrame(stats_rows).T
summary.insert(0, "Series", [lbl for _, lbl, _ in TABLE_ROWS])
summary.to_csv(TAB / "tab_summary_stats.csv", float_format="%.6f")
print(summary.drop(columns="Series").round(3).to_string())


def fmt(value: float, decimals: int = 2) -> str:
    """Format a number for LaTeX: thousands separator, math-mode minus sign."""
    text = f"{value:,.{decimals}f}"
    return text.replace("-", "$-$")


def fmt_p(p: float) -> str:
    """Format a p-value for a table cell, showing very small values as <0.001."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_p_text(p: float) -> str:
    """Format a p-value for running text, e.g. '$p<0.001$' or '$p=0.214$'."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


# Write ONLY the tabular body (no \begin{table}, no caption): the paper/memo
# controls placement and captions, and the numbers come straight from code.
lines = [
    r"\begin{tabular}{@{}l r r r r r r r r r r@{}}",
    r"\toprule",
    r"Series & $N$ & Mean & SD & Min & Median & Max & Skew. & Ex.\ kurt. & $\hat\rho_1$ & ADF $p$ \\",
    r"\midrule",
]
for col, label, _ in TABLE_ROWS:
    r = stats_rows[col]
    d = 0 if col == "spx_close" else 2
    lines.append(
        f"{label} & {r['N']:,} & {fmt(r['Mean'], d)} & {fmt(r['SD'], d)} & "
        f"{fmt(r['Min'], d)} & {fmt(r['Median'], d)} & {fmt(r['Max'], d)} & "
        f"{fmt(r['Skew'])} & {fmt(r['Ex. kurt.'])} & {fmt(r['rho1'], 3)} & "
        f"{fmt_p(r['ADF p'])} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_summary_stats.tex").write_text("\n".join(lines) + "\n")
print("Wrote output/tables/tab_summary_stats.tex")


# %% 6. Figures ----------------------------------------------------------------
# Paper style: serif fonts to match LaTeX, thin lines, hairline grid, no chart
# junk. Colors: one blue for implied volatility / single series, one orange for
# realized volatility; series are also labeled directly (not color-only).
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b",
    "pdf.fonttype": 42,   # embed TrueType fonts (journals require embedded fonts)
    "savefig.bbox": "tight",
})
BLUE, ORANGE, INK, MUTED, SHADE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"


def shade_recessions(ax: plt.Axes, rec: pd.Series) -> None:
    """Shade NBER recession months (USREC = 1) as light gray bands."""
    flag = rec.fillna(0).astype(int)
    starts = flag.index[(flag.diff() == 1)]
    ends = flag.index[(flag.diff() == -1)]
    if flag.iloc[0] == 1:
        starts = starts.insert(0, flag.index[0])
    for s in starts:
        later = ends[ends > s]
        e = later[0] if len(later) else flag.index[-1]
        ax.axvspan(s, e, color=SHADE, alpha=0.8, lw=0, zorder=0)


def label_peak(ax: plt.Axes, s: pd.Series, start: str, end: str, text: str,
               dy: float = 6) -> None:
    """Annotate the maximum of `s` inside [start, end] with a short event
    name. Peaks are located from the data, not typed in by hand."""
    seg = s.loc[start:end].dropna()
    if seg.empty:
        return
    t, v = seg.idxmax(), seg.max()
    ax.annotate(f"{text}\n{v:.1f}", xy=(t, v), xytext=(0, dy), textcoords="offset points",
                ha="center", va="bottom", fontsize=7, color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.8})


rec_in = usrec.loc["1990-01-01":SAMPLE_END]
EVENTS = [("1998-08-01", "1998-12-31", "LTCM/Russia"),
          ("2008-09-01", "2009-03-31", "GFC"),
          ("2020-02-15", "2020-05-31", "COVID-19"),
          ("2025-03-15", "2025-05-31", "Tariff shock")]

# --- Figure 1: raw series (S&P 500 level on a log scale, VIX level) ---------
fig1, (ax_a, ax_r, ax_b) = plt.subplots(3, 1, figsize=(6.5, 5.6), sharex=True,
                                              gridspec_kw={"height_ratios": [1, 0.9, 1.1]})
shade_recessions(ax_a, rec_in)
ax_a.plot(panel.index, panel["spx_close"], color=BLUE, lw=0.8)
ax_a.set_yscale("log")
ax_a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax_a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_a.set_ylabel("Index level (log scale)")
ax_a.set_title("(a) S&P 500 index, daily close", loc="left")

shade_recessions(ax_r, rec_in)
ax_r.plot(panel.index, panel["ret"], color=BLUE, lw=0.4)
ax_r.axhline(0, color=MUTED, lw=0.5)
ax_r.set_ylabel("Log return (%)")
ax_r.set_title("(b) S&P 500 daily log return", loc="left")
for t in (panel["ret"].idxmin(), panel["ret"].idxmax()):
    ax_r.annotate(f"{panel['ret'][t]:.1f}%\n{t:%b %Y}", xy=(t, panel["ret"][t]),
                  xytext=(0, 6 if panel["ret"][t] < 0 else -6), textcoords="offset points",
                  ha="center", va="bottom" if panel["ret"][t] < 0 else "top",
                  fontsize=7, color=MUTED)
ax_r.set_ylim(panel["ret"].min() * 1.35, panel["ret"].max() * 1.5)

shade_recessions(ax_b, rec_in)
ax_b.plot(panel.index, panel["vix"], color=BLUE, lw=0.6)
ax_b.axhline(panel["vix"].mean(), color=MUTED, lw=0.6, ls="--")
ax_b.text(0.005, 0.97, f"dashed line: sample mean = {panel['vix'].mean():.1f}\n"
          "shaded: NBER recessions", transform=ax_b.transAxes,
          va="top", ha="left", fontsize=7, color=MUTED)
for ev in EVENTS:
    label_peak(ax_b, panel["vix"], *ev)
ax_b.set_ylim(0, panel["vix"].max() * 1.25)
ax_b.set_ylabel("Index points")
ax_b.set_title("(c) Cboe Volatility Index (VIX), daily close", loc="left")

ax_b.xaxis.set_major_locator(mdates.YearLocator(5))
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig1.tight_layout()
fig1.savefig(FIG / "fig_raw_series.pdf")

# --- Figure 2: VIX vs subsequent realized volatility + the spread -----------
fig2, (ax_c, ax_d) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True,
                                  gridspec_kw={"height_ratios": [1.3, 1]})
both = panel.dropna(subset=["rv21_fwd"])
ax_c.plot(both.index, both["rv21_fwd"], color=ORANGE, lw=0.6, label="Realized vol., next 21 days")
ax_c.plot(both.index, both["vix"], color=BLUE, lw=0.6, label="VIX (implied vol.)")
ax_c.set_ylabel("Annualized %")
ax_c.set_title("(a) Implied vs. subsequently realized volatility", loc="left")
ax_c.legend(loc="upper left", frameon=False, ncol=2)

spread = both["iv_rv_spread"]
ax_d.fill_between(spread.index, 0, spread, where=spread >= 0, color=BLUE, lw=0, alpha=0.9,
                  label="VIX above realized")
ax_d.fill_between(spread.index, 0, spread, where=spread < 0, color=ORANGE, lw=0, alpha=0.9,
                  label="VIX below realized")
ax_d.axhline(0, color=INK, lw=0.5)
ax_d.set_ylabel("Vol. points")
ax_d.set_title("(b) VIX minus next-21-day realized volatility", loc="left")
ax_d.legend(loc="lower left", frameon=False, ncol=2)
ax_d.xaxis.set_major_locator(mdates.YearLocator(5))
ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig2.tight_layout()
fig2.savefig(FIG / "fig_vix_vs_rv.pdf")

# --- Figure 3: return diagnostics (fat tails, no linear memory, vol clustering)
r = panel["ret"].dropna()
fig3, (ax_e, ax_f, ax_g) = plt.subplots(1, 3, figsize=(6.5, 2.3))

# (a) Histogram on a log count axis with the normal density of equal mean/SD:
#     the tails sit far above the normal curve.
grid = np.linspace(r.min(), r.max(), 400)
ax_e.hist(r, bins=120, density=True, color=BLUE, alpha=0.85, lw=0)
ax_e.plot(grid, stats.norm.pdf(grid, r.mean(), r.std()), color=ORANGE, lw=0.9,
          label="Normal, same mean/SD")
ax_e.set_yscale("log")
ax_e.set_ylim(1e-5, 2)
ax_e.set_xlabel("Daily log return (%)")
ax_e.set_ylabel("Density (log scale)")
ax_e.set_title("(a) Histogram", loc="left")
ax_e.legend(loc="upper right", frameon=False, fontsize=6.5)

# (b) Normal Q-Q plot of standardized returns: departures from the 45-degree
#     line in both tails indicate excess kurtosis.
(osm, osr), _ = stats.probplot((r - r.mean()) / r.std(), dist="norm")
ax_f.plot(osm, osr, ".", color=BLUE, ms=2, rasterized=True)
lim = [osr.min() - 0.5, osr.max() + 0.5]
ax_f.plot(lim, lim, color=ORANGE, lw=0.9)
ax_f.set_xlim(osm.min() - 0.5, osm.max() + 0.5)
ax_f.set_ylim(lim)
ax_f.set_xlabel("Normal quantiles")
ax_f.set_ylabel("Standardized return quantiles")
ax_f.set_title("(b) Normal Q-Q plot", loc="left")

# (c) Autocorrelation of returns vs squared returns with 95% white-noise bands.
nlags = 40
acf_r = acf(r, nlags=nlags, fft=True)[1:]
acf_r2 = acf(r**2, nlags=nlags, fft=True)[1:]
lags = np.arange(1, nlags + 1)
band = 1.96 / np.sqrt(len(r))
ax_g.vlines(lags - 0.2, 0, acf_r, color=BLUE, lw=1.4, label="Returns")
ax_g.vlines(lags + 0.2, 0, acf_r2, color=ORANGE, lw=1.4, label="Squared returns")
ax_g.axhline(0, color=INK, lw=0.5)
ax_g.axhspan(-band, band, color=SHADE, alpha=0.8, lw=0, zorder=0)
ax_g.set_xlabel("Lag (trading days)")
ax_g.set_ylabel("Autocorrelation")
ax_g.set_title("(c) Autocorrelation", loc="left")
ax_g.legend(loc="upper right", frameon=False, fontsize=6.5)
fig3.tight_layout()
fig3.savefig(FIG / "fig_return_diagnostics.pdf")

# --- Figure 4: VIX / realized-volatility diagnostics -------------------------
fig4, (ax_h, ax_i, ax_j) = plt.subplots(1, 3, figsize=(6.5, 2.3))

# (a) VIX histogram: right-skewed, mean above median (skewness is in Table 1).
ax_h.hist(panel["vix"], bins=70, color=BLUE, alpha=0.85, lw=0)
ax_h.axvline(panel["vix"].mean(), color=MUTED, lw=0.7, ls="--")
ax_h.axvline(panel["vix"].median(), color=ORANGE, lw=0.7, ls="--")
ax_h.text(0.97, 0.95, f"mean {panel['vix'].mean():.1f}\nmedian {panel['vix'].median():.1f}",
          transform=ax_h.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
ax_h.set_xlabel("VIX (index points)")
ax_h.set_ylabel("Days")
ax_h.set_title("(a) VIX distribution", loc="left")

# (b) VIX vs subsequent realized volatility; points above the 45-degree line
#     are days on which realized volatility exceeded the VIX.
ax_i.plot(both["vix"], both["rv21_fwd"], ".", color=BLUE, ms=1.5, alpha=0.35, rasterized=True)
top = max(both["vix"].max(), both["rv21_fwd"].max())
ax_i.plot([0, top], [0, top], color=ORANGE, lw=0.9, label="45$^\\circ$ line")
ax_i.set_xlabel("VIX$_t$")
ax_i.set_ylabel("Realized vol., next 21 days")
ax_i.set_title("(b) VIX vs. realized", loc="left")
ax_i.legend(loc="upper left", frameon=False, fontsize=6.5)

# (c) Histogram of the spread S_t = VIX - RV_next: centered above zero.
ax_j.hist(spread, bins=100, color=BLUE, alpha=0.85, lw=0)
ax_j.axvline(0, color=INK, lw=0.6)
ax_j.axvline(spread.mean(), color=ORANGE, lw=0.8, ls="--")
ax_j.text(0.03, 0.95, f"mean {spread.mean():.1f}\n{100 * (spread > 0).mean():.0f}% above 0",
          transform=ax_j.transAxes, ha="left", va="top", fontsize=6.5, color=MUTED)
ax_j.set_xlabel("VIX $-$ next-21-day realized vol.")
ax_j.set_ylabel("Days")
ax_j.set_title("(c) Spread distribution", loc="left")
fig4.tight_layout()
fig4.savefig(FIG / "fig_vol_diagnostics.pdf")

# if INTERACTIVE:
#     plt.show()
plt.close("all")
print("Wrote output/figures: fig_raw_series, fig_vix_vs_rv, "
      "fig_return_diagnostics, fig_vol_diagnostics (.pdf)")


# %% 7. Numbers quoted in the memo -> LaTeX macros -----------------------------
# The memo uses \vixMean{} etc. instead of typed numbers, so re-running the
# code updates the text automatically and the two can never disagree.


def long_date(t: pd.Timestamp) -> str:
    """Format a date as 'January 2, 1990' (portable across operating systems)."""
    return f"{t:%B} {t.day}, {t.year}"


s_ret, s_vix, s_rv = panel["ret"], panel["vix"], panel["rv21_fwd"]
rho_vix = stats_rows["vix"]["rho1"]
macros = {
    "retrievedDate": long_date(pd.Timestamp(download_log["retrieved_local"][:10])),
    "sampleStart": long_date(panel.index.min()),
    "sampleEnd": long_date(panel.index.max()),
    "nJoint": f"{len(panel):,}",
    "nRV": f"{s_rv.notna().sum():,}",
    "rvEnd": long_date(s_rv.dropna().index.max()),
    "nSpxNoVix": f"{n_spx_no_vix:,}",
    "nVixNoSpx": f"{n_vix_no_spx:,}",
    "nYears": f"{(panel.index.max() - panel.index.min()).days / 365.25:.1f}",
    "vixMean": f"{s_vix.mean():.2f}",
    "vixMedian": f"{s_vix.median():.2f}",
    "vixMax": f"{s_vix.max():.2f}",
    "vixMaxDate": long_date(s_vix.idxmax()),
    "vixMin": f"{s_vix.min():.2f}",
    "vixMinDate": long_date(s_vix.idxmin()),
    "vixSkew": fmt(s_vix.skew()),
    "logvixSkew": fmt(panel['log_vix'].skew()),
    "vixRho": f"{rho_vix:.3f}",
    "vixHalfLife": f"{np.log(0.5) / np.log(rho_vix):.0f}",
    "vixADFp": fmt_p_text(stats_rows["vix"]["ADF p"]),
    "spxADFp": fmt_p_text(stats_rows["spx_close"]["ADF p"]),
    "rvMean": f"{s_rv.mean():.2f}",
    "rvMax": f"{s_rv.max():.2f}",
    "rvMaxDate": long_date(s_rv.idxmax()),
    "retMean": fmt(s_ret.mean(), 3),
    "retSD": f"{s_ret.std():.2f}",
    "retMin": fmt(s_ret.min()),
    "retMinDate": long_date(s_ret.idxmin()),
    "retSkew": fmt(s_ret.skew()),
    "retKurt": f"{s_ret.kurt():.2f}",
    "retRho": fmt(s_ret.autocorr(1), 3),
    "sqRetRho": f"{(s_ret**2).autocorr(1):.3f}",
    "spreadMean": fmt(panel['iv_rv_spread'].mean()),
    "spreadPosShare": f"{100 * (panel['iv_rv_spread'].dropna() > 0).mean():.1f}",
    "vrpMean": f"{panel['vrp'].mean():.1f}",
    "corrVixRv": f"{panel[['vix', 'rv21_fwd']].corr().iloc[0, 1]:.3f}",
    "corrTrailRv": f"{panel[['rv21_trail', 'rv21_fwd']].corr().iloc[0, 1]:.3f}",
    "pyVersion": platform.python_version(),
}
macro_lines = ["% Auto-generated by code/01_data_memo.py -- do not edit by hand."]
macro_lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(TAB / "memo_numbers.tex").write_text("\n".join(macro_lines) + "\n")
print("Wrote output/tables/memo_numbers.tex")


# %% 8. Session information (paste into README "Software requirements") -------
print(f"\nPython {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | "
      f"statsmodels {statsmodels.__version__} | scipy {scipy.__version__} | "
      f"matplotlib {matplotlib.__version__} | requests {requests.__version__}")
print("Done.")

# %%
