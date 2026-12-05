# =============================================================================
# project_utils.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Shared helpers imported by code/02_forecasts.py,
#           code/03_evaluation.py, code/04_extensions.py and
#           code/05_combination.py. Nothing here is
#           run on its own. Keeping the helpers in one module guarantees that
#           every script uses the SAME definitions of the evaluation sample,
#           the loss functions, the Newey-West standard errors, the
#           Diebold-Mariano test and the subsample cut-offs.
#
# INPUTS  : data/clean/daily_panel.csv   (written by code/01_data_memo.py)
#           data/raw/yahoo_gspc.csv      (read only; never modified)
#
# OUTPUTS : none directly. `write_macros()` updates
#           output/tables/results_numbers.tex on behalf of the calling script.
# =============================================================================

# %% Imports -------------------------------------------------------------------
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# %% Design constants (fixed BEFORE any forecast was evaluated) ----------------
# These are the analyst choices defended in the Methodology section. They live
# in one place so the paper, the README and all scripts agree.

TRADING_DAYS = 252      # annualization factor, same as code/01_data_memo.py
H = 21                  # forecast horizon in trading days (= RV window)
INIT_WINDOW = 2500      # first 2,500 S&P 500 trading days = initial estimation window
REFIT_EVERY = 21        # GARCH parameters re-estimated every 21 trading days
MZ_LAGS = 21            # Newey-West lags for Mincer-Zarnowitz / encompassing regressions
DM_LAGS = H - 1         # Newey-West lags for Diebold-Mariano tests (h - 1 = 20)
SEED = 20261026         # base random seed (EGARCH simulation forecasts)

# Subsamples are defined by FORECAST ORIGIN date. The three long periods split
# the out-of-sample span at the 2008 crisis and at the 2020 pandemic; the five
# stress episodes were fixed before any out-of-sample result was computed.
SUBSAMPLES = {
    "Pre-2008": ("1900-01-01", "2007-12-31"),
    "2008--2019": ("2008-01-01", "2019-12-31"),
    "2020 onward": ("2020-01-01", "2100-12-31"),
}
EPISODES = {
    "GFC (Sep 2008--Mar 2009)": ("2008-09-01", "2009-03-31"),
    "COVID-19 (Feb 15--May 31, 2020)": ("2020-02-15", "2020-05-31"),
    "2022 bear market (2022)": ("2022-01-01", "2022-12-31"),
    "Yen carry unwind (Jul 15--Sep 15, 2024)": ("2024-07-15", "2024-09-15"),
    "Tariff shock (Mar--May 2025)": ("2025-03-01", "2025-05-31"),
}

# Forecasters compared in the core analysis (column name -> label in tables).
CORE_FORECASTS = {
    "f_vix": "VIX",
    "f_rw": "Random walk",
    "f_garch": "GARCH(1,1)",
    "f_gjr": "GJR-GARCH(1,1)",
    "f_egarch": "EGARCH(1,1)",
    "f_har": "HAR-RV",
}


# %% Paths ---------------------------------------------------------------------
def find_project_root(start: Path) -> Path:
    """Return the repository root: the first folder at or above `start`
    that contains the marker file `.project-root` (same rule as script 01)."""
    for folder in [start, *start.parents]:
        if (folder / ".project-root").exists():
            return folder
    raise FileNotFoundError(
        "Could not find the repository root (.project-root marker). "
        "Open the repository folder as your Positron workspace."
    )


try:
    _START_DIR = Path(__file__).resolve().parent
except NameError:  # interactive console
    _START_DIR = Path.cwd()

ROOT = find_project_root(_START_DIR)
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "output" / "figures"
TAB = ROOT / "output" / "tables"
for _folder in (CLEAN, FIG, TAB):
    _folder.mkdir(parents=True, exist_ok=True)

INTERACTIVE = hasattr(sys, "ps1") or "ipykernel" in sys.modules


# %% Data loaders --------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    """Load the analysis panel written by code/01_data_memo.py (date index)."""
    return pd.read_csv(CLEAN / "daily_panel.csv", parse_dates=["date"], index_col="date")


def load_spx_returns(start: str = "1990-01-02", end: str = "2026-09-30") -> pd.Series:
    """Daily S&P 500 log returns in percent on the S&P 500's OWN trading calendar.

    This repeats exactly the transformation in code/01_data_memo.py
    (r_t = 100 * ln(P_t / P_{t-1}) on the Yahoo close), but keeps the three
    trading days on which FRED has no VIX value. GARCH models need an unbroken
    daily return series: dropping a day would make the next return look like a
    one-day move when it is really a two-day move. The raw file is only read.
    """
    df = pd.read_csv(RAW / "yahoo_gspc.csv")
    dates = (pd.to_datetime(df["Date"], utc=True)
               .dt.tz_convert("America/New_York")
               .dt.tz_localize(None)
               .dt.normalize())
    close = pd.Series(df["Close"].astype(float).to_numpy(), index=pd.DatetimeIndex(dates, name="date"))
    ret = 100 * np.log(close).diff()
    return ret.loc[start:end].rename("ret")


# %% Loss functions ------------------------------------------------------------
# Losses are computed on VARIANCES (squared annualized volatilities), because
# Patton (2011) shows MSE and QLIKE rank forecasts correctly on that scale even
# though realized variance is only a noisy proxy for true variance.

def loss_mse_var(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Squared error on the variance scale: (RV^2 - F^2)^2, units (%^2)^2."""
    return (rv**2 - f**2) ** 2


def loss_qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """QLIKE loss on the variance scale (Patton 2011 normalization):
    RV^2/F^2 - ln(RV^2/F^2) - 1. Zero for a perfect forecast, always >= 0,
    and it penalizes under-prediction of variance more than over-prediction."""
    ratio = rv**2 / f**2
    return ratio - np.log(ratio) - 1.0


def loss_mse_vol(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Squared error on the volatility scale, (RV - F)^2 in vol points^2.
    Reported only as an easy-to-read supplement (not robust in Patton's sense)."""
    return (rv - f) ** 2


LOSSES = {"mse": loss_mse_var, "qlike": loss_qlike, "msevol": loss_mse_vol}


# %% Regression with Newey-West standard errors --------------------------------
def ols_hac(y: np.ndarray, X: np.ndarray, lags: int = MZ_LAGS):
    """OLS with Newey-West (Bartlett kernel) standard errors.

    A constant is added as the first column. Returns (coefficients, standard
    errors, R-squared, covariance matrix). Checked against statsmodels
    (identical to statsmodels' HAC covariance with use_correction=False).
    No small-sample degrees-of-freedom correction.
    """
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):   # weighted autocovariances: fixes overlap-induced correlation
        w = 1 - lag / (lags + 1)
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    r2 = 1 - e.var() / y.var()
    return b, np.sqrt(np.diag(V)), r2, V


def wald_test(b: np.ndarray, V: np.ndarray, R: np.ndarray, q: np.ndarray):
    """Wald test of the linear restrictions R b = q using covariance V.
    Returns (chi-square statistic, degrees of freedom, p-value)."""
    R = np.atleast_2d(R)
    d = R @ b - q
    stat = float(d @ np.linalg.inv(R @ V @ R.T) @ d)
    df = R.shape[0]
    return stat, df, float(stats.chi2.sf(stat, df))


# %% Diebold-Mariano test ------------------------------------------------------
def newey_west_lrv(x: np.ndarray, lags: int) -> float:
    """Newey-West (Bartlett) estimate of the long-run variance of a series."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    lrv = x @ x / n
    for lag in range(1, lags + 1):
        lrv += 2 * (1 - lag / (lags + 1)) * (x[lag:] @ x[:-lag]) / n
    return float(lrv)


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray, lags: int = DM_LAGS):
    """Diebold-Mariano (1995) test of equal expected loss.

    d_t = loss_model - loss_bench. DM = mean(d) / sqrt(LRV(d)/n), with the
    long-run variance from a Newey-West estimator with `lags` lags (h-1 = 20
    for overlapping 21-day targets). NEGATIVE statistics mean the model has
    the LOWER loss (is more accurate) than the benchmark. Two-sided p-value
    from the standard normal; no Harvey-Leybourne-Newbold small-sample
    correction is applied. Returns (mean differential, DM statistic, p-value).
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    n = len(d)
    stat = d.mean() / np.sqrt(newey_west_lrv(d, lags) / n)
    return float(d.mean()), float(stat), float(2 * stats.norm.sf(abs(stat)))


# %% Formatting helpers (same conventions as code/01_data_memo.py) -------------
def fmt(value: float, decimals: int = 2) -> str:
    """Format a number for LaTeX: thousands separator, math-mode minus sign."""
    text = f"{value:,.{decimals}f}"
    return text.replace("-", "$-$")


def fmt_p(p: float) -> str:
    """Format a p-value for a table cell (very small values as <0.001)."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_p_text(p: float) -> str:
    """Format a p-value for running text, e.g. '$p<0.001$' or '$p=0.214$'."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def long_date(t: pd.Timestamp) -> str:
    """Format a date as 'January 2, 1990' (portable across operating systems)."""
    return f"{t:%B} {t.day}, {t.year}"


def stars(p: float) -> str:
    """Significance markers for tables: * 10%, ** 5%, *** 1%."""
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def write_tabular(path: Path, lines: list[str]) -> None:
    """Write a LaTeX tabular body (no float, no caption: the paper controls those)."""
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path.relative_to(ROOT)}")


# %% Macro file shared by the scripts ------------------------------------------
MACRO_FILE = TAB / "results_numbers.tex"


def write_macros(block: str, macros: dict[str, str]) -> None:
    """Write `macros` as \\newcommand lines into output/tables/results_numbers.tex.

    Each script owns one block, delimited by '% BEGIN <block>' / '% END <block>'.
    Re-running a script replaces only its own block, so numbers from scripts
    02-05 can live in one file without going stale. Macro names must
    be letters only (a LaTeX rule).
    """
    for name in macros:
        if not name.isalpha():
            raise ValueError(f"Macro name '{name}' must contain letters only.")
    header = "% Auto-generated by code/02_forecasts.py, 03_evaluation.py, 04_extensions.py, 05_combination.py -- do not edit by hand."
    text = MACRO_FILE.read_text() if MACRO_FILE.exists() else header + "\n"
    begin, end = f"% BEGIN {block}", f"% END {block}"
    new_block = "\n".join([begin] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()] + [end])
    if begin in text:
        pre, rest = text.split(begin, 1)
        post = rest.split(end, 1)[1]
        text = pre + new_block + post
    else:
        text = text.rstrip("\n") + "\n" + new_block + "\n"
    # Keep blocks in run order (02, 03, 04, 05) so the file reads top to bottom.
    blocks = {}
    for b in ("02", "03", "04", "05"):
        tag_b, tag_e = f"% BEGIN {b}", f"% END {b}"
        if tag_b in text:
            blocks[b] = tag_b + text.split(tag_b, 1)[1].split(tag_e, 1)[0] + tag_e
    # Guard: a macro name may be defined in one block only (LaTeX would stop
    # with "Command already defined" otherwise).
    names = [line.split("{")[1].rstrip("}") for line in "\n".join(blocks.values()).splitlines()
             if line.startswith("\\newcommand")]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Macro names defined twice: {dupes}")
    MACRO_FILE.write_text(header + "\n" + "\n".join(blocks[b] for b in sorted(blocks)) + "\n")
    print(f"Updated {MACRO_FILE.relative_to(ROOT)} (block {block}, {len(macros)} macros)")


# %% Figure style (identical to code/01_data_memo.py) --------------------------
def set_plot_style() -> None:
    """Apply the paper's figure style: serif fonts, thin lines, light grid."""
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
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    })


# Colors: blue = VIX / implied, orange = realized, then three distinguishable
# hues for the GARCH family, magenta for HAR-RV, gray for the random walk,
# gold for the forecast combinations (script 05).
BLUE, ORANGE, INK, MUTED, SHADE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
GREEN, PURPLE, TEAL, GRAY = "#2e9e5b", "#7b4fc9", "#1a9aa0", "#8a8983"
MAGENTA, GOLD = "#c2407a", "#b8860b"
FORECAST_COLORS = {"f_vix": BLUE, "f_rw": GRAY, "f_garch": GREEN, "f_gjr": PURPLE,
                   "f_egarch": TEAL, "f_har": MAGENTA, "rv21_fwd": ORANGE}
