# =============================================================================
# 05_combination.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Step 5 of the replication pipeline. Turns the encompassing result
#           (the VIX and GJR-GARCH each carry information the other lacks)
#           into an out-of-sample forecasting test. Three combinations of the
#           VIX and the GJR-GARCH(1,1) forecast (AR(1) mean, rolling window),
#           all fixed before they were computed:
#             (A) equal weights:  0.5 VIX + 0.5 GJR;
#             (B) real-time weight w_t in [0, 1] on the VIX (weights sum to
#                 one, no intercept), least squares on the 756 most recent
#                 origins whose 21-day targets are already known at t;
#             (C) real-time encompassing regression a_t + b1_t VIX + b2_t GJR
#                 on the same rolling 756 known pairs (secondary: it also
#                 corrects the VIX's level bias).
#           Each combination is compared with the VIX AND with GJR-GARCH
#           (Diebold-Mariano, Newey-West 20 lags) on the common sample where
#           (B) and (C) exist, overall and by subsample/episode.
#
# INPUTS  : data/clean/oos_forecasts.csv   (from code/02_forecasts.py)
#
# OUTPUTS : data/clean/oos_combination.csv            combined forecasts and weights
#           output/tables/tab_combination.tex/.csv     Table: combination vs VIX and GJR
#           output/tables/tab_combination_sub.tex/.csv Table: by subsample and episode
#           output/figures/fig_combination.pdf         Figure: weights and cumulative losses
#           output/tables/results_numbers.tex          macros (block 05)
#
# USAGE   : From the repository root:  python code/05_combination.py  (seconds)
# =============================================================================

# %% 0. Imports ---------------------------------------------------------------
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    _CODE_DIR = Path(__file__).resolve().parent
except NameError:  # interactive console: the working directory must be the repository root
    _CODE_DIR = Path.cwd() / "code"
if not (_CODE_DIR / "project_utils.py").exists():
    raise FileNotFoundError(f"project_utils.py not found in {_CODE_DIR}. "
                            "Run this script as a file, or start the console at the repository root.")
sys.path.insert(0, str(_CODE_DIR))
import project_utils as pu  # noqa: E402

np.random.seed(pu.SEED)
pu.set_plot_style()

COMB_WINDOW = 756      # rolling window of KNOWN forecast/target pairs (about 3 years)
FLOOR = 1.0            # lower bound (vol. points) for scheme C; keeps QLIKE defined
PARTNER = "f_gjr"      # the GARCH-family forecast combined with the VIX

LAB = {**pu.CORE_FORECASTS, "f_comb_eq": "Equal weights (A)", "f_comb_w": "Real-time weight (B)",
       "f_comb_gr": "Real-time regression (C)"}
KEY = {"f_vix": "Vix", "f_rw": "Rw", "f_gjr": "Gjr", "f_har": "Har", "f_garch": "Garch", "f_egarch": "Egarch",
       "f_comb_eq": "CombEq", "f_comb_w": "CombW", "f_comb_gr": "CombGr"}
COMBOS = ["f_comb_eq", "f_comb_w", "f_comb_gr"]
macros = {"combWindow": f"{COMB_WINDOW:,}", "combWindowYears": f"{COMB_WINDOW / pu.TRADING_DAYS:.0f}",
          "combFloor": pu.fmt(FLOOR, 0)}


# %% 1. Load forecasts ------------------------------------------------------------
fc = pd.read_csv(pu.CLEAN / "oos_forecasts.csv", parse_dates=["date"], index_col="date")
y = fc["rv21_fwd"].to_numpy()
v = fc["f_vix"].to_numpy()
g = fc[PARTNER].to_numpy()
n = len(fc)


# %% 2. Real-time combination weights ------------------------------------------
# At origin i (row i of fc) the target of origin j is known only once its 21
# trading days have passed, i.e. for j <= i - 21. The training sample for the
# weights at origin i is therefore the 756 origins j = i-776, ..., i-21. The
# first origin with a full window is i = 776; earlier origins are warm-up.
first_i = COMB_WINDOW + pu.H - 1
w_t = np.full(n, np.nan)
a_t, b1_t, b2_t = (np.full(n, np.nan) for _ in range(3))
for i in range(first_i, n):
    lo, hi = i - pu.H - COMB_WINDOW + 1, i - pu.H          # inclusive bounds of the known pairs
    yy, vv, gg = y[lo:hi + 1], v[lo:hi + 1], g[lo:hi + 1]
    # (B) minimize sum (y - g - w (v - g))^2 over w; a one-dimensional quadratic,
    # so clipping the unconstrained solution to [0, 1] is the exact constrained one.
    dv = vv - gg
    w_t[i] = np.clip(dv @ (yy - gg) / (dv @ dv), 0.0, 1.0)
    # (C) unconstrained OLS with intercept (Granger-Ramanathan regression).
    X = np.column_stack([np.ones(len(yy)), vv, gg])
    a_t[i], b1_t[i], b2_t[i] = np.linalg.lstsq(X, yy, rcond=None)[0]

comb = pd.DataFrame(index=fc.index)
comb["rv21_fwd"] = y
for col in ("f_vix", "f_rw", "f_garch", "f_gjr", "f_egarch", "f_har"):
    comb[col] = fc[col]
comb["f_comb_eq"] = 0.5 * v + 0.5 * g
comb["w_vix"] = w_t
comb["f_comb_w"] = w_t * v + (1 - w_t) * g
comb["a_t"], comb["b_vix_t"], comb["b_gjr_t"] = a_t, b1_t, b2_t
raw_gr = a_t + b1_t * v + b2_t * g
comb["f_comb_gr"] = np.maximum(raw_gr, FLOOR)
n_floor = int(np.nansum(raw_gr < FLOOR))
comb.to_csv(pu.CLEAN / "oos_combination.csv", float_format="%.6f")

# Common evaluation sample: every forecaster exists on these origins.
cs = comb.iloc[first_i:].copy()
assert cs[COMBOS].notna().all().all()
rv = cs["rv21_fwd"].to_numpy()


def L(lname: str, col: str, sel=None) -> np.ndarray:
    """Daily loss `lname` ('mse' or 'qlike') of forecaster `col` on the common
    sample, optionally restricted to the boolean selector `sel`."""
    out = pu.LOSSES[lname](rv, cs[col].to_numpy())
    return out if sel is None else out[sel]


macros.update({"combFirst": pu.long_date(cs.index[0]), "combN": f"{len(cs):,}", "combWarmup": f"{first_i:,}",
               "combFloorN": str(n_floor),
               "wMed": pu.fmt(np.nanmedian(w_t), 2), "wMin": pu.fmt(np.nanmin(w_t), 2), "wMax": pu.fmt(np.nanmax(w_t), 2),
               "wFirst": pu.fmt(cs["w_vix"].iloc[0], 2), "wLast": pu.fmt(cs["w_vix"].iloc[-1], 2),
               "wShareZero": pu.fmt(100 * (cs["w_vix"] == 0).mean(), 1),
               "wShareOne": pu.fmt(100 * (cs["w_vix"] == 1).mean(), 1),
               "grBvixMed": pu.fmt(np.nanmedian(b1_t), 2), "grBgjrMed": pu.fmt(np.nanmedian(b2_t), 2),
               "grAMed": pu.fmt(np.nanmedian(a_t), 2)})
for pname, (start, end) in pu.SUBSAMPLES.items():
    sel = (cs.index >= start) & (cs.index <= end)
    pk = {"Pre-2008": "Pre", "2008--2019": "Mid", "2020 onward": "Post"}[pname]
    macros[f"wMean{pk}"] = pu.fmt(cs["w_vix"][sel].mean(), 2)

# Hindsight benchmark (NOT a forecast): the single fixed weight that would have
# minimized squared error over the whole common sample. Used only to read
# whether equal weights are far from the best fixed weight.
dv_all = cs["f_vix"].to_numpy() - cs[PARTNER].to_numpy()
w_star = float(np.clip(dv_all @ (rv - cs[PARTNER].to_numpy()) / (dv_all @ dv_all), 0, 1))
macros["wHindsight"] = pu.fmt(w_star, 2)


# %% 3. Main table: combinations vs the VIX and GJR-GARCH (tab_combination) -----
# Convention as in script 03: "A vs B" uses d_t = L(A) - L(B); NEGATIVE = A more
# accurate. The DM test is valid for the rolling-window combinations even though
# the VIX alone is the special case w = 1 (Giacomini and White 2006).
ROWS = ["f_vix", "f_gjr", "f_har", "f_comb_eq", "f_comb_w", "f_comb_gr"]
tab = {}
lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Ratio to random walk} & \multicolumn{2}{c}{DM (QLIKE) vs.} & \multicolumn{2}{c}{DM (MSE, var.) vs.} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"Forecast & Bias & QLIKE & MSE (var.) & VIX & GJR-GARCH & VIX & GJR-GARCH \\", r"\midrule"]


def dm_cell(a: str, b_: str, lname: str, rec: dict) -> str:
    """DM statistic of `a` vs `b_` with significance stars (empty if a == b_)."""
    if a == b_:
        return ""
    _, s, p = pu.dm_test(L(lname, a), L(lname, b_))
    rec[f"dm_{lname}_vs_{b_}"], rec[f"p_{lname}_vs_{b_}"] = s, p
    tag = "Mse" if lname == "mse" else "Qlike"
    macros[f"cDm{tag}{KEY[a]}{KEY[b_]}"] = pu.fmt(s, 2)
    macros[f"cDm{tag}P{KEY[a]}{KEY[b_]}"] = pu.fmt_p_text(p)
    return f"${pu.fmt(s, 2).replace('$', '')}{pu.stars(p)}$"


for col in ROWS:
    f = cs[col].to_numpy()
    rec = {"bias": (rv - f).mean(), "qlike": L("qlike", col).mean(), "mse_k": L("mse", col).mean() / 1e3,
           "ratio_qlike": L("qlike", col).mean() / L("qlike", "f_rw").mean(),
           "ratio_mse": L("mse", col).mean() / L("mse", "f_rw").mean(),
           "ratio_qlike_to_vix": L("qlike", col).mean() / L("qlike", "f_vix").mean(),
           "ratio_qlike_to_gjr": L("qlike", col).mean() / L("qlike", PARTNER).mean(),
           "ratio_mse_to_vix": L("mse", col).mean() / L("mse", "f_vix").mean(),
           "ratio_mse_to_gjr": L("mse", col).mean() / L("mse", PARTNER).mean()}
    cells = [dm_cell(col, "f_vix", "qlike", rec), dm_cell(col, PARTNER, "qlike", rec),
             dm_cell(col, "f_vix", "mse", rec), dm_cell(col, PARTNER, "mse", rec)]
    tab[col] = rec
    lines.append(f"{LAB[col]} & {pu.fmt(rec['bias'])} & {pu.fmt(rec['ratio_qlike'], 3)} & {pu.fmt(rec['ratio_mse'], 3)} & "
                 + " & ".join(cells) + r" \\")
    if col == "f_har":
        lines.append(r"\addlinespace")
    k = KEY[col]
    macros.update({f"cBias{k}": pu.fmt(rec["bias"]), f"cRatioQlike{k}": pu.fmt(rec["ratio_qlike"], 3),
                   f"cRatioMse{k}": pu.fmt(rec["ratio_mse"], 3),
                   f"cToVixQlike{k}": pu.fmt(rec["ratio_qlike_to_vix"], 3),
                   f"cToGjrQlike{k}": pu.fmt(rec["ratio_qlike_to_gjr"], 3),
                   f"cToVixMse{k}": pu.fmt(rec["ratio_mse_to_vix"], 3),
                   f"cToGjrMse{k}": pu.fmt(rec["ratio_mse_to_gjr"], 3),
                   f"cGainQlike{k}": pu.fmt(100 * (1 - rec["ratio_qlike_to_vix"]), 1)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_combination.tex", lines)
pd.DataFrame(tab).T.to_csv(pu.TAB / "tab_combination.csv", float_format="%.6f")
best = min(ROWS, key=lambda c: tab[c]["qlike"])
macros["cBestQlike"] = LAB[best]
macros["cBestMse"] = LAB[min(ROWS, key=lambda c: tab[c]["mse_k"])]

# Equal weights need no warm-up: also report them on the FULL evaluation sample.
rv_full = fc["rv21_fwd"].to_numpy()
eq_full = 0.5 * v + 0.5 * g
for lname in ("qlike", "mse"):
    l_eq = pu.LOSSES[lname](rv_full, eq_full)
    tag = "Mse" if lname == "mse" else "Qlike"
    macros[f"eqFull{tag}RatioRw"] = pu.fmt(l_eq.mean() / pu.LOSSES[lname](rv_full, fc["f_rw"].to_numpy()).mean(), 3)
    for b_ in ("f_vix", PARTNER):
        _, s, p = pu.dm_test(l_eq, pu.LOSSES[lname](rv_full, fc[b_].to_numpy()))
        macros[f"eqFullDm{tag}{KEY[b_]}"] = pu.fmt(s, 2)
        macros[f"eqFullDm{tag}P{KEY[b_]}"] = pu.fmt_p_text(p)


# %% 4. By subsample and stress episode (tab_combination_sub) ---------------------
# QLIKE ratio of each combination to the VIX and to GJR-GARCH. DM tests (stars)
# only for the three long periods, as in script 03. The pre-2008 period starts
# when the warm-up ends.
PERIOD_KEY = {"Pre-2008": "Pre", "2008--2019": "Mid", "2020 onward": "Post",
              "GFC (Sep 2008--Mar 2009)": "Gfc", "COVID-19 (Feb 15--May 31, 2020)": "Covid",
              "2022 bear market (2022)": "Bear", "Yen carry unwind (Jul 15--Sep 15, 2024)": "Yen",
              "Tariff shock (Mar--May 2025)": "Tariff"}
periods = {**pu.SUBSAMPLES, **pu.EPISODES}
sub = {}
lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{QLIKE ratio to the VIX} & \multicolumn{3}{c}{QLIKE ratio to GJR-GARCH} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Period (forecast origins) & $N$ & A & B & C & A & B & C \\", r"\midrule"]
for pname, (start, end) in periods.items():
    sel = (cs.index >= start) & (cs.index <= end)
    rec, cells = {"n": int(sel.sum())}, []
    long_period = pname in pu.SUBSAMPLES
    for b_ in ("f_vix", PARTNER):
        for col in COMBOS:
            r_ = L("qlike", col, sel).mean() / L("qlike", b_, sel).mean()
            rec[f"{col}_to_{b_}"] = r_
            star = ""
            if long_period:
                _, s, p = pu.dm_test(L("qlike", col, sel), L("qlike", b_, sel))
                rec[f"dm_{col}_vs_{b_}"], rec[f"p_{col}_vs_{b_}"] = s, p
                star = pu.stars(p)
                macros[f"cSubDm{KEY[col]}{KEY[b_]}{PERIOD_KEY[pname]}"] = pu.fmt(s, 2)
                macros[f"cSubDmP{KEY[col]}{KEY[b_]}{PERIOD_KEY[pname]}"] = pu.fmt_p_text(p)
            cells.append(f"${pu.fmt(r_, 3).replace('$', '')}{star}$")
            macros[f"cSub{KEY[col]}{KEY[b_]}{PERIOD_KEY[pname]}"] = pu.fmt(r_, 3)
    sub[pname] = rec
    macros[f"cN{PERIOD_KEY[pname]}"] = f"{rec['n']:,}"
    lines.append(f"\\quad {pname} & {rec['n']:,} & " + " & ".join(cells) + r" \\")
    if pname == "2020 onward":
        lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_combination_sub.tex", lines)
pd.DataFrame(sub).T.to_csv(pu.TAB / "tab_combination_sub.csv", float_format="%.6f")
macros["cFirstPre"] = pu.long_date(cs.index[0])


# %% 5. Figure: real-time weights and cumulative QLIKE differences ----------------
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 4.8), sharex=True)
for start, end in pu.EPISODES.values():
    for ax in (ax_a, ax_b):
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=pu.SHADE, lw=0, zorder=0)
ax_a.plot(cs.index, cs["w_vix"], color=pu.GOLD, lw=1.1, label="(B) weight on the VIX, $w_t$")
ax_a.plot(cs.index, cs["b_vix_t"], color=pu.BLUE, lw=0.7, ls="--", label="(C) VIX slope $b_{1t}$")
ax_a.plot(cs.index, cs["b_gjr_t"], color=pu.PURPLE, lw=0.7, ls="--", label="(C) GJR slope $b_{2t}$")
ax_a.axhline(0.5, color=pu.INK, lw=0.5, ls=":")
ax_a.set_ylabel("Weight / slope")
ax_a.set_title(f"(a) Real-time combination weights (rolling {COMB_WINDOW} known origins; dotted line: equal weights)",
               loc="left")
ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, ncol=3)
for col, b_, ls in (("f_comb_eq", "f_vix", "-"), ("f_comb_w", "f_vix", "--"),
                    ("f_comb_eq", PARTNER, "-"), ("f_comb_w", PARTNER, "--")):
    color = pu.BLUE if b_ == "f_vix" else pu.PURPLE
    tag = "A" if col == "f_comb_eq" else "B"
    ax_b.plot(cs.index, np.cumsum(L("qlike", col) - L("qlike", b_)), color=color, lw=0.9, ls=ls,
              label=f"{tag} minus {'VIX' if b_ == 'f_vix' else 'GJR'}")
ax_b.axhline(0, color=pu.INK, lw=0.5)
ax_b.set_ylabel("Cumulative QLIKE\ndifference")
ax_b.set_title("(b) Cumulative sum of daily QLIKE loss: combination minus VIX / minus GJR (down = combination better)",
               loc="left")
ax_b.legend(loc="lower left", frameon=False, ncol=4)
ax_b.xaxis.set_major_locator(mdates.YearLocator(5))
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_combination.pdf")
if pu.INTERACTIVE:
    plt.show()
plt.close("all")
print("Wrote output/figures/fig_combination.pdf")


# %% 6. Numbers quoted in the paper -> LaTeX macros (block 05) -----------------
pu.write_macros("05", macros)
print("Done.")
