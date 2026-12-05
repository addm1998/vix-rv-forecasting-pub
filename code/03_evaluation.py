# =============================================================================
# 03_evaluation.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Step 3 of the replication pipeline. Evaluates the out-of-sample
#           forecasts built by code/02_forecasts.py:
#             (1) average losses (MSE and QLIKE on the variance scale, MSE on
#                 the volatility scale as a readable supplement);
#             (2) Mincer-Zarnowitz efficiency regressions with Newey-West
#                 standard errors (21 lags) and the joint test a=0, b=1;
#             (3) encompassing regressions of realized volatility on the VIX
#                 and one return-based forecast at a time, and their
#                 robustness to non-overlapping windows (levels and logs, as
#                 in Christensen and Prabhala 1998) and to the subsample;
#             (4) Diebold-Mariano tests of equal accuracy (Newey-West, 20 lags);
#             (5) the same comparisons by subsample and stress episode;
#             (6) robustness: expanding-window GARCH and HAR forecasts,
#                 constant-mean GARCH forecasts (the constant-mean specification)
#                 and Mincer-Zarnowitz regressions on non-overlapping windows.
#           The core forecasters are the VIX, the random walk, GARCH(1,1),
#           GJR-GARCH(1,1), EGARCH(1,1) (all three with an AR(1) mean) and
#           HAR-RV.
#
# INPUTS  : data/clean/oos_forecasts.csv   (from code/02_forecasts.py)
#
# OUTPUTS : data/clean/oos_losses.csv                daily losses, every forecaster
#           output/tables/tab_oos_losses.tex/.csv     Table: average losses
#           output/tables/tab_mz.tex/.csv             Table: Mincer-Zarnowitz
#           output/tables/tab_encompassing.tex/.csv   Table: encompassing
#           output/tables/tab_enc_robust.tex/.csv     Table: encompassing robustness
#           output/tables/tab_dm.tex/.csv             Table: Diebold-Mariano
#           output/tables/tab_subsample.tex/.csv      Table: loss ratios by subsample
#           output/tables/tab_subsample_dm.tex/.csv   Table: DM tests by subsample
#           output/tables/tab_robust_expanding.tex/.csv  Appendix table
#           output/tables/tab_robust_mean.tex/.csv       Appendix table
#           output/tables/tab_robust_har.tex/.csv        Appendix table
#           output/tables/tab_mz_nonoverlap.tex/.csv     Appendix table
#           output/figures/fig_oos_forecasts.pdf      Figure: forecasts vs realized
#           output/figures/fig_cum_loss.pdf           Figure: cumulative loss differences
#           output/tables/results_numbers.tex         macros (block 03)
#
# USAGE   : From the repository root:  python code/03_evaluation.py  (seconds)
# =============================================================================

# %% 0. Imports ---------------------------------------------------------------
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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

# Short letter-only keys used to build macro names (LaTeX allows letters only).
KEY = {"f_vix": "Vix", "f_rw": "Rw", "f_garch": "Garch", "f_gjr": "Gjr", "f_egarch": "Egarch", "f_har": "Har"}
RETURN_BASED = ("f_rw", "f_garch", "f_gjr", "f_egarch", "f_har")   # every forecaster that uses past returns only
MODELS = ("f_garch", "f_gjr", "f_egarch", "f_har")                 # the estimated models
FC = list(pu.CORE_FORECASTS)
LAB = pu.CORE_FORECASTS


# %% 1. Load forecasts and compute daily losses --------------------------------
fc = pd.read_csv(pu.CLEAN / "oos_forecasts.csv", parse_dates=["date"], index_col="date")
rv = fc["rv21_fwd"].to_numpy()

loss = {}
for col in fc.columns:
    if col.startswith("f_"):
        for lname, lfun in pu.LOSSES.items():
            loss[(lname, col)] = lfun(rv, fc[col].to_numpy())
loss = pd.DataFrame(loss, index=fc.index)
loss.columns = [f"{l}__{c}" for l, c in loss.columns]
loss.to_csv(pu.CLEAN / "oos_losses.csv", float_format="%.8f")


def L(lname: str, col: str, idx=None) -> np.ndarray:
    """Daily loss series `lname` ('mse', 'qlike', 'msevol') of forecaster `col`,
    optionally restricted to the boolean/index selector `idx`."""
    s = loss[f"{lname}__{col}"]
    return (s if idx is None else s[idx]).to_numpy()


macros = {"rvMeanOOS": pu.fmt(rv.mean(), 2),
          "critNormal": f"{stats.norm.ppf(0.975):.2f}",        # 5% two-sided, N(0,1)
          "critChiTwo": f"{stats.chi2.ppf(0.95, 2):.2f}",      # 5%, chi-square with 2 df
          "mzNoLags": "1"}


# %% 2. Average losses (Table: tab_oos_losses) ---------------------------------
# MSE on variances is reported in thousands of (%^2)^2 to keep the digits
# readable; ratios to the random walk are scale-free and are what the text
# discusses. A ratio below 1 means the forecaster beats the random walk.
rows = []
for col in FC:
    f = fc[col].to_numpy()
    rows.append({
        "forecast": LAB[col], "mean_f": f.mean(), "bias": (rv - f).mean(),
        "msevol": L("msevol", col).mean(), "mse_k": L("mse", col).mean() / 1e3,
        "qlike": L("qlike", col).mean(),
        "ratio_mse": L("mse", col).mean() / L("mse", "f_rw").mean(),
        "ratio_qlike": L("qlike", col).mean() / L("qlike", "f_rw").mean(),
    })
tab = pd.DataFrame(rows).set_index("forecast")
tab["rank_qlike"] = tab["qlike"].rank().astype(int)
tab["rank_mse"] = tab["mse_k"].rank().astype(int)
tab.to_csv(pu.TAB / "tab_oos_losses.csv", float_format="%.6f")

lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
         r" & Mean & Bias & MSE & MSE & QLIKE & \multicolumn{2}{c}{Ratio to random walk} \\",
         r"\cmidrule(l){7-8}",
         r"Forecast & forecast & $\overline{RV-F}$ & (vol.) & (var., $\times10^3$) & & MSE (var.) & QLIKE \\",
         r"\midrule"]
for col in FC:
    r_ = tab.loc[LAB[col]]
    lines.append(f"{LAB[col]} & {pu.fmt(r_.mean_f)} & {pu.fmt(r_.bias)} & {pu.fmt(r_.msevol, 1)} & "
                 f"{pu.fmt(r_.mse_k, 1)} & {pu.fmt(r_.qlike, 3)} & {pu.fmt(r_.ratio_mse, 3)} & {pu.fmt(r_.ratio_qlike, 3)} \\\\")
    k = KEY[col]
    macros[f"overpred{k}"] = pu.fmt(-r_.bias)   # average over-prediction, positive if F > RV
    macros.update({f"meanF{k}": pu.fmt(r_.mean_f), f"bias{k}": pu.fmt(r_.bias),
                   f"msevol{k}": pu.fmt(r_.msevol, 1), f"mse{k}": pu.fmt(r_.mse_k, 1),
                   f"qlike{k}": pu.fmt(r_.qlike, 3), f"ratioMse{k}": pu.fmt(r_.ratio_mse, 3),
                   f"ratioQlike{k}": pu.fmt(r_.ratio_qlike, 3),
                   f"rankQlike{k}": str(int(r_.rank_qlike)), f"rankMse{k}": str(int(r_.rank_mse))})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_oos_losses.tex", lines)
macros["bestQlike"] = tab["qlike"].idxmin()
macros["bestMse"] = tab["mse_k"].idxmin()
macros["bestQlikeGarchFamily"] = tab.loc[[LAB[c] for c in ("f_garch", "f_gjr", "f_egarch")], "qlike"].idxmin()
macros["bestQlikeModel"] = tab.loc[[LAB[c] for c in MODELS], "qlike"].idxmin()
macros["bestMseGarchFamily"] = tab.loc[[LAB[c] for c in ("f_garch", "f_gjr", "f_egarch")], "mse_k"].idxmin()
# Share of origins on which the VIX was above the realized outcome.
macros["shareVixAbove"] = pu.fmt(100 * (fc["f_vix"] > fc["rv21_fwd"]).mean(), 1)


# %% 3. Mincer-Zarnowitz regressions (Table: tab_mz) ---------------------------
# RV_t = a + b F_t + e_t. An unbiased, efficient forecast has a = 0 and b = 1.
# Overlapping 21-day targets make e_t autocorrelated (roughly MA(20)), hence
# Newey-West standard errors with 21 lags.


def mz_row(y: np.ndarray, f: np.ndarray, lags: int) -> dict:
    """Mincer-Zarnowitz regression of y on f with Newey-West errors and the
    joint Wald test a=0, b=1."""
    b, se, r2, V = pu.ols_hac(y, f, lags)
    w, _, p = pu.wald_test(b, V, np.eye(2), np.array([0.0, 1.0]))
    t_b1 = (b[1] - 1) / se[1]
    return {"a": b[0], "se_a": se[0], "b": b[1], "se_b": se[1], "r2": r2,
            "wald": w, "wald_p": p, "t_b_eq_1": t_b1, "n": len(y)}


def mz_table(sel: np.ndarray, lags: int, path: Path, macro_prefix: str) -> pd.DataFrame:
    """Run the MZ regression for each core forecaster on the origins `sel`,
    write the LaTeX table and return the results."""
    out = {}
    lines = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
             r"Forecast & $a$ & $b$ & $R^2$ & Wald $\chi^2_2$ ($a{=}0,b{=}1$) & $p$ \\", r"\midrule"]
    for col in FC:
        m = mz_row(rv[sel], fc[col].to_numpy()[sel], lags)
        out[LAB[col]] = m
        lines.append(f"{LAB[col]} & {pu.fmt(m['a'])} & {pu.fmt(m['b'], 3)} & {pu.fmt(m['r2'], 3)} & "
                     f"{pu.fmt(m['wald'], 1)} & {pu.fmt_p(m['wald_p'])} \\\\")
        lines.append(f" & ({pu.fmt(m['se_a'])}) & ({pu.fmt(m['se_b'], 3)}) & & & \\\\")
        k = KEY[col]
        macros.update({f"{macro_prefix}A{k}": pu.fmt(m["a"]), f"{macro_prefix}SeA{k}": pu.fmt(m["se_a"]),
                       f"{macro_prefix}B{k}": pu.fmt(m["b"], 3), f"{macro_prefix}SeB{k}": pu.fmt(m["se_b"], 3),
                       f"{macro_prefix}Rsq{k}": pu.fmt(m["r2"], 3), f"{macro_prefix}Wald{k}": pu.fmt(m["wald"], 1),
                       f"{macro_prefix}WaldP{k}": pu.fmt_p_text(m["wald_p"])})
    lines += [r"\bottomrule", r"\end{tabular}"]
    pu.write_tabular(path, lines)
    res = pd.DataFrame(out).T
    res.to_csv(path.with_suffix(".csv"), float_format="%.6f")
    return res


mz = mz_table(np.ones(len(fc), bool), pu.MZ_LAGS, pu.TAB / "tab_mz.tex", "mz")

# Robustness: non-overlapping windows (every 21st origin). Consecutive targets
# then share no days, so only mild serial correlation remains; 1 Newey-West lag.
nonoverlap = np.zeros(len(fc), bool)
nonoverlap[::pu.H] = True
mz_no = mz_table(nonoverlap, int(macros["mzNoLags"]), pu.TAB / "tab_mz_nonoverlap.tex", "mzno")
macros["nNonoverlap"] = f"{nonoverlap.sum():,}"


# %% 4. Encompassing regressions (Table: tab_encompassing) ---------------------
# RV_t = a + b1 VIX_t + b2 F_t + e_t with F a return-based forecast. If b2 = 0
# cannot be rejected, the VIX "encompasses" F: F adds nothing once the VIX is
# known. If b1 = 0 cannot be rejected, F encompasses the VIX.
enc = {}
lines = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
         r"Return-based forecast $F$ & $b_{\mathrm{VIX}}$ & $b_F$ & $R^2$ & $p$ ($b_F{=}0$) & $p$ ($b_{\mathrm{VIX}}{=}0$) \\",
         r"\midrule"]
for col in RETURN_BASED:
    X = np.column_stack([fc["f_vix"], fc[col]])
    b, se, r2, V = pu.ols_hac(rv, X, pu.MZ_LAGS)
    _, _, p_f = pu.wald_test(b, V, np.array([[0, 0, 1.0]]), np.array([0.0]))
    _, _, p_v = pu.wald_test(b, V, np.array([[0, 1.0, 0]]), np.array([0.0]))
    enc[LAB[col]] = {"a": b[0], "b_vix": b[1], "se_vix": se[1], "b_f": b[2], "se_f": se[2],
                     "r2": r2, "p_bf0": p_f, "p_bvix0": p_v}
    lines.append(f"{LAB[col]} & {pu.fmt(b[1], 3)} & {pu.fmt(b[2], 3)} & {pu.fmt(r2, 3)} & {pu.fmt_p(p_f)} & {pu.fmt_p(p_v)} \\\\")
    lines.append(f" & ({pu.fmt(se[1], 3)}) & ({pu.fmt(se[2], 3)}) & & & \\\\")
    k = KEY[col]
    macros.update({f"encBvix{k}": pu.fmt(b[1], 3), f"encSeVix{k}": pu.fmt(se[1], 3),
                   f"encBf{k}": pu.fmt(b[2], 3), f"encSeF{k}": pu.fmt(se[2], 3),
                   f"encRsq{k}": pu.fmt(r2, 3), f"encPf{k}": pu.fmt_p_text(p_f), f"encPvix{k}": pu.fmt_p_text(p_v)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_encompassing.tex", lines)
pd.DataFrame(enc).T.to_csv(pu.TAB / "tab_encompassing.csv", float_format="%.6f")

# Robustness of the encompassing result (Table: tab_enc_robust). Christensen
# and Prabhala (1998) found that implied volatility encompasses past realized
# volatility using NON-overlapping monthly windows and LOGS. Panel A repeats
# the regression on every 21st origin (1 Newey-West lag), in levels and in
# logs; Panel B re-runs the full-sample (overlapping) regression separately in
# each of the three long subsamples (21 Newey-West lags).


def enc_fit(y: np.ndarray, x_vix: np.ndarray, x_f: np.ndarray, lags: int) -> dict:
    """Encompassing regression y = a + b_vix x_vix + b_f x_f with Newey-West
    errors; returns both slopes and the Wald p-values of each slope = 0."""
    b, se, r2, V = pu.ols_hac(y, np.column_stack([x_vix, x_f]), lags)
    _, _, p_f = pu.wald_test(b, V, np.array([[0, 0, 1.0]]), np.array([0.0]))
    _, _, p_v = pu.wald_test(b, V, np.array([[0, 1.0, 0]]), np.array([0.0]))
    return {"b_vix": b[1], "b_f": b[2], "se_vix": se[1], "se_f": se[2], "r2": r2, "p_f": p_f, "p_vix": p_v}


SUBKEY = {"Pre-2008": "Pre", "2008--2019": "Mid", "2020 onward": "Post"}
encr = {}
lines = [r"\begin{tabular}{@{}l r r r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{Panel A: non-overlapping windows ($N=" + f"{nonoverlap.sum():,}" + r"$)} & \multicolumn{3}{c}{Panel B: $p$ ($b_F{=}0$) by subsample} \\",
         r"\cmidrule(lr){2-6}\cmidrule(l){7-9}",
         r" & \multicolumn{3}{c}{Levels} & \multicolumn{2}{c}{Logs} & & & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         r"Return-based forecast $F$ & $b_{\mathrm{VIX}}$ & $b_F$ & $p$ ($b_F{=}0$) & $b_F$ & $p$ ($b_F{=}0$) & Pre-2008 & 2008--2019 & 2020 on \\",
         r"\midrule"]
for col in RETURN_BASED:
    rec = {}
    lv = enc_fit(rv[nonoverlap], fc["f_vix"].to_numpy()[nonoverlap], fc[col].to_numpy()[nonoverlap], 1)
    lg = enc_fit(np.log(rv[nonoverlap]), np.log(fc["f_vix"].to_numpy()[nonoverlap]),
                 np.log(fc[col].to_numpy()[nonoverlap]), 1)
    rec.update({f"no_{k}": v for k, v in lv.items()})
    rec.update({f"nolog_{k}": v for k, v in lg.items()})
    cells_sub = []
    for pname, (start, end) in pu.SUBSAMPLES.items():
        sel = (fc.index >= start) & (fc.index <= end)
        sb = enc_fit(rv[sel], fc["f_vix"].to_numpy()[sel], fc[col].to_numpy()[sel], pu.MZ_LAGS)
        rec.update({f"{SUBKEY[pname]}_{k}": v for k, v in sb.items()})
        cells_sub.append(pu.fmt_p(sb["p_f"]))
        macros[f"encSub{KEY[col]}{SUBKEY[pname]}Bf"] = pu.fmt(sb["b_f"], 3)
        macros[f"encSub{KEY[col]}{SUBKEY[pname]}Bvix"] = pu.fmt(sb["b_vix"], 3)
        macros[f"encSub{KEY[col]}{SUBKEY[pname]}Pf"] = pu.fmt_p_text(sb["p_f"])
        macros[f"encSub{KEY[col]}{SUBKEY[pname]}Pvix"] = pu.fmt_p_text(sb["p_vix"])
    encr[LAB[col]] = rec
    lines.append(f"{LAB[col]} & {pu.fmt(lv['b_vix'], 3)} & {pu.fmt(lv['b_f'], 3)} & {pu.fmt_p(lv['p_f'])} & "
                 f"{pu.fmt(lg['b_f'], 3)} & {pu.fmt_p(lg['p_f'])} & " + " & ".join(cells_sub) + r" \\")
    lines.append(f" & ({pu.fmt(lv['se_vix'], 3)}) & ({pu.fmt(lv['se_f'], 3)}) & & ({pu.fmt(lg['se_f'], 3)}) & & & & \\\\")
    k = KEY[col]
    macros.update({f"encNoBvix{k}": pu.fmt(lv["b_vix"], 3), f"encNoBf{k}": pu.fmt(lv["b_f"], 3),
                   f"encNoPf{k}": pu.fmt_p_text(lv["p_f"]), f"encNoPvix{k}": pu.fmt_p_text(lv["p_vix"]),
                   f"encNoLogBvix{k}": pu.fmt(lg["b_vix"], 3), f"encNoLogBf{k}": pu.fmt(lg["b_f"], 3),
                   f"encNoLogPf{k}": pu.fmt_p_text(lg["p_f"]), f"encNoLogPvix{k}": pu.fmt_p_text(lg["p_vix"])})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_enc_robust.tex", lines)
pd.DataFrame(encr).T.to_csv(pu.TAB / "tab_enc_robust.csv", float_format="%.6f")


# %% 5. Diebold-Mariano tests (Table: tab_dm) ----------------------------------
# Convention used everywhere: "A vs B" uses d_t = L(A) - L(B); a NEGATIVE
# statistic means A has the lower average loss (A is more accurate).
DM_PAIRS = [("f_vix", "f_rw"), ("f_garch", "f_rw"), ("f_gjr", "f_rw"), ("f_egarch", "f_rw"), ("f_har", "f_rw"),
            ("f_vix", "f_garch"), ("f_vix", "f_gjr"), ("f_vix", "f_egarch"), ("f_vix", "f_har"),
            ("f_gjr", "f_garch"), ("f_egarch", "f_garch"), ("f_gjr", "f_har")]
dm_rows = {}
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{MSE (variance)} & \multicolumn{3}{c}{QLIKE} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Comparison (A vs.\ B) & Loss ratio A/B & DM & $p$ & Loss ratio A/B & DM & $p$ \\", r"\midrule"]
for a, b_ in DM_PAIRS:
    cells, rec = [], {}
    for lname in ("mse", "qlike"):
        _, stat, p = pu.dm_test(L(lname, a), L(lname, b_))
        ratio = L(lname, a).mean() / L(lname, b_).mean()
        cells += [pu.fmt(ratio, 3), pu.fmt(stat, 2), pu.fmt_p(p)]
        rec.update({f"{lname}_ratio": ratio, f"{lname}_dm": stat, f"{lname}_p": p})
        tag = "Mse" if lname == "mse" else "Qlike"
        macros[f"dm{tag}{KEY[a]}{KEY[b_]}"] = pu.fmt(stat, 2)
        macros[f"dm{tag}P{KEY[a]}{KEY[b_]}"] = pu.fmt_p_text(p)
    dm_rows[f"{LAB[a]} vs {LAB[b_]}"] = rec
    lines.append(f"{LAB[a]} vs.\\ {LAB[b_]} & " + " & ".join(cells) + r" \\")
    if (a, b_) in (("f_har", "f_rw"), ("f_vix", "f_har")):
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_dm.tex", lines)
pd.DataFrame(dm_rows).T.to_csv(pu.TAB / "tab_dm.csv", float_format="%.6f")


# %% 6. Subsamples and stress episodes (Tables: tab_subsample, tab_subsample_dm)
# Loss ratios relative to the random walk for each period (defined in
# project_utils before any result was computed). DM tests only for the three
# long periods: an episode of a few weeks contains too few independent 21-day
# windows for a long-run variance with 20 lags to be meaningful.
PERIOD_KEY = {"Pre-2008": "Pre", "2008--2019": "Mid", "2020 onward": "Post",
              "GFC (Sep 2008--Mar 2009)": "Gfc", "COVID-19 (Feb 15--May 31, 2020)": "Covid",
              "2022 bear market (2022)": "Bear", "Yen carry unwind (Jul 15--Sep 15, 2024)": "Yen",
              "Tariff shock (Mar--May 2025)": "Tariff"}
periods = {**pu.SUBSAMPLES, **pu.EPISODES}
sub_rows = {}
for pname, (start, end) in periods.items():
    sel = (fc.index >= start) & (fc.index <= end)
    rec = {"n": int(sel.sum()), "first": fc.index[sel].min().date(), "last": fc.index[sel].max().date(),
           "mean_rv": rv[sel].mean(), "mean_vix": fc["f_vix"].to_numpy()[sel].mean()}
    for col in FC:
        for lname in ("qlike", "mse"):
            rec[f"{lname}_{col}"] = L(lname, col, sel).mean()
            rec[f"ratio_{lname}_{col}"] = L(lname, col, sel).mean() / L(lname, "f_rw", sel).mean()
    sub_rows[pname] = rec
    pk = PERIOD_KEY[pname]
    macros[f"n{pk}"] = f"{rec['n']:,}"
    macros[f"rvMean{pk}"] = pu.fmt(rec["mean_rv"], 1)
    macros[f"vixMean{pk}"] = pu.fmt(rec["mean_vix"], 1)
    macros[f"first{pk}"] = pu.long_date(pd.Timestamp(rec["first"]))
    macros[f"last{pk}"] = pu.long_date(pd.Timestamp(rec["last"]))
    for col in FC:   # average forecast level in the period (under/over-prediction)
        macros[f"meanF{KEY[col]}{pk}"] = pu.fmt(fc[col].to_numpy()[sel].mean(), 1)
        rec[f"mean_{col}"] = fc[col].to_numpy()[sel].mean()
    for col in ("f_vix", "f_garch", "f_gjr", "f_egarch", "f_har"):
        macros[f"subQlike{KEY[col]}{pk}"] = pu.fmt(rec[f"ratio_qlike_{col}"], 3)
        macros[f"subMse{KEY[col]}{pk}"] = pu.fmt(rec[f"ratio_mse_{col}"], 3)
    # Which forecaster has the lowest QLIKE in this period?
    best = min(FC, key=lambda c: rec[f"qlike_{c}"])
    macros[f"bestQlike{pk}"] = LAB[best]
    best_m = min(FC, key=lambda c: rec[f"mse_{c}"])
    macros[f"bestMse{pk}"] = LAB[best_m]
sub = pd.DataFrame(sub_rows).T
sub.to_csv(pu.TAB / "tab_subsample.csv", float_format="%.6f")

lines = [r"\begin{tabular}{@{}l r r r r r r r r@{}}", r"\toprule",
         r" & & Mean & Mean & \multicolumn{5}{c}{Loss ratio to random walk} \\", r"\cmidrule(l){5-9}",
         r"Period (forecast origins) & $N$ & $RV$ & VIX & VIX & GARCH & GJR & EGARCH & HAR \\", r"\midrule"]
for lname, title in (("qlike", "Panel A: QLIKE"), ("mse", "Panel B: MSE (variance)")):
    lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
    for pname in periods:
        rec = sub_rows[pname]
        ratios = [rec[f"ratio_{lname}_{c}"] for c in ("f_vix", "f_garch", "f_gjr", "f_egarch", "f_har")]
        best = int(np.argmin(ratios))
        cells = [(r"\textbf{" + pu.fmt(x, 3) + "}") if (i == best and x < 1) else pu.fmt(x, 3)
                 for i, x in enumerate(ratios)]
        lines.append(f"\\quad {pname} & {rec['n']:,} & {pu.fmt(rec['mean_rv'], 1)} & {pu.fmt(rec['mean_vix'], 1)} & "
                     + " & ".join(cells) + r" \\")
        if pname == "2020 onward":
            lines.append(r"\addlinespace[2pt]")
    if lname == "qlike":
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_subsample.tex", lines)

sub_dm = {}
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{QLIKE} & \multicolumn{3}{c}{MSE (variance)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"VIX vs.\ & Pre-2008 & 2008--2019 & 2020 onward & Pre-2008 & 2008--2019 & 2020 onward \\", r"\midrule"]
for b_ in RETURN_BASED:
    cells = []
    for lname in ("qlike", "mse"):
        for pname, (start, end) in pu.SUBSAMPLES.items():
            sel = (fc.index >= start) & (fc.index <= end)
            _, stat, p = pu.dm_test(L(lname, "f_vix", sel), L(lname, b_, sel))
            sub_dm[(pname, lname, b_)] = (stat, p)
            cells.append(f"${pu.fmt(stat, 2).replace('$', '')}{pu.stars(p)}$")
            tag = "Mse" if lname == "mse" else "Qlike"
            macros[f"subDm{tag}Vix{KEY[b_]}{PERIOD_KEY[pname]}"] = pu.fmt(stat, 2)
            macros[f"subDm{tag}PVix{KEY[b_]}{PERIOD_KEY[pname]}"] = pu.fmt_p_text(p)
    lines.append(f"{LAB[b_]} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_subsample_dm.tex", lines)
pd.Series({f"{k[0]}|{k[1]}|{k[2]}": v[0] for k, v in sub_dm.items()}).to_csv(pu.TAB / "tab_subsample_dm.csv")


# %% 7. Robustness: expanding-window GARCH forecasts (Appendix table) ----------
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Ratio to random walk} & \multicolumn{2}{c}{DM (QLIKE) vs.\ VIX} & \multicolumn{2}{c}{DM (QLIKE) vs.\ rolling} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Expanding-window model & MSE (var.) & QLIKE & DM & $p$ & DM & $p$ \\", r"\midrule"]
rob = {}
for name in ("garch", "gjr", "egarch", "har"):
    col_e, col_r = f"f_{name}_exp", f"f_{name}"
    rm = L("mse", col_e).mean() / L("mse", "f_rw").mean()
    rq = L("qlike", col_e).mean() / L("qlike", "f_rw").mean()
    _, s_v, p_v = pu.dm_test(L("qlike", col_e), L("qlike", "f_vix"))
    _, s_r, p_r = pu.dm_test(L("qlike", col_e), L("qlike", col_r))
    rob[name] = {"ratio_mse": rm, "ratio_qlike": rq, "dm_vs_vix": s_v, "p_vs_vix": p_v, "dm_vs_roll": s_r, "p_vs_roll": p_r}
    lines.append(f"{LAB[col_r]} & {pu.fmt(rm, 3)} & {pu.fmt(rq, 3)} & {pu.fmt(s_v, 2)} & {pu.fmt_p(p_v)} & {pu.fmt(s_r, 2)} & {pu.fmt_p(p_r)} \\\\")
    k = KEY[col_r]
    macros.update({f"expRatioQlike{k}": pu.fmt(rq, 3), f"expRatioMse{k}": pu.fmt(rm, 3),
                   f"expDmVix{k}": pu.fmt(s_v, 2), f"expDmRoll{k}": pu.fmt(s_r, 2),
                   f"expDmRollP{k}": pu.fmt_p_text(p_r)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_robust_expanding.tex", lines)
pd.DataFrame(rob).T.to_csv(pu.TAB / "tab_robust_expanding.csv", float_format="%.6f")

# Robustness: constant-mean GARCH forecasts, i.e. the constant-mean specification
# (Appendix table tab_robust_mean). Does the AR(1) mean change the results?
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{QLIKE ratio to random walk} & \multicolumn{2}{c}{DM (QLIKE), AR(1) vs.\ constant} & \multicolumn{2}{c}{DM (QLIKE), constant vs.\ VIX} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Model & AR(1) mean & Constant mean & DM & $p$ & DM & $p$ \\", r"\midrule"]
robm = {}
for name in ("garch", "gjr", "egarch"):
    col_a, col_c = f"f_{name}", f"f_{name}_cm"
    ra = L("qlike", col_a).mean() / L("qlike", "f_rw").mean()
    rc = L("qlike", col_c).mean() / L("qlike", "f_rw").mean()
    rcm = L("mse", col_c).mean() / L("mse", "f_rw").mean()
    _, s_ac, p_ac = pu.dm_test(L("qlike", col_a), L("qlike", col_c))
    _, s_cv, p_cv = pu.dm_test(L("qlike", col_c), L("qlike", "f_vix"))
    _, sm_ac, pm_ac = pu.dm_test(L("mse", col_a), L("mse", col_c))
    robm[name] = {"ratio_qlike_ar1": ra, "ratio_qlike_const": rc, "ratio_mse_const": rcm, "dm_ar_vs_const": s_ac,
                  "p_ar_vs_const": p_ac, "dm_mse_ar_vs_const": sm_ac, "p_mse_ar_vs_const": pm_ac,
                  "dm_const_vs_vix": s_cv, "p_const_vs_vix": p_cv,
                  "max_abs_diff_vol": float((fc[col_a] - fc[col_c]).abs().max()),
                  "mean_abs_diff_vol": float((fc[col_a] - fc[col_c]).abs().mean())}
    lines.append(f"{LAB[col_a]} & {pu.fmt(ra, 3)} & {pu.fmt(rc, 3)} & {pu.fmt(s_ac, 2)} & {pu.fmt_p(p_ac)} & "
                 f"{pu.fmt(s_cv, 2)} & {pu.fmt_p(p_cv)} \\\\")
    k = KEY[col_a]
    macros.update({f"cmRatioQlike{k}": pu.fmt(rc, 3), f"cmRatioMse{k}": pu.fmt(rcm, 3),
                   f"cmDmArConst{k}": pu.fmt(s_ac, 2), f"cmDmArConstP{k}": pu.fmt_p_text(p_ac),
                   f"cmDmConstVix{k}": pu.fmt(s_cv, 2), f"cmDmConstVixP{k}": pu.fmt_p_text(p_cv),
                   f"cmMeanAbsDiff{k}": pu.fmt(robm[name]["mean_abs_diff_vol"], 2),
                   f"cmMaxAbsDiff{k}": pu.fmt(robm[name]["max_abs_diff_vol"], 2)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_robust_mean.tex", lines)

# Robustness: HAR-RV specifications (Appendix table tab_robust_har). The
# volatility-scale version was added AFTER the main results were seen and is
# labeled post hoc in the paper.
HAR_VARIANTS = {"f_har": "Variances, rolling window (main)", "f_har_exp": "Variances, expanding window",
                "f_har_vol": "Volatilities, rolling window (post hoc)"}
lines = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Ratio to random walk} & \multicolumn{2}{c}{DM (QLIKE) vs.\ VIX} & \multicolumn{2}{c}{DM (QLIKE) vs.\ GJR} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"HAR-RV estimated on & Bias & QLIKE & MSE (var.) & DM & $p$ & DM & $p$ \\", r"\midrule"]
robh = {}
for col, lab in HAR_VARIANTS.items():
    f = fc[col].to_numpy()
    rq = L("qlike", col).mean() / L("qlike", "f_rw").mean()
    rm = L("mse", col).mean() / L("mse", "f_rw").mean()
    _, s_v, p_v = pu.dm_test(L("qlike", col), L("qlike", "f_vix"))
    _, s_g, p_g = pu.dm_test(L("qlike", col), L("qlike", "f_gjr"))
    robh[col] = {"bias": (rv - f).mean(), "ratio_qlike": rq, "ratio_mse": rm, "dm_vs_vix": s_v, "p_vs_vix": p_v,
                 "dm_vs_gjr": s_g, "p_vs_gjr": p_g}
    lines.append(f"{lab} & {pu.fmt((rv - f).mean())} & {pu.fmt(rq, 3)} & {pu.fmt(rm, 3)} & {pu.fmt(s_v, 2)} & "
                 f"{pu.fmt_p(p_v)} & {pu.fmt(s_g, 2)} & {pu.fmt_p(p_g)} \\\\")
    k = {"f_har": "Main", "f_har_exp": "Exp", "f_har_vol": "Vol"}[col]
    macros.update({f"harRob{k}RatioQlike": pu.fmt(rq, 3), f"harRob{k}RatioMse": pu.fmt(rm, 3),
                   f"harRob{k}Bias": pu.fmt((rv - f).mean()), f"harRob{k}DmVix": pu.fmt(s_v, 2),
                   f"harRob{k}DmVixP": pu.fmt_p_text(p_v), f"harRob{k}DmGjr": pu.fmt(s_g, 2),
                   f"harRob{k}DmGjrP": pu.fmt_p_text(p_g)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_robust_har.tex", lines)
pd.DataFrame(robh).T.to_csv(pu.TAB / "tab_robust_har.csv", float_format="%.6f")
# Calm-period over-prediction of the main HAR (diagnostic quoted in the text).
calm = (fc.index >= "2003-06-01") & (fc.index <= "2007-06-30")
macros.update({"harCalmMeanF": pu.fmt(fc["f_har"][calm].mean(), 1), "harCalmMeanRv": pu.fmt(rv[calm].mean(), 1),
               "harCalmMeanGjr": pu.fmt(fc["f_gjr"][calm].mean(), 1)})
pd.DataFrame(robm).T.to_csv(pu.TAB / "tab_robust_mean.csv", float_format="%.6f")


# %% 8. Figures -----------------------------------------------------------------
# Figure: realized volatility against the forecasts over the evaluation period,
# with a zoom on 2020 where the forecasters differ most visibly.
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 5.2), gridspec_kw={"height_ratios": [1.2, 1]})
ax_a.plot(fc.index, fc["rv21_fwd"], color=pu.ORANGE, lw=0.6, label="Realized vol., next 21 days (target)")
ax_a.plot(fc.index, fc["f_vix"], color=pu.BLUE, lw=0.6, label="VIX")
ax_a.plot(fc.index, fc["f_garch"], color=pu.GREEN, lw=0.6, label="GARCH(1,1)")
ax_a.set_ylabel("Annualized %")
ax_a.set_title("(a) Forecasts made at each origin vs. the realized volatility of the following 21 days", loc="left")
ax_a.legend(loc="upper left", frameon=False, ncol=3)
ax_a.xaxis.set_major_locator(mdates.YearLocator(5))
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
z = fc.loc["2020-01-01":"2020-12-31"]
for col, ls in (("rv21_fwd", "-"), ("f_vix", "-"), ("f_rw", "--"), ("f_garch", "-"), ("f_gjr", "-"), ("f_egarch", "-"), ("f_har", ":")):
    lab = "Realized (target)" if col == "rv21_fwd" else LAB[col]
    ax_b.plot(z.index, z[col], color=pu.FORECAST_COLORS[col], lw=1.1 if col == "rv21_fwd" else 0.8, ls=ls, label=lab)
ax_b.set_ylabel("Annualized %")
ax_b.set_title("(b) Zoom: forecast origins in 2020", loc="left")
ax_b.legend(loc="upper right", frameon=False, ncol=2)
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_oos_forecasts.pdf")

# Figure: cumulative loss difference relative to the random walk. A line that
# trends DOWN means the forecaster is beating the random walk over that stretch;
# jumps show which episodes decide the overall ranking.
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
for ax, lname, title in ((ax_a, "qlike", "(a) QLIKE"), (ax_b, "mse", r"(b) MSE on variances ($\times 10^6$)")):
    for start, end in pu.EPISODES.values():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=pu.SHADE, lw=0, zorder=0)
    for col in ("f_vix", "f_garch", "f_gjr", "f_egarch", "f_har"):
        d = np.cumsum(L(lname, col) - L(lname, "f_rw"))
        if lname == "mse":
            d = d / 1e6
        ax.plot(fc.index, d, color=pu.FORECAST_COLORS[col], lw=0.9, label=LAB[col])
    ax.axhline(0, color=pu.INK, lw=0.5)
    ax.set_ylabel("Cumulative loss\nminus random walk")
    ax.set_title(title + ": cumulative sum of daily loss minus random-walk loss (shaded: stress episodes)", loc="left")
ax_a.legend(loc="lower left", frameon=False, ncol=5)
ax_b.xaxis.set_major_locator(mdates.YearLocator(5))
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_cum_loss.pdf")
if pu.INTERACTIVE:
    plt.show()
plt.close("all")
print("Wrote output/figures: fig_oos_forecasts.pdf, fig_cum_loss.pdf")


# %% 9. Numbers quoted in the paper -> LaTeX macros (block 03) -----------------
pu.write_macros("03", macros)
print("Done.")
