# =============================================================================
# 04_extensions.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Step 4 of the replication pipeline: the two extensions of the
#           core comparison.
#           (A) Variance risk premium. The gap G_t = VIX_t - RV_t(next 21 days)
#               (vol. points; column iv_rv_spread from script 01) is tested for
#               predictability from its own past, and two real-time estimates
#               of it are subtracted from the VIX: the expanding mean of all
#               past gaps, and an expanding-window AR forecast. Losses of the
#               premium-adjusted VIX are compared with the raw VIX.
#               (The GARCH-family forecasts it is compared with have an AR(1)
#               mean; see code/02_forecasts.py.)
#           (B) Two-state Markov regime-switching model for log VIX
#               (statsmodels MarkovRegression). Forecast losses are compared
#               across calm and stressed regimes identified in REAL TIME
#               (filtered probabilities from a model re-estimated each year on
#               past data only). Full-sample smoothed probabilities are used
#               for description only. HAR-RV (script 02) is included in
#               the regime comparison.
#
# INPUTS  : data/clean/daily_panel.csv     (from code/01_data_memo.py)
#           data/clean/oos_forecasts.csv   (from code/02_forecasts.py)
#
# OUTPUTS : data/clean/oos_extensions.csv            adjusted forecasts + regime probabilities
#           output/tables/tab_vrp_predict.tex/.csv    Table: is the gap predictable?
#           output/tables/tab_vrp_losses.tex/.csv     Table: premium-adjusted VIX losses
#           output/tables/tab_vrp_subsample.tex/.csv  Table: adjusted/raw VIX by period
#           output/tables/tab_regime_params.tex/.csv  Table: Markov-switching estimates
#           output/tables/tab_regime_losses.tex/.csv  Table: losses by regime
#           output/tables/regime_fit_log.csv          every real-time re-estimation
#           output/figures/fig_vrp.pdf                Figure: gap and its real-time estimates
#           output/figures/fig_regimes.pdf            Figure: regimes and probabilities
#           output/tables/results_numbers.tex         macros (block 04)
#
# USAGE   : From the repository root:  python code/04_extensions.py  (about 1 minute)
# =============================================================================

# %% 0. Imports ---------------------------------------------------------------
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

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

FLOOR = 1.0            # lower bound (vol. points) for a premium-adjusted forecast; keeps QLIKE defined
MS_REFIT_EVERY = 252   # real-time regime model re-estimated once a year (252 trading days)
KEY = {"f_vix": "Vix", "f_rw": "Rw", "f_garch": "Garch", "f_gjr": "Gjr", "f_egarch": "Egarch", "f_har": "Har",
       "f_vix_adj": "VixAdj", "f_vix_ar": "VixAr"}
LAB = {**pu.CORE_FORECASTS, "f_vix_adj": "VIX $-$ mean gap", "f_vix_ar": "VIX $-$ AR gap"}

panel = pu.load_panel()
fc = pd.read_csv(pu.CLEAN / "oos_forecasts.csv", parse_dates=["date"], index_col="date")
oos = fc.index
macros = {}


# %% A1. The gap and what is known when ----------------------------------------
# G_s = VIX_s - RV_s(next) needs returns s+1..s+21, so it becomes known only at
# the close of day s+21. A real-time forecaster at origin t can therefore use
# G_s only for s <= t-21. Every estimate below respects that lag.
G = panel["iv_rv_spread"]                       # vol. points, from script 01
pos = pd.Series(np.arange(len(panel)), index=panel.index)
G_known = G.shift(pu.H)                          # value at t = G_{t-21}, the latest known gap

# Expanding mean of all known gaps (since January 1990).
cum_sum = G_known.fillna(0).cumsum()
cum_n = G_known.notna().cumsum()
gap_mean = (cum_sum / cum_n).rename("gap_mean")

# Expanding AR forecast: G_t = c + phi * G_{t-21}. At origin t the regression
# can use pairs (G_s, G_{s-21}) with G_s known, i.e. s <= t-21. Running sums
# make the daily re-estimation exact and fast.
y_pair = G_known                                  # G_s with s = t-21 ... known at t
x_pair = G.shift(2 * pu.H)                        # its regressor G_{s-21}
ok = y_pair.notna() & x_pair.notna()
yv, xv = y_pair.where(ok, 0.0), x_pair.where(ok, 0.0)
n_ = ok.cumsum()
sx, sy = xv.cumsum(), yv.cumsum()
sxx, sxy = (xv * xv).cumsum(), (xv * yv).cumsum()
phi_t = (sxy - sx * sy / n_) / (sxx - sx**2 / n_)
c_t = (sy - phi_t * sx) / n_
gap_ar = (c_t + phi_t * G_known).rename("gap_ar")   # forecast of G_t made at t

ext = pd.DataFrame(index=oos)
ext.index.name = "date"
ext["rv21_fwd"] = fc["rv21_fwd"]
ext["gap"] = G.reindex(oos)
ext["gap_mean"] = gap_mean.reindex(oos)
ext["gap_ar"] = gap_ar.reindex(oos)
ext["phi_t"] = phi_t.reindex(oos)
raw_adj = fc["f_vix"] - ext["gap_mean"]
raw_ar = fc["f_vix"] - ext["gap_ar"]
ext["f_vix_adj"] = raw_adj.clip(lower=FLOOR)
ext["f_vix_ar"] = raw_ar.clip(lower=FLOOR)
n_floor_adj, n_floor_ar = int((raw_adj < FLOOR).sum()), int((raw_ar < FLOOR).sum())
assert ext[["gap_mean", "gap_ar"]].notna().all().all()


# %% A2. Is the gap predictable from its own past? (Table: tab_vrp_predict) ----
# In-sample test on the full sample: regress G_t on the latest gap known at t,
# G_{t-21}, with Newey-West errors (21 lags, overlapping windows).
d = pd.concat([G.rename("g"), G.shift(pu.H).rename("g_lag")], axis=1).dropna()
b, se, r2, V = pu.ols_hac(d["g"].to_numpy(), d["g_lag"].to_numpy(), pu.MZ_LAGS)
_, _, p_phi = pu.wald_test(b, V, np.array([[0, 1.0]]), np.array([0.0]))
# Out-of-sample: does the AR forecast of the gap beat the expanding mean?
# Out-of-sample R^2 = 1 - MSE(AR) / MSE(mean); positive means the past gap helps.
e_mean = (ext["gap"] - ext["gap_mean"]).to_numpy()
e_ar = (ext["gap"] - ext["gap_ar"]).to_numpy()
r2_oos = 1 - np.mean(e_ar**2) / np.mean(e_mean**2)
_, dm_gap, p_dm_gap = pu.dm_test(e_ar**2, e_mean**2)
pred = {"c": b[0], "se_c": se[0], "phi": b[1], "se_phi": se[1], "r2": r2, "p_phi": p_phi, "n": len(d),
        "r2_oos": r2_oos, "dm_ar_vs_mean": dm_gap, "p_dm": p_dm_gap,
        "mse_gap_mean": np.mean(e_mean**2), "mse_gap_ar": np.mean(e_ar**2)}
pd.Series(pred).to_csv(pu.TAB / "tab_vrp_predict.csv", header=["value"])
lines = [r"\begin{tabular}{@{}l r@{}}", r"\toprule",
         r"\multicolumn{2}{@{}l}{\emph{Panel A: in-sample, $G_t = c + \phi\, G_{t-21} + u_t$, full sample}} \\",
         rf"$c$ & {pu.fmt(b[0])} ({pu.fmt(se[0])}) \\",
         rf"$\phi$ & {pu.fmt(b[1], 3)} ({pu.fmt(se[1], 3)}) \\",
         rf"$p$-value, $\phi = 0$ & {pu.fmt_p(p_phi)} \\",
         rf"$R^2$ & {pu.fmt(r2, 3)} \\",
         rf"$N$ & {len(d):,} \\", r"\addlinespace",
         r"\multicolumn{2}{@{}l}{\emph{Panel B: out-of-sample gap forecasts, evaluation period}} \\",
         rf"MSE, expanding mean of past gaps & {pu.fmt(pred['mse_gap_mean'], 2)} \\",
         rf"MSE, expanding AR forecast & {pu.fmt(pred['mse_gap_ar'], 2)} \\",
         rf"Out-of-sample $R^2$ of AR vs.\ mean & {pu.fmt(r2_oos, 3)} \\",
         rf"DM statistic, AR vs.\ mean ($p$) & {pu.fmt(dm_gap, 2)} ({pu.fmt_p(p_dm_gap)}) \\",
         r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_vrp_predict.tex", lines)
macros.update({"gapC": pu.fmt(b[0]), "gapSeC": pu.fmt(se[0]), "gapPhi": pu.fmt(b[1], 3),
               "gapSePhi": pu.fmt(se[1], 3), "gapPhiP": pu.fmt_p_text(p_phi), "gapRsq": pu.fmt(r2, 3),
               "gapN": f"{len(d):,}", "gapRsqOOS": pu.fmt(r2_oos, 3), "gapDm": pu.fmt(dm_gap, 2),
               "gapDmP": pu.fmt_p_text(p_dm_gap),
               "gapMeanFirst": pu.fmt(ext["gap_mean"].iloc[0], 2), "gapMeanLast": pu.fmt(ext["gap_mean"].iloc[-1], 2),
               "gapMeanMin": pu.fmt(ext["gap_mean"].min(), 2), "gapMeanMax": pu.fmt(ext["gap_mean"].max(), 2),
               "gapRealizedMeanOOS": pu.fmt(ext["gap"].mean(), 2),
               "phiFirst": pu.fmt(ext["phi_t"].iloc[0], 3), "phiLast": pu.fmt(ext["phi_t"].iloc[-1], 3),
               "shareAdjBelow": pu.fmt(100 * (ext["f_vix_adj"] < ext["rv21_fwd"]).mean(), 1),
               "nFloorAdj": str(n_floor_adj), "nFloorAr": str(n_floor_ar), "floorValue": pu.fmt(FLOOR, 1)})


# %% A3. Losses of the premium-adjusted VIX (Tables: tab_vrp_losses, tab_vrp_subsample)
rv = ext["rv21_fwd"].to_numpy()
allf = pd.concat([fc[list(pu.CORE_FORECASTS)], ext[["f_vix_adj", "f_vix_ar"]]], axis=1)


def loss(lname: str, col: str, sel=None) -> np.ndarray:
    """Daily loss `lname` of forecaster `col` on the evaluation origins (optionally a subset)."""
    v = pu.LOSSES[lname](rv, allf[col].to_numpy())
    return v if sel is None else v[sel]


ORDER = ["f_vix", "f_vix_adj", "f_vix_ar", "f_rw", "f_garch", "f_gjr", "f_egarch"]
rows = {}
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & Bias & \multicolumn{2}{c}{Ratio to random walk} & \multicolumn{3}{c}{DM (QLIKE) vs.} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
         r"Forecast & $\overline{RV-F}$ & MSE (var.) & QLIKE & raw VIX & GARCH(1,1) & GJR-GARCH \\", r"\midrule"]
for col in ORDER:
    f = allf[col].to_numpy()
    rm = loss("mse", col).mean() / loss("mse", "f_rw").mean()
    rq = loss("qlike", col).mean() / loss("qlike", "f_rw").mean()
    rec = {"bias": (rv - f).mean(), "ratio_mse": rm, "ratio_qlike": rq,
           "mse_k": loss("mse", col).mean() / 1e3, "qlike": loss("qlike", col).mean()}
    cells = []
    for b_ in ("f_vix", "f_garch", "f_gjr"):
        if col == b_ or (col in ("f_rw", "f_garch", "f_gjr", "f_egarch")):
            cells.append("")
            continue
        _, s, p = pu.dm_test(loss("qlike", col), loss("qlike", b_))
        rec[f"dm_qlike_vs_{b_}"], rec[f"p_qlike_vs_{b_}"] = s, p
        _, sm_, pm_ = pu.dm_test(loss("mse", col), loss("mse", b_))
        rec[f"dm_mse_vs_{b_}"], rec[f"p_mse_vs_{b_}"] = sm_, pm_
        cells.append(f"${pu.fmt(s, 2).replace('$', '')}{pu.stars(p)}$")
        if col == "f_vix":
            continue   # raw-VIX tests are already reported (and named) by script 03
        macros[f"dmQlike{KEY[col]}{KEY[b_]}"] = pu.fmt(s, 2)
        macros[f"dmQlikeP{KEY[col]}{KEY[b_]}"] = pu.fmt_p_text(p)
        macros[f"dmMse{KEY[col]}{KEY[b_]}"] = pu.fmt(sm_, 2)
        macros[f"dmMseP{KEY[col]}{KEY[b_]}"] = pu.fmt_p_text(pm_)
    rows[col] = rec
    lines.append(f"{LAB[col]} & {pu.fmt(rec['bias'])} & {pu.fmt(rm, 3)} & {pu.fmt(rq, 3)} & " + " & ".join(cells) + r" \\")
    if col == "f_vix_ar":
        lines.append(r"\addlinespace")
    k = KEY[col]
    macros.update({f"vrpBias{k}": pu.fmt(rec["bias"]), f"vrpRatioMse{k}": pu.fmt(rm, 3),
                   f"vrpRatioQlike{k}": pu.fmt(rq, 3)})
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_vrp_losses.tex", lines)
pd.DataFrame(rows).T.to_csv(pu.TAB / "tab_vrp_losses.csv", float_format="%.6f")
for col in ("f_vix_adj", "f_vix_ar"):
    k = KEY[col]
    macros[f"ratioQlike{k}ToVix"] = pu.fmt(loss("qlike", col).mean() / loss("qlike", "f_vix").mean(), 3)
    macros[f"ratioMse{k}ToVix"] = pu.fmt(loss("mse", col).mean() / loss("mse", "f_vix").mean(), 3)

# By period: loss of each adjusted VIX relative to the raw VIX (below 1 = adjustment helps).
PERIOD_KEY = {"Pre-2008": "Pre", "2008--2019": "Mid", "2020 onward": "Post",
              "GFC (Sep 2008--Mar 2009)": "Gfc", "COVID-19 (Feb 15--May 31, 2020)": "Covid",
              "2022 bear market (2022)": "Bear", "Yen carry unwind (Jul 15--Sep 15, 2024)": "Yen",
              "Tariff shock (Mar--May 2025)": "Tariff"}
periods = {**pu.SUBSAMPLES, **pu.EPISODES}
sub = {}
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & & Mean gap & \multicolumn{2}{c}{QLIKE ratio to raw VIX} & \multicolumn{2}{c}{MSE ratio to raw VIX} \\",
         r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Period (forecast origins) & $N$ & $\overline{G}$ & Mean gap & AR gap & Mean gap & AR gap \\", r"\midrule"]
for pname, (start, end) in periods.items():
    sel = (oos >= start) & (oos <= end)
    rec = {"n": int(sel.sum()), "mean_gap": ext["gap"].to_numpy()[sel].mean()}
    for col in ("f_vix_adj", "f_vix_ar"):
        for lname in ("qlike", "mse"):
            rec[f"{lname}_{col}"] = loss(lname, col, sel).mean() / loss(lname, "f_vix", sel).mean()
            macros[f"vrpSub{'Qlike' if lname == 'qlike' else 'Mse'}{KEY[col]}{PERIOD_KEY[pname]}"] = pu.fmt(rec[f"{lname}_{col}"], 3)
    macros[f"gapMean{PERIOD_KEY[pname]}"] = pu.fmt(rec["mean_gap"], 2)
    sub[pname] = rec
    lines.append(f"\\quad {pname} & {rec['n']:,} & {pu.fmt(rec['mean_gap'])} & {pu.fmt(rec['qlike_f_vix_adj'], 3)} & "
                 f"{pu.fmt(rec['qlike_f_vix_ar'], 3)} & {pu.fmt(rec['mse_f_vix_adj'], 3)} & {pu.fmt(rec['mse_f_vix_ar'], 3)} \\\\")
    if pname == "2020 onward":
        lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_vrp_subsample.tex", lines)
pd.DataFrame(sub).T.to_csv(pu.TAB / "tab_vrp_subsample.csv", float_format="%.6f")

# Figure: realized gap and its two real-time estimates.
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.plot(oos, ext["gap"], color=pu.GRAY, lw=0.4, label=r"Realized gap $G_t$ = VIX $-$ next-21-day RV (known at $t+21$)")
ax.plot(oos, ext["gap_ar"], color=pu.ORANGE, lw=0.7, label="Expanding AR forecast of the gap (known at $t$)")
ax.plot(oos, ext["gap_mean"], color=pu.BLUE, lw=1.4, label="Expanding mean of past gaps (known at $t$)")
ax.axhline(0, color=pu.INK, lw=0.5)
ax.set_ylim(max(ext["gap"].min(), -40), ext["gap"].max() + 12)
ax.set_ylabel("Vol. points")
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=7, ncol=1)
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_vrp.pdf")
plt.close(fig)
macros["nGapClipped"] = str(int((ext["gap"] < -40).sum()))


# %% B1. Markov regime-switching model for log VIX -----------------------------
# log VIX_t = mu_{S_t} + e_t, e_t ~ N(0, sigma^2_{S_t}), S_t in {calm, stressed}
# follows a first-order Markov chain. log VIX rather than VIX: the log removes
# most of the right skew (script 01), so a normal error within each regime is
# a reasonable approximation. Regimes are labeled after estimation by their
# mean: the regime with the higher mean is "stressed".
y = panel["log_vix"]


def fit_ms(endog: pd.Series, k: int, start=None):
    """Fit a k-state MarkovRegression with switching mean and variance.
    Returns the statsmodels results object (deterministic: no random starts)."""
    mod = MarkovRegression(endog.to_numpy(), k_regimes=k, trend="c", switching_variance=True)
    if start is None:
        # statsmodels' default starting values put one regime mean at 0 and the
        # optimizer collapses to a degenerate solution; start instead from
        # persistent regimes centred on quantiles of the data.
        q = np.quantile(endog, [0.3, 0.8] if k == 2 else [0.2, 0.55, 0.9])
        if k == 2:   # order: p[0->0], p[1->0], const[0..1], sigma2[0..1]
            start = np.r_[0.98, 0.02, q, 0.02, 0.05]
        else:        # order: p[0->0], p[1->0], p[2->0], p[0->1], p[1->1], p[2->1], const, sigma2
            start = np.r_[0.97, 0.015, 0.005, 0.025, 0.97, 0.025, q, 0.01, 0.02, 0.05]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.fit(start_params=start, disp=False, maxiter=500)


def stressed_index(res, k: int = 2) -> int:
    """Index of the regime with the highest mean of log VIX."""
    consts = [res.params[res.model.param_names.index(f"const[{j}]")] for j in range(k)]
    return int(np.argmax(consts))


ms2 = fit_ms(y, 2)
ms3 = fit_ms(y, 3)
hi = stressed_index(ms2)
lo = 1 - hi
pn = ms2.model.param_names
par = dict(zip(pn, ms2.params))
P = ms2.regime_transition[:, :, 0]               # P[i, j] = Pr(S_t = i | S_{t-1} = j)
p_stay = {s: P[s, s] for s in (lo, hi)}
smooth_hi = pd.Series(ms2.smoothed_marginal_probabilities[:, hi], index=y.index)
filt_full_hi = pd.Series(ms2.filtered_marginal_probabilities[:, hi], index=y.index)
ms_conv = {"ms2": bool(ms2.mle_retvals.get("converged", True)), "ms3": bool(ms3.mle_retvals.get("converged", True))}

# Table: full-sample estimates (description).
reg_rows = {}
for s, name in ((lo, "Calm"), (hi, "Stressed")):
    mu, s2 = par[f"const[{s}]"], par[f"sigma2[{s}]"]
    reg_rows[name] = {"mu_logvix": mu, "vix_level": np.exp(mu), "sd_logvix": np.sqrt(s2),
                      "p_stay": p_stay[s], "duration": 1 / (1 - p_stay[s]),
                      "share_smoothed": float((smooth_hi > 0.5).mean() if s == hi else (smooth_hi <= 0.5).mean())}
reg = pd.DataFrame(reg_rows).T
reg.to_csv(pu.TAB / "tab_regime_params.csv", float_format="%.6f")
lines = [r"\begin{tabular}{@{}l r r@{}}", r"\toprule", r" & Calm & Stressed \\", r"\midrule",
         r"Mean of $\log$ VIX, $\mu_s$ & " + " & ".join(pu.fmt(reg.loc[n, "mu_logvix"], 3) for n in ("Calm", "Stressed")) + r" \\",
         r"Implied VIX level, $e^{\mu_s}$ & " + " & ".join(pu.fmt(reg.loc[n, "vix_level"], 1) for n in ("Calm", "Stressed")) + r" \\",
         r"Std.\ dev.\ of $\log$ VIX, $\sigma_s$ & " + " & ".join(pu.fmt(reg.loc[n, "sd_logvix"], 3) for n in ("Calm", "Stressed")) + r" \\",
         r"Probability of staying, $p_{ss}$ & " + " & ".join(pu.fmt(reg.loc[n, "p_stay"], 4) for n in ("Calm", "Stressed")) + r" \\",
         r"Expected duration (trading days) & " + " & ".join(pu.fmt(reg.loc[n, "duration"], 0) for n in ("Calm", "Stressed")) + r" \\",
         r"Share of days (smoothed prob.\ $>0.5$) & " + " & ".join(pu.fmt(reg.loc[n, "share_smoothed"], 3) for n in ("Calm", "Stressed")) + r" \\",
         r"\midrule",
         rf"Log-likelihood, 2 states (3 states) & \multicolumn{{2}}{{r}}{{{pu.fmt(ms2.llf, 1)} ({pu.fmt(ms3.llf, 1)})}} \\",
         rf"BIC, 2 states (3 states) & \multicolumn{{2}}{{r}}{{{pu.fmt(ms2.bic, 1)} ({pu.fmt(ms3.bic, 1)})}} \\",
         r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_regime_params.tex", lines)
hi3 = stressed_index(ms3, 3)
consts3 = sorted(np.exp([ms3.params[ms3.model.param_names.index(f"const[{j}]")] for j in range(3)]))
macros.update({"msVixCalm": pu.fmt(reg.loc["Calm", "vix_level"], 1), "msVixStress": pu.fmt(reg.loc["Stressed", "vix_level"], 1),
               "msSdCalm": pu.fmt(reg.loc["Calm", "sd_logvix"], 3), "msSdStress": pu.fmt(reg.loc["Stressed", "sd_logvix"], 3),
               "msPCalm": pu.fmt(reg.loc["Calm", "p_stay"], 4), "msPStress": pu.fmt(reg.loc["Stressed", "p_stay"], 4),
               "msDurCalm": pu.fmt(reg.loc["Calm", "duration"], 0), "msDurStress": pu.fmt(reg.loc["Stressed", "duration"], 0),
               "msShareStress": pu.fmt(100 * reg.loc["Stressed", "share_smoothed"], 1),
               "msBicTwo": pu.fmt(ms2.bic, 1), "msBicThree": pu.fmt(ms3.bic, 1),
               "msThreeLevels": ", ".join(pu.fmt(v, 1) for v in consts3),
               "msConvTwo": "yes" if ms_conv["ms2"] else "no", "msConvThree": "yes" if ms_conv["ms3"] else "no"})


# %% B2. Real-time regime classification (filtered probabilities) --------------
# Re-estimate the 2-state model once a year on log VIX from January 1990 up to
# the re-estimation date only; then, with those parameters fixed, run the
# Hamilton filter forward. The filtered probability at t uses log VIX through t
# only, so the classification is available at each forecast origin.
oos_pos0 = panel.index.get_loc(oos[0])
oos_posN = panel.index.get_loc(oos[-1])
filt_rt = pd.Series(np.nan, index=panel.index)
rt_log, start = [], None
for tau in range(oos_pos0, oos_posN + 1, MS_REFIT_EVERY):
    block_end = min(tau + MS_REFIT_EVERY - 1, oos_posN)
    res_tau = fit_ms(y.iloc[:tau + 1], 2, start)
    k_hi = stressed_index(res_tau)
    start = res_tau.params
    mod_ext = MarkovRegression(y.iloc[:block_end + 1].to_numpy(), k_regimes=2, trend="c", switching_variance=True)
    filt = mod_ext.filter(res_tau.params).filtered_marginal_probabilities[:, k_hi]
    filt_rt.iloc[tau:block_end + 1] = filt[tau:block_end + 1]
    pr = dict(zip(res_tau.model.param_names, res_tau.params))
    rt_log.append({"refit_date": panel.index[tau].date(), "nobs": tau + 1,
                   "converged": bool(res_tau.mle_retvals.get("converged", True)),
                   "vix_calm": np.exp(pr[f"const[{1 - k_hi}]"]), "vix_stressed": np.exp(pr[f"const[{k_hi}]"]),
                   "loglik": res_tau.llf})
rt_log = pd.DataFrame(rt_log)
rt_log.to_csv(pu.TAB / "regime_fit_log.csv", index=False)
ext["p_stress_rt"] = filt_rt.reindex(oos)
ext["p_stress_smoothed"] = smooth_hi.reindex(oos)
ext["stressed"] = ext["p_stress_rt"] > 0.5
assert ext["p_stress_rt"].notna().all()
agree = (ext["stressed"] == (ext["p_stress_smoothed"] > 0.5)).mean()
macros.update({"msRefits": str(len(rt_log)), "msRefitNonconv": str(int((~rt_log["converged"]).sum())),
               "nStressRT": f"{int(ext['stressed'].sum()):,}", "nCalmRT": f"{int((~ext['stressed']).sum()):,}",
               "shareStressRT": pu.fmt(100 * ext["stressed"].mean(), 1),
               "msAgree": pu.fmt(100 * agree, 1),
               "msVixCalmRTmin": pu.fmt(rt_log["vix_calm"].min(), 1), "msVixCalmRTmax": pu.fmt(rt_log["vix_calm"].max(), 1),
               "msVixStressRTmin": pu.fmt(rt_log["vix_stressed"].min(), 1), "msVixStressRTmax": pu.fmt(rt_log["vix_stressed"].max(), 1)})


# %% B3. Forecast losses by real-time regime (Table: tab_regime_losses) --------
# Mean losses in each regime, ratios to the random walk, and a regime-specific
# Diebold-Mariano test: regress d_t = L(A) - L(B) on a constant and the
# stressed-regime dummy, with Newey-West errors (20 lags) on the FULL
# contiguous series, so the autocorrelation from overlapping windows is
# handled even though regime days are not contiguous.
st = ext["stressed"].to_numpy()


def regime_dm(a: str, b_: str, lname: str) -> dict:
    """Mean loss difference A - B in calm and stressed days with HAC t-statistics."""
    dd = loss(lname, a) - loss(lname, b_)
    coef, _, _, V = pu.ols_hac(dd, st.astype(float), pu.DM_LAGS)
    calm, stress = coef[0], coef[0] + coef[1]
    se_calm = np.sqrt(V[0, 0])
    se_stress = np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1])
    return {"t_calm": calm / se_calm, "p_calm": 2 * stats.norm.sf(abs(calm / se_calm)),
            "t_stress": stress / se_stress, "p_stress": 2 * stats.norm.sf(abs(stress / se_stress))}


def cell(t: float, p: float) -> str:
    """Format a t-statistic for a table cell, with significance stars."""
    return f"${pu.fmt(t, 2).replace('$', '')}{pu.stars(p)}$"


REG_FC = ["f_vix", "f_vix_adj", "f_rw", "f_garch", "f_gjr", "f_egarch", "f_har"]
reg_l = {}
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Calm regime} & \multicolumn{3}{c}{Stressed regime} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r" & QLIKE & \multicolumn{2}{c}{Ratio to RW} & QLIKE & \multicolumn{2}{c}{Ratio to RW} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){6-7}",
         r"Forecast & & QLIKE & MSE & & QLIKE & MSE \\", r"\midrule"]
for col in REG_FC:
    rec = {}
    for nm, sel in (("calm", ~st), ("stress", st)):
        rec[f"qlike_{nm}"] = loss("qlike", col, sel).mean()
        rec[f"rq_{nm}"] = rec[f"qlike_{nm}"] / loss("qlike", "f_rw", sel).mean()
        rec[f"rm_{nm}"] = loss("mse", col, sel).mean() / loss("mse", "f_rw", sel).mean()
        macros[f"reg{'Calm' if nm == 'calm' else 'Stress'}Qlike{KEY[col]}"] = pu.fmt(rec[f"rq_{nm}"], 3)
        macros[f"reg{'Calm' if nm == 'calm' else 'Stress'}Mse{KEY[col]}"] = pu.fmt(rec[f"rm_{nm}"], 3)
    reg_l[col] = rec
    lines.append(f"{LAB[col]} & {pu.fmt(rec['qlike_calm'], 3)} & {pu.fmt(rec['rq_calm'], 3)} & {pu.fmt(rec['rm_calm'], 3)} & "
                 f"{pu.fmt(rec['qlike_stress'], 3)} & {pu.fmt(rec['rq_stress'], 3)} & {pu.fmt(rec['rm_stress'], 3)} \\\\")
lines.append(r"\midrule")
lines.append(r"\multicolumn{7}{@{}l}{\emph{Regime-specific DM statistics, VIX vs.\ B (negative: VIX more accurate)}} \\")
lines.append(r"B & QLIKE & MSE & & QLIKE & MSE & \\")
for b_ in ("f_rw", "f_garch", "f_gjr", "f_egarch", "f_har"):
    cq, cm = regime_dm("f_vix", b_, "qlike"), regime_dm("f_vix", b_, "mse")
    reg_l[f"dm_vix_vs_{b_}"] = {**{f"qlike_{k}": v for k, v in cq.items()}, **{f"mse_{k}": v for k, v in cm.items()}}
    lines.append(f"\\quad {LAB[b_]} & {cell(cq['t_calm'], cq['p_calm'])} & {cell(cm['t_calm'], cm['p_calm'])} & & "
                 f"{cell(cq['t_stress'], cq['p_stress'])} & {cell(cm['t_stress'], cm['p_stress'])} & \\\\")
    for tag, c_ in (("Qlike", cq), ("Mse", cm)):
        macros[f"regDm{tag}CalmVix{KEY[b_]}"] = pu.fmt(c_["t_calm"], 2)
        macros[f"regDm{tag}StressVix{KEY[b_]}"] = pu.fmt(c_["t_stress"], 2)
        macros[f"regDm{tag}PCalmVix{KEY[b_]}"] = pu.fmt_p_text(c_["p_calm"])
        macros[f"regDm{tag}PStressVix{KEY[b_]}"] = pu.fmt_p_text(c_["p_stress"])
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_regime_losses.tex", lines)
pd.DataFrame(reg_l).T.to_csv(pu.TAB / "tab_regime_losses.csv", float_format="%.6f")
macros["rvMeanCalmRT"] = pu.fmt(rv[~st].mean(), 1)
macros["rvMeanStressRT"] = pu.fmt(rv[st].mean(), 1)
macros["gapMeanCalmRT"] = pu.fmt(ext["gap"].to_numpy()[~st].mean(), 2)
macros["gapMeanStressRT"] = pu.fmt(ext["gap"].to_numpy()[st].mean(), 2)

# Figure: VIX with real-time stressed days shaded; filtered vs smoothed probability.
fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
vix_o = panel["vix"].reindex(oos)
ax_a.fill_between(oos, 0, vix_o.max() * 1.05, where=ext["stressed"].to_numpy(), color=pu.SHADE, lw=0,
                  step="mid", label="Stressed (real-time filtered prob. > 0.5)")
ax_a.plot(oos, vix_o, color=pu.BLUE, lw=0.6, label="VIX")
ax_a.set_ylim(0, vix_o.max() * 1.05)
ax_a.set_ylabel("Index points")
ax_a.set_title("(a) VIX and the stressed regime identified in real time", loc="left")
ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, ncol=2)
ax_b.plot(oos, ext["p_stress_smoothed"], color=pu.GRAY, lw=2.0, label="Smoothed, full-sample model (uses future data; description only)")
ax_b.plot(oos, ext["p_stress_rt"], color=pu.ORANGE, lw=0.6, label="Filtered, re-estimated yearly on past data (real time)")
ax_b.set_ylim(-0.02, 1.25)
ax_b.set_ylabel("Pr(stressed)")
ax_b.set_title("(b) Probability of the stressed regime", loc="left")
ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=7, ncol=1)
ax_b.xaxis.set_major_locator(mdates.YearLocator(5))
ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_regimes.pdf")
if pu.INTERACTIVE:
    plt.show()
plt.close("all")
print("Wrote output/figures: fig_vrp.pdf, fig_regimes.pdf")

ext.to_csv(pu.CLEAN / "oos_extensions.csv", float_format="%.6f")
print("Wrote data/clean/oos_extensions.csv")


# %% C. Numbers quoted in the paper -> LaTeX macros (block 04) -----------------
macros["msRefitEvery"] = str(MS_REFIT_EVERY)
pu.write_macros("04", macros)
print("Done.")
