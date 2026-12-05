# =============================================================================
# 02_forecasts.py
# -----------------------------------------------------------------------------
# PROJECT : Does the VIX forecast S&P 500 realized volatility better than
#           GARCH-family models?  (ECON-5371, UTEP, Fall 2026)
#
# PURPOSE : Step 2 of the replication pipeline. Builds every out-of-sample
#           forecast of next-21-day realized volatility used in the paper:
#             (1) checks that returns, the target and the forecast origins
#                 line up day by day (no look-ahead);
#             (2) the VIX forecast and the random-walk forecast;
#             (3) GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1) forecasts with an
#                 AR(1) mean equation from a rolling 2,500-day estimation
#                 window, re-estimated every 21 trading days (main design);
#                 the same models from an expanding window, and with a
#                 constant mean (two robustness checks);
#             (4) HAR-RV forecasts (Corsi 2009): OLS of next-21-day realized
#                 variance on daily, weekly and monthly realized variance,
#                 same rolling window and refit frequency (plus expanding, and
#                 a post-hoc volatility-scale version for robustness);
#             (5) diagnostics of the initial-window fits (incl. the choice of
#                 the AR(1) mean) and of the parameter paths, and a log of
#                 every fit that did not converge.
#
# INPUTS  : data/clean/daily_panel.csv   (from code/01_data_memo.py)
#           data/raw/yahoo_gspc.csv      (read only, for the unbroken return series)
#
# OUTPUTS : data/clean/oos_forecasts.csv          one row per forecast origin
#           output/tables/alignment_checks.csv    data-alignment checks (all must pass)
#           output/tables/garch_fit_log.csv       every GARCH re-estimation: parameters,
#                                                 log-likelihood, convergence flag
#           output/tables/garch_nonconverged.csv  fits with convergence_flag != 0
#           output/tables/har_fit_log.csv         every HAR re-estimation: coefficients
#           output/tables/tab_garch_initial.tex/.csv  Table: initial-window estimates
#           output/tables/tab_garch_paths.tex/.csv    Table: parameter paths summary
#           output/tables/tab_har.tex/.csv        Table: HAR-RV estimates
#           output/figures/fig_garch_params.pdf   Figure: parameter paths over refits
#           output/tables/results_numbers.tex     macros (block 02)
#
# USAGE   : From the repository root:  python code/02_forecasts.py
#           (about 3-4 minutes; the EGARCH simulation forecasts dominate).
# =============================================================================

# %% 0. Imports ---------------------------------------------------------------
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

try:
    _CODE_DIR = Path(__file__).resolve().parent
except NameError:  # interactive console: the working directory must be the repository root
    _CODE_DIR = Path.cwd() / "code"
if not (_CODE_DIR / "project_utils.py").exists():
    raise FileNotFoundError(f"project_utils.py not found in {_CODE_DIR}. "
                            "Run this script as a file, or start the console at the repository root.")
sys.path.insert(0, str(_CODE_DIR))
import project_utils as pu  # noqa: E402  (shared definitions for scripts 02-05)

np.random.seed(pu.SEED)
pu.set_plot_style()

# Number of simulated paths per origin for EGARCH multi-step forecasts.
# EGARCH has no closed-form multi-step variance forecast, so arch simulates it.
EGARCH_SIMS = 5000

# The three GARCH-family specifications. All use daily returns in percent and
# normally distributed innovations (the baseline specification). EGARCH
# includes the asymmetry term (o=1), which is the defining feature of Nelson
# (1991).
SPECS = {
    "garch": dict(vol="GARCH", p=1, o=0, q=1),
    "gjr": dict(vol="GARCH", p=1, o=1, q=1),
    "egarch": dict(vol="EGARCH", p=1, o=1, q=1),
}
LABELS = {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)", "egarch": "EGARCH(1,1)"}

# Mean equations. MAIN design: AR(1), r_t = mu + phi r_{t-1} + eps_t. It was
# chosen on the initial window only (section 4 below): with a constant mean the
# Ljung-Box test rejects "no autocorrelation" in the standardized residuals at
# 1% for all three models; AR(1) lowers BIC for all three and removes the
# rejection, AR(2) raises BIC again. The constant-mean specification is
# kept as a robustness check (columns f_<model>_cm).
MEANS = {"ar1": dict(mean="AR", lags=1), "const": dict(mean="Constant")}
MAIN_MEAN = "ar1"

# HAR-RV: lags (in trading days) of the three realized-variance components and
# the lower bound for a forecast (1 vol. point, as in script 04) in case the
# fitted variance is ever non-positive.
HAR_LAGS = {"d": 1, "w": 5, "m": 22}
HAR_FLOOR = 1.0


# %% 1. Load data and check alignment -----------------------------------------
# The target rv21_fwd(t) is built in script 01 on the S&P 500 calendar from the
# 21 returns AFTER day t. A GARCH forecast made at the close of day t for steps
# h = 1..21 covers exactly those days only if the S&P 500 calendar and the
# panel calendar coincide over the evaluation period. These checks prove that.

panel = pu.load_panel()
ret = pu.load_spx_returns()                     # unbroken S&P 500 calendar
checks = []


def add_check(name: str, value, passed: bool) -> None:
    """Record one alignment check; stop the script if it fails."""
    checks.append({"check": name, "value": value, "passed": bool(passed)})
    if not passed:
        raise AssertionError(f"Alignment check failed: {name} ({value})")


# (a) The panel's returns are the S&P 500-calendar returns on panel dates.
diff_ret = (panel["ret"] - ret.reindex(panel.index)).abs().max()
add_check("max |panel ret - S&P-calendar ret| on panel dates", f"{diff_ret:.2e}", diff_ret < 1e-5)

# (b) Recompute the target from the S&P 500 calendar: RV over days t+1..t+21.
rv_trail = np.sqrt(pu.TRADING_DAYS / pu.H * (ret**2).rolling(pu.H).sum())
rv_fwd = rv_trail.shift(-pu.H)
diff_rv = (panel["rv21_fwd"] - rv_fwd.reindex(panel.index)).abs().max()
add_check("max |panel rv21_fwd - recomputed target|", f"{diff_rv:.2e}", diff_rv < 1e-5)

# (c) The target uses only FUTURE returns: rv21_fwd(t) = rv21_trail(t+21).
shifted = panel["rv21_trail"].reindex(ret.index).shift(-pu.H).reindex(panel.index)
diff_shift = (panel["rv21_fwd"] - shifted).abs().max()
add_check("max |rv21_fwd(t) - rv21_trail(t+21)|", f"{diff_shift:.2e}", diff_shift < 1e-5)

# Forecast origins. The initial estimation window is the first INIT_WINDOW
# S&P 500 returns (positions 0..2499). The first forecast is made at the close
# of the LAST day of that window, so every target day lies after the window.
first_pos = pu.INIT_WINDOW - 1
first_origin = ret.index[first_pos]
last_origin = panel["rv21_fwd"].last_valid_index()
last_pos = ret.index.get_loc(last_origin)
origin_dates = ret.index[first_pos:last_pos + 1]

# (d) No trading day is missing from the panel over origins + horizon, so the
#     GARCH h-step forecasts and the realized-volatility window coincide.
span = ret.index[first_pos:last_pos + pu.H + 1]
missing = span.difference(panel.index)
add_check("S&P 500 days missing from panel, first origin to last target day", len(missing), len(missing) == 0)

# (e) VIX units. The VIX is quoted in annualized percentage points, and
#     rv21_fwd = sqrt(252 * mean squared daily % return) is also annualized %.
#     The conversion factor is therefore 1: the VIX is used as it is quoted.
add_check("VIX and rv21_fwd in the same units (annualized %); conversion factor", 1, True)

pd.DataFrame(checks).to_csv(pu.TAB / "alignment_checks.csv", index=False)
print(f"Alignment checks passed ({len(checks)}). Origins: {first_origin:%Y-%m-%d} to "
      f"{last_origin:%Y-%m-%d}, N = {len(origin_dates):,}")


# %% 2. Benchmarks that need no estimation ------------------------------------
# VIX: the market's forecast, used as quoted. Random walk: "the next 21 days
# will look like the last 21 days", i.e. trailing realized volatility.
fc = pd.DataFrame(index=origin_dates)
fc.index.name = "date"
fc["rv21_fwd"] = panel["rv21_fwd"].reindex(origin_dates)
fc["vix"] = panel["vix"].reindex(origin_dates)
fc["f_vix"] = fc["vix"]
fc["f_rw"] = panel["rv21_trail"].reindex(origin_dates)


# %% 3. Rolling and expanding GARCH-family forecasts ---------------------------
# Design: re-estimate at origin tau, tau+21, tau+42, ... Between re-estimations
# the parameters are held fixed but the conditional variance keeps being
# updated with each new daily return, so every daily forecast uses all returns
# up to its own origin and nothing after it.
#
# Implementation detail that guarantees "no look-ahead": the model object is
# given returns up to the END of the 21-day block, but `fit(last_obs=...)`
# restricts ESTIMATION to returns through tau, and `forecast(start=tau)`
# returns, for each origin s in the block, forecasts built from returns through
# s only (this is how the arch package defines `start`).


def annualized_vol(mean_paths: np.ndarray, var_paths: np.ndarray) -> np.ndarray:
    """Convert h = 1..21 daily forecasts (rows = origins) into the forecast of
    next-21-day annualized realized volatility.

    The target is sqrt(252 * average of 21 squared returns) with returns NOT
    demeaned, and E_t[r_{t+h}^2] = (E_t r_{t+h})^2 + Var_t(r_{t+h}). `mean_paths`
    holds E_t r_{t+h} (constant mu for a constant mean; it decays from
    mu + phi r_t toward mu/(1-phi) for AR(1)); `var_paths` holds Var_t(r_{t+h}),
    which for an AR mean also includes the propagation of earlier shocks
    (this is how arch defines `forecast().variance`). Both corrections are
    small for a 21-day horizon but exact.
    """
    return np.sqrt(pu.TRADING_DAYS * (var_paths + mean_paths**2).mean(axis=1))


def run_garch(name: str, scheme: str, mean_key: str = MAIN_MEAN) -> tuple[pd.Series, list[dict]]:
    """Produce out-of-sample forecasts for one GARCH-family model.

    name     : key of SPECS ('garch', 'gjr', 'egarch')
    scheme   : 'rolling'   -> estimation window = the 2,500 most recent returns
               'expanding' -> estimation window = all returns since Jan 2, 1990
    mean_key : key of MEANS ('ar1' = main design, 'const' = robustness)
    Returns the forecast series (indexed by origin date) and a list with one
    log record per re-estimation.
    """
    spec = SPECS[name]
    out = pd.Series(np.nan, index=origin_dates, name=f"f_{name}")
    log, prev_params = [], None
    refit_positions = range(first_pos, last_pos + 1, pu.REFIT_EVERY)
    for block, tau in enumerate(refit_positions):
        block_end = min(tau + pu.REFIT_EVERY - 1, last_pos)
        ws = tau - pu.INIT_WINDOW + 1 if scheme == "rolling" else 0
        data = ret.iloc[ws:block_end + 1]
        am = arch_model(data, dist="normal", rescale=False, **MEANS[mean_key], **spec)
        # Estimation uses returns ws..tau only (last_obs is exclusive).
        last_obs = data.index[tau - ws + 1] if block_end > tau else None
        fit_kw = dict(last_obs=last_obs, disp="off", options={"maxiter": 1000})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # convergence is checked explicitly below
            res = am.fit(starting_values=prev_params, **fit_kw)
            retried = False
            if res.convergence_flag != 0 and prev_params is not None:
                # Second attempt from arch's default starting values.
                res = am.fit(**fit_kw)
                retried = True
        converged = res.convergence_flag == 0
        fallback = (not converged) and (prev_params is not None)
        if fallback:
            # Pre-specified rule: keep the last converged parameters for this block.
            res_use = am.fix(prev_params)
            params_use = prev_params
        else:
            res_use, params_use = res, res.params.to_numpy()
        # Forecasts for every origin in the block.
        fkw = dict(horizon=pu.H, start=data.index[tau - ws], reindex=False)
        if spec["vol"] == "EGARCH":
            # Same stream for both mean equations (common random numbers sharpen the
            # AR(1)-vs-constant comparison and make the constant-mean forecasts exactly reproducible).
            stream = 0 if scheme == "rolling" else 1
            gen = np.random.default_rng([pu.SEED, block, stream])
            fkw.update(method="simulation", simulations=EGARCH_SIMS,
                       rng=lambda size, g=gen: g.standard_normal(size))
        f = res_use.forecast(**fkw)
        out.loc[f.variance.index] = annualized_vol(f.mean.to_numpy(), f.variance.to_numpy())
        if converged:
            prev_params = res.params.to_numpy()
        rec = {"model": name, "scheme": scheme, "mean": mean_key, "refit_date": ret.index[tau].date(),
               "window_start": data.index[0].date(), "nobs": int(res.nobs),
               "loglik": float(res.loglikelihood), "convergence_flag": int(res.convergence_flag),
               "retried": retried, "used_previous_params": fallback}
        rec.update({k: float(v) for k, v in res.params.items()})
        log.append(rec)
    return out, log


all_logs = []
t0 = time.time()
# Column names: f_<model> = main design (AR(1) mean, rolling window);
# f_<model>_exp = expanding window; f_<model>_cm = constant mean, rolling.
RUNS = (("rolling", "ar1", ""), ("expanding", "ar1", "_exp"), ("rolling", "const", "_cm"))
for scheme, mean_key, suffix in RUNS:
    for name in SPECS:
        series, log = run_garch(name, scheme, mean_key)
        fc[f"f_{name}{suffix}"] = series
        all_logs += log
        print(f"  {LABELS[name]:15s} {scheme:9s} {mean_key:5s}: {len(log)} fits, "
              f"{sum(r['convergence_flag'] != 0 for r in log)} not converged "
              f"({time.time() - t0:.0f}s elapsed)")

# %% 3b. HAR-RV forecasts (Corsi 2009) ------------------------------------------
# RV2_next(s) = b0 + bd RVd(s) + bw RVw(s) + bm RVm(s) + e(s), where RV2_next is
# the TARGET squared (annualized %^2, so the regression predicts the variance
# the losses are computed on) and RVd, RVw, RVm are 252 x the average squared
# daily return over the last 1, 5 and 22 trading days. It is a restricted
# AR(22) in daily realized variance: three averages instead of 22 free lags.
#
# No look-ahead: at a re-estimation date tau, a training pair (X_s, y_s) is used
# only if its target y_s (returns s+1..s+21) has been fully observed, i.e.
# s <= tau - 21; with the rolling scheme, every return the pair touches (its 22
# regressor days and 21 target days) lies inside the most recent 2,500 returns
# ending at tau. Coefficients are then held fixed for the next 21 origins and
# applied to each origin's own (updated) regressors.
sq = pu.TRADING_DAYS * ret**2
har_X = pd.concat({k: sq.rolling(n).mean() for k, n in HAR_LAGS.items()}, axis=1)
har_y = (rv_fwd**2).rename("y")
X_all = np.column_stack([np.ones(len(ret)), har_X.to_numpy()])
y_all = har_y.to_numpy()
# POST-HOC variant (added after the main results were seen, and labeled as such
# in the paper): the same regression on the VOLATILITY scale (square roots of
# the target and of the three components), which is less dominated by the few
# extreme months than OLS on variances. Reported only as a robustness check.
X_vol = np.column_stack([np.ones(len(ret)), np.sqrt(har_X.to_numpy())])
y_vol = np.sqrt(y_all)


def run_har(scheme: str, scale: str = "var") -> tuple[pd.Series, list[dict], int]:
    """HAR-RV forecasts for every origin. scheme: 'rolling' or 'expanding';
    scale: 'var' (main: regression on variances) or 'vol' (post-hoc robustness:
    regression on volatilities). Returns forecasts, one log record per
    re-estimation, and the number of origins whose fit had to be floored."""
    Xa, ya = (X_all, y_all) if scale == "var" else (X_vol, y_vol)
    out = pd.Series(np.nan, index=origin_dates, name="f_har")
    log, n_floor = [], 0
    for tau in range(first_pos, last_pos + 1, pu.REFIT_EVERY):
        block_end = min(tau + pu.REFIT_EVERY - 1, last_pos)
        lo = tau - pu.INIT_WINDOW + 1 + (HAR_LAGS["m"] - 1) if scheme == "rolling" else HAR_LAGS["m"] - 1
        hi = tau - pu.H                                   # last origin whose target is known at tau
        Xs, ys = Xa[lo:hi + 1], ya[lo:hi + 1]
        assert np.isfinite(Xs).all() and np.isfinite(ys).all()
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        fit = Xa[tau:block_end + 1] @ b
        fit_var = fit if scale == "var" else np.sign(fit) * fit**2
        n_floor += int((fit_var < HAR_FLOOR**2).sum())
        out.iloc[tau - first_pos:block_end - first_pos + 1] = np.sqrt(np.maximum(fit_var, HAR_FLOOR**2))
        log.append({"scheme": scheme, "scale": scale, "refit_date": ret.index[tau].date(), "nobs": len(ys),
                    "first_pair": ret.index[lo].date(), "last_pair": ret.index[hi].date(),
                    "b0": b[0], "bd": b[1], "bw": b[2], "bm": b[3]})
    return out, log, n_floor


har_logs, har_floors = [], {}
for scheme, scale, col in (("rolling", "var", "f_har"), ("expanding", "var", "f_har_exp"),
                           ("rolling", "vol", "f_har_vol")):
    fc[col], lg, har_floors[f"{scheme}_{scale}"] = run_har(scheme, scale)
    har_logs += lg
har_log = pd.DataFrame(har_logs)
har_log.to_csv(pu.TAB / "har_fit_log.csv", index=False)
print(f"  HAR-RV: {len(har_log)} fits; floored origins: {har_floors}")

fit_log = pd.DataFrame(all_logs)
fit_log.to_csv(pu.TAB / "garch_fit_log.csv", index=False)
nonconv = fit_log[fit_log["convergence_flag"] != 0]
nonconv.to_csv(pu.TAB / "garch_nonconverged.csv", index=False)
print(f"Non-converged fits: {len(nonconv)} of {len(fit_log)} (logged in garch_nonconverged.csv)")

assert fc.notna().all().all(), "Some forecasts are missing."
fc.to_csv(pu.CLEAN / "oos_forecasts.csv", float_format="%.6f")
print(f"Wrote data/clean/oos_forecasts.csv ({len(fc):,} rows)")


# %% 4. Initial-window diagnostics (justify the model class and the mean) ------
# Estimated on the initial window only (first 2,500 returns, 1990-1999), i.e.
# with information available before the first forecast. The ARCH-LM test asks
# whether volatility clusters at all; the asymmetry coefficient and BIC ask
# whether the leverage effect matters; Ljung-Box tests on standardized
# residuals ask whether each model has absorbed the autocorrelation in the
# mean (z_t) and in the variance (z_t^2). The same three models are fitted with
# a constant mean, an AR(1) mean and an AR(2) mean: this comparison is what
# selected the AR(1) mean BEFORE any out-of-sample forecast was computed.

r0 = ret.iloc[:pu.INIT_WINDOW]
with warnings.catch_warnings():  # silence a statsmodels FutureWarning about its return type
    warnings.simplefilter("ignore", FutureWarning)
    lm_stat, lm_p, _, _ = het_arch(r0 - r0.mean(), nlags=10)
MEAN_CANDIDATES = {"const": dict(mean="Constant"), "ar1": dict(mean="AR", lags=1), "ar2": dict(mean="AR", lags=2)}
init_rows, init_all = {}, {}
for name, spec in SPECS.items():
    for mk, mspec in MEAN_CANDIDATES.items():
        res0 = arch_model(r0, dist="normal", rescale=False, **mspec, **spec).fit(disp="off")
        z = res0.std_resid.dropna()
        lb_z = acorr_ljungbox(z, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        lb_z2 = acorr_ljungbox(z**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        init_all[(name, mk)] = res0
        row = {f"{k}": float(v) for k, v in res0.params.items()}
        row.update({f"se_{k}": float(v) for k, v in res0.std_err.items()})
        row.update({"loglik": res0.loglikelihood, "bic": res0.bic, "aic": res0.aic,
                    "lb_z_p": lb_z, "lb_z2_p": lb_z2, "convergence_flag": res0.convergence_flag})
        init_rows[f"{name}_{mk}"] = row
init_df = pd.DataFrame(init_rows).T
init_df.to_csv(pu.TAB / "tab_garch_initial.csv", float_format="%.6f")
init_fits = {n: init_all[(n, MAIN_MEAN)] for n in SPECS}     # the models used for forecasting
AR_KEY = f"{ret.name}[1]"                                    # arch names the AR(1) coefficient 'ret[1]'

PARAM_ROWS = [("Const", r"$\mu$ (constant, \%)"), (AR_KEY, r"$\phi$ (AR(1) in the mean)"),
              ("omega", r"$\omega$"), ("alpha[1]", r"$\alpha$ (ARCH)"),
              ("gamma[1]", r"$\gamma$ (asymmetry)"), ("beta[1]", r"$\beta$ (GARCH)")]
lines = [r"\begin{tabular}{@{}l c c c@{}}", r"\toprule",
         r" & GARCH(1,1) & GJR-GARCH(1,1) & EGARCH(1,1) \\", r"\midrule",
         r"\multicolumn{4}{@{}l}{\emph{Panel A: estimates, AR(1) mean (the forecasting models)}} \\"]
for key, label in PARAM_ROWS:
    est, se = [], []
    for name in SPECS:
        res0 = init_fits[name]
        if key in res0.params.index:
            est.append(pu.fmt(res0.params[key], 3))
            se.append("(" + pu.fmt(res0.std_err[key], 3) + ")")
        else:
            est.append("--"); se.append("")
    lines.append(f"{label} & " + " & ".join(est) + r" \\")
    lines.append(" & " + " & ".join(se) + r" \\")
lines.append(r"\midrule")
lines.append("Log-likelihood & " + " & ".join(pu.fmt(init_fits[n].loglikelihood, 1) for n in SPECS) + r" \\")
lines.append(r"\addlinespace")
lines.append(r"\multicolumn{4}{@{}l}{\emph{Panel B: choice of the mean equation}} \\")
MEAN_LABEL = {"const": "constant mean", "ar1": "AR(1) mean", "ar2": "AR(2) mean"}
for m in MEAN_CANDIDATES:
    lines.append(f"BIC, {MEAN_LABEL[m]} & " + " & ".join(pu.fmt(init_all[(n, m)].bic, 1) for n in SPECS) + r" \\")
for m in MEAN_CANDIDATES:
    lines.append(rf"Ljung--Box $Q(10)$ on $z_t$, {MEAN_LABEL[m]}: $p$ & " + " & ".join(
        pu.fmt_p(init_rows[f"{n}_{m}"]["lb_z_p"]) for n in SPECS) + r" \\")
for m in ("const", "ar1"):
    lines.append(rf"Ljung--Box $Q(10)$ on $z_t^2$, {MEAN_LABEL[m]}: $p$ & " + " & ".join(
        pu.fmt_p(init_rows[f"{n}_{m}"]["lb_z2_p"]) for n in SPECS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_garch_initial.tex", lines)

# HAR-RV on the initial window (same training pairs as the first forecast),
# with Newey-West standard errors (21 lags: consecutive targets overlap).
lo0 = HAR_LAGS["m"] - 1 + 0                       # first pair whose 22-day regressor is complete
hi0 = first_pos - pu.H
b_h, se_h, r2_h, _ = pu.ols_hac(y_all[lo0:hi0 + 1], X_all[lo0:hi0 + 1, 1:], pu.MZ_LAGS)
har_roll = har_log[(har_log.scheme == "rolling") & (har_log.scale == "var")]
HAR_ROWS = [("b0", r"Constant $\beta_0$"), ("bd", r"Daily $\beta_d$"), ("bw", r"Weekly $\beta_w$ (5 days)"),
            ("bm", r"Monthly $\beta_m$ (22 days)")]
har_tab = {}
lines = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
         r" & Initial window & \multicolumn{2}{c}{Across the %d re-estimations} \\" % len(har_roll),
         r"\cmidrule(l){3-4}",
         r"Coefficient & (Newey--West s.e.) & Median & 5th--95th pct. \\", r"\midrule"]
for i, (key, label) in enumerate(HAR_ROWS):
    med, p05, p95 = har_roll[key].median(), har_roll[key].quantile(0.05), har_roll[key].quantile(0.95)
    har_tab[key] = {"init": b_h[i], "se_init": se_h[i], "median": med, "p05": p05, "p95": p95}
    dec = 1 if key == "b0" else 3
    lines.append(f"{label} & {pu.fmt(b_h[i], dec)} ({pu.fmt(se_h[i], dec)}) & {pu.fmt(med, dec)} & "
                 f"{pu.fmt(p05, dec)}--{pu.fmt(p95, dec)} \\\\")
persist_har = har_roll[["bd", "bw", "bm"]].sum(axis=1)
lines += [r"\midrule",
          rf"$\beta_d+\beta_w+\beta_m$ & {pu.fmt(b_h[1:].sum(), 3)} & {pu.fmt(persist_har.median(), 3)} & "
          rf"{pu.fmt(persist_har.quantile(0.05), 3)}--{pu.fmt(persist_har.quantile(0.95), 3)} \\",
          rf"$R^2$ & {pu.fmt(r2_h, 3)} & & \\",
          rf"Training pairs & {hi0 - lo0 + 1:,} & {int(har_roll['nobs'].median()):,} & \\",
          r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_har.tex", lines)
pd.DataFrame(har_tab).T.to_csv(pu.TAB / "tab_har.csv", float_format="%.6f")


# %% 5. Parameter paths across re-estimations (justify refit frequency/window) --
def persistence(df: pd.DataFrame, name: str) -> pd.Series:
    """Volatility persistence implied by each fit: alpha+beta (GARCH),
    alpha+gamma/2+beta (GJR, symmetric innovations), beta (EGARCH)."""
    if name == "garch":
        return df["alpha[1]"] + df["beta[1]"]
    if name == "gjr":
        return df["alpha[1]"] + 0.5 * df["gamma[1]"] + df["beta[1]"]
    return df["beta[1]"]


path_rows = {}
for name in SPECS:
    d = fit_log[(fit_log.model == name) & (fit_log.scheme == "rolling") & (fit_log["mean"] == MAIN_MEAN)].copy()
    d["persist"] = persistence(d, name)
    pr = {"n_fits": len(d), "n_nonconv": int((d.convergence_flag != 0).sum()),
          "persist_med": d["persist"].median(), "persist_p05": d["persist"].quantile(0.05),
          "persist_p95": d["persist"].quantile(0.95),
          "persist_absdiff_med": d["persist"].diff().abs().median(),
          "persist_absdiff_max": d["persist"].diff().abs().max(),
          "phi_med": d[AR_KEY].median(), "phi_p05": d[AR_KEY].quantile(0.05),
          "phi_p95": d[AR_KEY].quantile(0.95),
          "phi_first": d[AR_KEY].iloc[0], "phi_last": d[AR_KEY].iloc[-1],
          "phi_share_pos": (d[AR_KEY] > 0).mean()}
    if "gamma[1]" in d:
        pr.update({"gamma_med": d["gamma[1]"].median(), "gamma_p05": d["gamma[1]"].quantile(0.05),
                   "gamma_p95": d["gamma[1]"].quantile(0.95)})
    path_rows[name] = pr
paths = pd.DataFrame(path_rows).T
paths.to_csv(pu.TAB / "tab_garch_paths.csv", float_format="%.6f")

lines = [r"\begin{tabular}{@{}l c c c@{}}", r"\toprule",
         r" & GARCH(1,1) & GJR-GARCH(1,1) & EGARCH(1,1) \\", r"\midrule",
         "Re-estimations & " + " & ".join(f"{int(paths.loc[n, 'n_fits']):,}" for n in SPECS) + r" \\",
         "Not converged & " + " & ".join(f"{int(paths.loc[n, 'n_nonconv'])}" for n in SPECS) + r" \\",
         "Persistence, median & " + " & ".join(pu.fmt(paths.loc[n, "persist_med"], 3) for n in SPECS) + r" \\",
         "Persistence, 5th--95th pct. & " + " & ".join(
             f"{pu.fmt(paths.loc[n, 'persist_p05'], 3)}--{pu.fmt(paths.loc[n, 'persist_p95'], 3)}" for n in SPECS) + r" \\",
         r"Median $|\Delta$ persistence$|$ between refits & " + " & ".join(
             pu.fmt(paths.loc[n, "persist_absdiff_med"], 4) for n in SPECS) + r" \\",
         r"Asymmetry $\gamma$, median & -- & " + " & ".join(pu.fmt(paths.loc[n, "gamma_med"], 3) for n in ("gjr", "egarch")) + r" \\",
         r"Asymmetry $\gamma$, 5th--95th pct. & -- & " + " & ".join(
             f"{pu.fmt(paths.loc[n, 'gamma_p05'], 3)}--{pu.fmt(paths.loc[n, 'gamma_p95'], 3)}" for n in ("gjr", "egarch")) + r" \\",
         r"AR(1) coefficient $\phi$, median & " + " & ".join(pu.fmt(paths.loc[n, "phi_med"], 3) for n in SPECS) + r" \\",
         r"AR(1) coefficient $\phi$, 5th--95th pct. & " + " & ".join(
             f"{pu.fmt(paths.loc[n, 'phi_p05'], 3)}--{pu.fmt(paths.loc[n, 'phi_p95'], 3)}" for n in SPECS) + r" \\",
         r"\bottomrule", r"\end{tabular}"]
pu.write_tabular(pu.TAB / "tab_garch_paths.tex", lines)

# Figure: persistence, asymmetry and the AR(1) mean coefficient over the re-estimation dates.
fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(6.5, 5.6), sharex=True)
for name, color in (("garch", pu.GREEN), ("gjr", pu.PURPLE), ("egarch", pu.TEAL)):
    d = fit_log[(fit_log.model == name) & (fit_log.scheme == "rolling") & (fit_log["mean"] == MAIN_MEAN)].copy()
    x = pd.to_datetime(d["refit_date"])
    ax_a.plot(x, persistence(d, name), color=color, lw=0.9, label=LABELS[name])
    if name != "garch":
        ax_b.plot(x, d["gamma[1]"], color=color, lw=0.9, label=LABELS[name])
    ax_c.plot(x, d[AR_KEY], color=color, lw=0.9, label=LABELS[name])
ax_a.set_ylabel("Persistence")
ax_a.set_title("(a) Volatility persistence at each re-estimation (rolling 2,500-day window)", loc="left")
ax_a.legend(loc="lower left", frameon=False, ncol=3)
ax_b.axhline(0, color=pu.INK, lw=0.5)
ax_b.set_ylabel(r"$\gamma$")
ax_b.set_title(r"(b) Asymmetry coefficient $\gamma$ (GJR: extra ARCH effect of negative returns; EGARCH: sign effect)", loc="left")
ax_b.legend(loc="center right", frameon=False, ncol=2)
ax_c.axhline(0, color=pu.INK, lw=0.5)
ax_c.set_ylabel(r"$\phi$")
ax_c.set_title(r"(c) AR(1) coefficient $\phi$ of the mean equation (autocorrelation of daily returns)", loc="left")
ax_c.legend(loc="upper right", frameon=False, ncol=3)
ax_c.xaxis.set_major_locator(mdates.YearLocator(5))
ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(pu.FIG / "fig_garch_params.pdf")
if pu.INTERACTIVE:
    plt.show()
plt.close("all")
print("Wrote output/figures/fig_garch_params.pdf")


# %% 6. Numbers quoted in the paper -> LaTeX macros (block 02) -----------------
gjr0, eg0 = init_fits["gjr"], init_fits["egarch"]
nc = fit_log.groupby(["scheme"])["convergence_flag"].apply(lambda s: int((s != 0).sum()))
macros = {
    "tradingDays": f"{pu.TRADING_DAYS}",
    "mzLags": f"{pu.MZ_LAGS}",
    "dmLags": f"{pu.DM_LAGS}",
    "lbLags": "10",
    "initStart": pu.long_date(ret.index[0]),
    "initEnd": pu.long_date(ret.index[pu.INIT_WINDOW - 1]),
    "initWindow": f"{pu.INIT_WINDOW:,}",
    "initYears": f"{pu.INIT_WINDOW / pu.TRADING_DAYS:.1f}",
    "refitEvery": f"{pu.REFIT_EVERY}",
    "horizon": f"{pu.H}",
    "oosStart": pu.long_date(first_origin),
    "oosEnd": pu.long_date(last_origin),
    "oosLastTarget": pu.long_date(ret.index[last_pos + pu.H]),
    "nOOS": f"{len(origin_dates):,}",
    "nSpxDays": f"{len(ret):,}",
    "nRefitsPerModel": f"{len(range(first_pos, last_pos + 1, pu.REFIT_EVERY)):,}",
    "nFitsTotal": f"{len(fit_log[fit_log['mean'] == MAIN_MEAN]):,}",
    "nFitsAll": f"{len(fit_log):,}",
    "nNonconvRolling": f"{nc.get('rolling', 0)}",
    "nNonconvExpanding": f"{nc.get('expanding', 0)}",
    "nNonconvTotal": f"{len(nonconv)}",
    "nFallback": f"{int(fit_log['used_previous_params'].sum())}",
    "egarchSims": f"{EGARCH_SIMS:,}",
    "seed": f"{pu.SEED}",
    "archLMstat": pu.fmt(lm_stat, 1),
    "archLMp": pu.fmt_p_text(lm_p),
    "gjrGammaInit": pu.fmt(gjr0.params["gamma[1]"], 3),
    "gjrGammaInitT": pu.fmt(gjr0.tvalues["gamma[1]"], 2),
    "gjrAlphaInit": pu.fmt(gjr0.params["alpha[1]"], 3),
    "egGammaInit": pu.fmt(eg0.params["gamma[1]"], 3),
    "egGammaInitT": pu.fmt(eg0.tvalues["gamma[1]"], 2),
    "bicGarchInit": pu.fmt(init_fits["garch"].bic, 1),
    "bicGjrInit": pu.fmt(gjr0.bic, 1),
    "bicEgarchInit": pu.fmt(eg0.bic, 1),
    "persistGarchMed": pu.fmt(paths.loc["garch", "persist_med"], 3),
    "persistGjrMed": pu.fmt(paths.loc["gjr", "persist_med"], 3),
    "persistEgarchMed": pu.fmt(paths.loc["egarch", "persist_med"], 3),
    "persistGarchDiffMed": pu.fmt(paths.loc["garch", "persist_absdiff_med"], 4),
    "persistGjrDiffMed": pu.fmt(paths.loc["gjr", "persist_absdiff_med"], 4),
    "persistEgarchDiffMed": pu.fmt(paths.loc["egarch", "persist_absdiff_med"], 4),
    "persistGarchDiffMax": pu.fmt(paths.loc["garch", "persist_absdiff_max"], 3),
    "gjrGammaMed": pu.fmt(paths.loc["gjr", "gamma_med"], 3),
    "egGammaMed": pu.fmt(paths.loc["egarch", "gamma_med"], 3),
    # --- AR(1) mean: the choice on the initial window (Table 3, Panel B) ---
    "phiGarchInit": pu.fmt(init_fits["garch"].params[AR_KEY], 3),
    "phiGjrInit": pu.fmt(gjr0.params[AR_KEY], 3),
    "phiGjrInitT": pu.fmt(gjr0.tvalues[AR_KEY], 2),
    "phiEgarchInit": pu.fmt(eg0.params[AR_KEY], 3),
    "phiInitMin": pu.fmt(min(init_fits[n].params[AR_KEY] for n in SPECS), 3),
    "phiInitMax": pu.fmt(max(init_fits[n].params[AR_KEY] for n in SPECS), 3),
    "phiInitTMin": pu.fmt(min(init_fits[n].tvalues[AR_KEY] for n in SPECS), 2),
    "phiInitTMax": pu.fmt(max(init_fits[n].tvalues[AR_KEY] for n in SPECS), 2),
    **{f"bic{k}{m}Init": pu.fmt(init_all[(n, mk)].bic, 1)
       for n, k in (("garch", "Garch"), ("gjr", "Gjr"), ("egarch", "Egarch"))
       for mk, m in (("const", "Const"), ("ar1", "ArOne"), ("ar2", "ArTwo"))},
    **{f"lbZ{k}{m}": pu.fmt_p_text(init_rows[f"{n}_{mk}"]["lb_z_p"])
       for n, k in (("garch", "Garch"), ("gjr", "Gjr"), ("egarch", "Egarch"))
       for mk, m in (("const", "Const"), ("ar1", "ArOne"), ("ar2", "ArTwo"))},
    "lbZConstMax": f"{max(init_rows[f'{n}_const']['lb_z_p'] for n in SPECS):.3f}",
    "lbZArOneMin": f"{min(init_rows[f'{n}_ar1']['lb_z_p'] for n in SPECS):.3f}",
    "lbZArOneMax": f"{max(init_rows[f'{n}_ar1']['lb_z_p'] for n in SPECS):.3f}",
    "lbZsqArOneMin": f"{min(init_rows[f'{n}_ar1']['lb_z2_p'] for n in SPECS):.3f}",
    "phiGjrMed": pu.fmt(paths.loc["gjr", "phi_med"], 3),
    "phiGjrPfive": pu.fmt(paths.loc["gjr", "phi_p05"], 3),
    "phiGjrPninetyfive": pu.fmt(paths.loc["gjr", "phi_p95"], 3),
    "phiGjrLast": pu.fmt(paths.loc["gjr", "phi_last"], 3),
    "phiGjrSharePos": pu.fmt(100 * paths.loc["gjr", "phi_share_pos"], 0),
    # --- HAR-RV ---
    "harLagW": str(HAR_LAGS["w"]), "harLagM": str(HAR_LAGS["m"]),
    "harBzeroInit": pu.fmt(b_h[0], 1), "harBdInit": pu.fmt(b_h[1], 3), "harBwInit": pu.fmt(b_h[2], 3),
    "harBmInit": pu.fmt(b_h[3], 3), "harSeBdInit": pu.fmt(se_h[1], 3), "harSeBwInit": pu.fmt(se_h[2], 3),
    "harSeBmInit": pu.fmt(se_h[3], 3), "harSumInit": pu.fmt(b_h[1:].sum(), 3), "harRsqInit": pu.fmt(r2_h, 3),
    "harNInit": f"{hi0 - lo0 + 1:,}",
    "harBdMed": pu.fmt(har_tab["bd"]["median"], 3), "harBwMed": pu.fmt(har_tab["bw"]["median"], 3),
    "harBmMed": pu.fmt(har_tab["bm"]["median"], 3), "harSumMed": pu.fmt(persist_har.median(), 3),
    "harFloorRolling": str(har_floors["rolling_var"]), "harFloorExpanding": str(har_floors["expanding_var"]),
    "harFloorVol": str(har_floors["rolling_vol"]),
    "harFloor": pu.fmt(HAR_FLOOR, 0),
}
pu.write_macros("02", macros)
print("Done.")
