#!/usr/bin/env python3
"""
In-vitro release / dissolution (IVRT) kinetic modelling, simulation and statistics.

Python port and extension of IVRT_KineticModel.m (first-order release, noisy data,
nonlinear least-squares fit).  Adds:

  Part 1  Faithful reproduction of the MATLAB example with parameter uncertainty
          (standard errors, 95% CIs, confidence band, residual check).
  Part 2  Model selection (zero-order, Higuchi, first-order, Weibull) by AICc / Akaike weights,
          plus residual diagnostics (Shapiro-Wilk, Durbin-Watson, Q-Q).
  Part 3  Two Test-vs-Reference case studies with unit-to-unit variability:
            A) comparable release   B) slower release
          Criteria: f2 similarity (bias-corrected bootstrap 90% CI), ratio of first-order
          rate constants (80.00-125.00%), ratio of release rate vs sqrt(time) (75.00-133.33%).
  Part 4  Estimator performance (bias, RMSE, CI coverage) by Monte Carlo.
  Part 5  Operating characteristics: probability of declaring similarity versus the true
          Test/Reference rate-constant ratio.
  Outputs: CSV data, figures, PDF report.

All data are SIMULATED.  Replace `simulate_units()` with your own (units x time) matrix
to analyse real release data; everything downstream is unchanged.

Usage:  python ivrt_kinetic_analysis.py --outdir results [--mc-reps 150] [--seed 42]
"""
import argparse
import os
import warnings
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

warnings.filterwarnings("ignore")

TIME = np.arange(0, 61, 5.0)                 # minutes (same grid as the MATLAB script)
LIM_K = (0.80, 1.25)                         # acceptance limits, ratio of rate constants
LIM_SLOPE = (0.75, 1 / 0.75)                 # 75.00-133.33%, ratio of release rates (SUPAC-SS style)
F2_MIN = 50.0
C_REF, C_TST = "#1f77b4", "#d95f02"


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def f_zero(t, k0): return k0 * t
def f_higuchi(t, kh): return kh * np.sqrt(t)
def f_first(t, c, k): return c * (1 - np.exp(-k * t))
def f_weibull(t, c, td, b): return c * (1 - np.exp(-(t / td) ** b))


MODELS = {
    "Zero-order": (f_zero, [1.5], ([0.0], [np.inf]), ["k0 (%/min)"]),
    "Higuchi": (f_higuchi, [10.0], ([0.0], [np.inf]), ["kH (%/min^0.5)"]),
    "First-order": (f_first, [100.0, 0.05], ([0.0, 1e-4], [300.0, 5.0]), ["Cinf (%)", "k (1/min)"]),
    "Weibull": (f_weibull, [100.0, 15.0, 1.0], ([0.0, 0.1, 0.2], [300.0, 500.0, 5.0]), ["Cinf (%)", "Td (min)", "b (-)"]),
}


def fit_model(t, y, name="First-order"):
    """Nonlinear least squares with SEs, 95% CIs and goodness-of-fit statistics."""
    f, p0, bounds, pnames = MODELS[name]
    n, p = len(t), len(p0)
    try:
        popt, pcov = optimize.curve_fit(f, t, y, p0=p0, bounds=bounds, maxfev=20000)
    except Exception:
        return None
    pred = f(t, *popt)
    res = y - pred
    rss = float(np.sum(res ** 2))
    se = np.sqrt(np.diag(pcov))
    tcrit = stats.t.ppf(0.975, n - p)
    sst = float(np.sum((y - y.mean()) ** 2))
    aicc = n * np.log(rss / n) + 2 * p + 2 * p * (p + 1) / (n - p - 1)
    return dict(model=name, params=popt, se=se, cov=pcov, ci_low=popt - tcrit * se, ci_high=popt + tcrit * se,
                pnames=pnames, pred=pred, resid=res, rss=rss, rmse=np.sqrt(rss / (n - p)),
                r2=1 - rss / sst, adj_r2=1 - (rss / (n - p)) / (sst / (n - 1)), aicc=aicc, n=n, p=p)


def band_first_order(fit, tgrid):
    """95% confidence band of the fitted first-order curve (delta method)."""
    c, k = fit["params"]
    g = np.column_stack([1 - np.exp(-k * tgrid), c * tgrid * np.exp(-k * tgrid)])
    var = np.einsum("ij,jk,ik->i", g, fit["cov"], g)
    half = stats.t.ppf(0.975, fit["n"] - 2) * np.sqrt(var)
    mid = f_first(tgrid, c, k)
    return mid - half, mid + half


def quick_first_order(y):
    try:
        return optimize.curve_fit(f_first, TIME, y, p0=[100, 0.05], bounds=([0, 1e-4], [300, 5]), maxfev=4000)[0]
    except Exception:
        return np.array([np.nan, np.nan])


# --------------------------------------------------------------------------- #
# Data generation
# --------------------------------------------------------------------------- #
@dataclass
class Product:
    name: str
    k: float                 # true median rate constant (1/min)
    cinf: float = 100.0      # plateau (% of label claim)
    k_logsd: float = 0.07    # unit-to-unit variability (log scale, ~7% CV)
    c_logsd: float = 0.02
    noise_sd: float = 3.0    # additive measurement noise (% points), as in the MATLAB script


def simulate_units(rng, prod, n_units=12):
    k_i = prod.k * np.exp(rng.normal(0, prod.k_logsd, n_units))
    c_i = prod.cinf * np.exp(rng.normal(0, prod.c_logsd, n_units))
    clean = c_i[:, None] * (1 - np.exp(-k_i[:, None] * TIME))
    y = clean + rng.normal(0, prod.noise_sd, clean.shape)
    y[:, 0] = 0.0                                    # time zero is zero by definition
    return np.clip(y, 0, None), k_i, c_i


# --------------------------------------------------------------------------- #
# Comparison statistics
# --------------------------------------------------------------------------- #
def ratio_ci(test, ref, conf=0.90):
    lt, lr = np.log(test), np.log(ref)
    diff = lt.mean() - lr.mean()
    vt, vr = lt.var(ddof=1) / len(lt), lr.var(ddof=1) / len(lr)
    se = np.sqrt(vt + vr)
    df = (vt + vr) ** 2 / (vt ** 2 / (len(lt) - 1) + vr ** 2 / (len(lr) - 1))
    tq = stats.t.ppf(0.5 + conf / 2, df)
    return np.exp(diff), np.exp(diff - tq * se), np.exp(diff + tq * se)


def f2_f1(rm, tm):
    n = len(rm)
    f2 = 50 * np.log10(100 / np.sqrt(1 + np.sum((rm - tm) ** 2) / n))
    f1 = 100 * np.sum(np.abs(rm - tm)) / np.sum(rm)
    return f2, f1


def f2_window(rm, tm):
    """Points 5..first time both means reach >=85%, i.e. at most one point past 85% (FDA dissolution guidance)."""
    both = np.minimum(rm, tm)
    hit = np.where((both >= 85) & (TIME > 0))[0]
    last = hit[0] if len(hit) else len(TIME) - 1
    return np.arange(1, last + 1)


def bootstrap_f2(R, T, idx, rng, B=2000, conf=0.90):
    ri = rng.integers(0, len(R), (B, len(R)))
    ti = rng.integers(0, len(T), (B, len(T)))
    rm = R[ri][:, :, idx].mean(axis=1)
    tm = T[ti][:, :, idx].mean(axis=1)
    boots = 50 * np.log10(100 / np.sqrt(1 + np.mean((rm - tm) ** 2, axis=1)))
    point = f2_f1(R[:, idx].mean(0), T[:, idx].mean(0))[0]
    z0 = stats.norm.ppf(np.clip(np.mean(boots < point), 1e-4, 1 - 1e-4))      # bias correction
    a = (1 - conf) / 2
    lo = np.quantile(boots, stats.norm.cdf(2 * z0 + stats.norm.ppf(a)))
    hi = np.quantile(boots, stats.norm.cdf(2 * z0 + stats.norm.ppf(1 - a)))
    return lo, hi, boots


def release_rate_sqrt(Y, idx):
    x = np.sqrt(TIME[idx]); xc = x - x.mean()
    return ((Y[:, idx] - Y[:, idx].mean(1, keepdims=True)) @ xc) / (xc @ xc)


def compare(R, T, kR, kT, rng=None, boot=0):
    rm, tm = R.mean(0), T.mean(0)
    idx = f2_window(rm, tm)
    f2, f1 = f2_f1(rm[idx], tm[idx])
    out = dict(f2=f2, f1=f1, f2_last_time=TIME[idx[-1]], f2_points=len(idx), f2_lo=np.nan, f2_hi=np.nan)
    if boot:
        lo, hi, boots = bootstrap_f2(R, T, idx, rng, B=boot)
        out.update(f2_lo=lo, f2_hi=hi, boots=boots)
    out["f2_pass"] = bool(f2 >= F2_MIN and (np.isnan(out["f2_lo"]) or out["f2_lo"] >= F2_MIN))
    # CV rule (informational): <=20% at first point, <=10% afterwards
    cv = lambda Y: 100 * Y.std(0, ddof=1)[idx] / Y.mean(0)[idx]
    cvr, cvt = cv(R), cv(T)
    out["cv_ok"] = bool(cvr[0] <= 20 and cvt[0] <= 20 and np.all(cvr[1:] <= 10) and np.all(cvt[1:] <= 10))
    out["cv_max_first"] = max(cvr[0], cvt[0])
    out["cv_max_later"] = max(np.r_[cvr[1:], cvt[1:], 0])
    g, lo, hi = ratio_ci(kT, kR)
    out.update(k_ratio=100 * g, k_lo=100 * lo, k_hi=100 * hi, k_pass=bool(lo >= LIM_K[0] and hi <= LIM_K[1]))
    win = np.where((TIME > 0) & (rm <= 80))[0]
    if len(win) < 3:
        win = np.arange(1, 5)
    sR, sT = release_rate_sqrt(R, win), release_rate_sqrt(T, win)
    g, lo, hi = ratio_ci(sT, sR)
    out.update(s_ratio=100 * g, s_lo=100 * lo, s_hi=100 * hi, s_pass=bool(lo >= LIM_SLOPE[0] and hi <= LIM_SLOPE[1]),
               s_window=(TIME[win[0]], TIME[win[-1]]), slopes=(sR, sT))
    out["all_pass"] = out["f2_pass"] and out["k_pass"] and out["s_pass"]
    out["p_t_logk"] = stats.ttest_ind(np.log(kT), np.log(kR), equal_var=False).pvalue
    out["p_mwu_k"] = stats.mannwhitneyu(kT, kR).pvalue
    return out


# --------------------------------------------------------------------------- #
# Parts 1-5
# --------------------------------------------------------------------------- #
def part1(outdir):
    """Reproduce the MATLAB example (C0 = 100 %, k = 0.07 1/min, noise sd 3, 13 time points)."""
    rng = np.random.default_rng(1)
    clean = f_first(TIME, 100, 0.07)
    noisy = clean + rng.normal(0, 3, len(TIME))
    nm = optimize.minimize(lambda p: np.sum((f_first(TIME, *p) - noisy) ** 2), [100, 0.05],
                           method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=5000)).x   # ~ fminsearch
    fit = fit_model(TIME, noisy, "First-order")
    tg = np.linspace(0, 60, 200)
    lo, hi = band_first_order(fit, tg)
    pd.DataFrame(dict(time_min=TIME, true_release_pct=clean, observed_release_pct=noisy,
                      fitted_release_pct=fit["pred"], residual_pct=fit["resid"])).to_csv(
        os.path.join(outdir, "data", "part1_single_profile.csv"), index=False, float_format="%.5g")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax[0].fill_between(tg, lo, hi, color="red", alpha=.15, label="95% CI of fitted curve")
    ax[0].plot(tg, f_first(tg, *fit["params"]), "r-", lw=2, label="Fitted first-order model")
    ax[0].plot(tg, f_first(tg, 100, 0.07), "k--", lw=1, label="True curve")
    ax[0].plot(TIME, noisy, "ko", label="Noisy data")
    ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Percent released (%)")
    ax[0].set_title("A. IVRT first-order kinetic modelling"); ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)
    ax[1].stem(TIME, fit["resid"], basefmt="k-")
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xlabel("Time (min)"); ax[1].set_ylabel("Residual (% points)"); ax[1].set_title("B. Residuals"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "figures", "fig1_single_profile.png"), dpi=150); plt.close(fig)
    return dict(fit=fit, nm=nm, noisy=noisy)


def part2(R, outdir):
    """Model selection and residual diagnostics on Reference units."""
    rows = []
    for u, y in enumerate(R, start=1):
        fits = {m: fit_model(TIME, y, m) for m in MODELS}
        aic = np.array([fits[m]["aicc"] for m in MODELS])
        w = np.exp(-0.5 * (aic - aic.min())); w /= w.sum()
        for (m, f_), wi in zip(fits.items(), w):
            rows.append(dict(unit=u, model=m, aicc=f_["aicc"], akaike_weight=wi, r2=f_["r2"], adj_r2=f_["adj_r2"],
                             rmse=f_["rmse"], best=bool(f_["aicc"] == aic.min())))
    ms = pd.DataFrame(rows)
    ms.to_csv(os.path.join(outdir, "data", "part2_model_selection_per_unit.csv"), index=False, float_format="%.5g")
    summ = ms.groupby("model").agg(mean_aicc=("aicc", "mean"), mean_akaike_weight=("akaike_weight", "mean"),
                                   units_best=("best", "sum"), mean_adj_r2=("adj_r2", "mean"), mean_rmse=("rmse", "mean")
                                   ).reindex(list(MODELS)).reset_index()
    summ.to_csv(os.path.join(outdir, "data", "part2_model_selection_summary.csv"), index=False, float_format="%.5g")

    # residual diagnostics: first-order, pooled standardised residuals (t > 0)
    res, fitted, dws = [], [], []
    for y in R:
        f_ = fit_model(TIME, y, "First-order")
        e = f_["resid"][1:]
        res.append(e / f_["rmse"]); fitted.append(f_["pred"][1:])
        dws.append(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
    res, fitted = np.concatenate(res), np.concatenate(fitted)
    sw = stats.shapiro(res)
    diag = dict(shapiro_W=sw.statistic, shapiro_p=sw.pvalue, dw_mean=float(np.mean(dws)), n_res=len(res),
                resid_mean=float(res.mean()), resid_sd=float(res.std(ddof=1)))
    pd.DataFrame([diag]).to_csv(os.path.join(outdir, "data", "part2_residual_diagnostics.csv"), index=False, float_format="%.5g")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    mean_prof = R.mean(0)
    tg = np.linspace(0, 60, 200)
    cols = {"Zero-order": "#7f7f7f", "Higuchi": "#2ca02c", "First-order": "#d62728", "Weibull": "#9467bd"}
    ax[0].errorbar(TIME, mean_prof, R.std(0, ddof=1), fmt="ko", capsize=3, label="Mean \u00b1 SD (n=%d)" % len(R))
    for m in MODELS:
        f_ = fit_model(TIME, mean_prof, m)
        ax[0].plot(tg, MODELS[m][0](tg, *f_["params"]), color=cols[m], lw=1.8, label=m)
    ax[0].set_ylim(-5, 115); ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Percent released (%)")
    ax[0].set_title("A. Candidate models (fit to mean profile)"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].grid(alpha=.3)
    ax[1].scatter(fitted, res, s=8, alpha=.5); ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xlabel("Fitted release (%)"); ax[1].set_ylabel("Standardised residual (-)"); ax[1].set_title("B. Residuals vs fitted"); ax[1].grid(alpha=.3)
    stats.probplot(res, dist="norm", plot=ax[2]); ax[2].set_title("C. Normal Q-Q (first-order residuals)")
    ax[2].get_lines()[0].set_markersize(3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "figures", "fig2_model_selection.png"), dpi=150); plt.close(fig)
    return summ, diag


def run_study(rng, label, ref, test, n_units, outdir, boot=3000):
    R, kR_true, _ = simulate_units(rng, ref, n_units)
    T, kT_true, _ = simulate_units(rng, test, n_units)
    long = []
    for prod, Y in ((ref.name, R), (test.name, T)):
        for u, y in enumerate(Y, start=1):
            for t, v in zip(TIME, y):
                long.append(dict(study=label, product=prod, unit=u, time_min=t, release_pct=v))
    pd.DataFrame(long).to_csv(os.path.join(outdir, "data", f"study{label}_release_profiles.csv"), index=False, float_format="%.5g")

    fit_rows = []
    for prod, Y in ((ref.name, R), (test.name, T)):
        for u, y in enumerate(Y, start=1):
            f_ = fit_model(TIME, y, "First-order")
            c, k = f_["params"]
            fit_rows.append(dict(study=label, product=prod, unit=u, Cinf_pct=c, k_per_min=k, t50_min=np.log(2) / k,
                                 se_Cinf=f_["se"][0], se_k=f_["se"][1], k_ci95_low=f_["ci_low"][1], k_ci95_high=f_["ci_high"][1],
                                 r2=f_["r2"], rmse_pct=f_["rmse"]))
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(os.path.join(outdir, "data", f"study{label}_first_order_fits.csv"), index=False, float_format="%.5g")
    kR = fits[fits["product"] == ref.name].k_per_min.to_numpy()
    kT = fits[fits["product"] == test.name].k_per_min.to_numpy()
    cmp_ = compare(R, T, kR, kT, rng=rng, boot=boot)
    return dict(label=label, ref=ref, test=test, R=R, T=T, fits=fits, kR=kR, kT=kT, cmp=cmp_)


def fig_study(S, path):
    R, T, c = S["R"], S["T"], S["cmp"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for Y, col, nm in ((R, C_REF, "Reference"), (T, C_TST, "Test")):
        ax[0].errorbar(TIME, Y.mean(0), Y.std(0, ddof=1), fmt="o-", color=col, capsize=3, ms=4, label=f"{nm} (mean \u00b1 SD, n={len(Y)})")
    ax[0].axvspan(TIME[1], c["f2_last_time"], color="gray", alpha=.12, label="f2 window")
    ax[0].axhline(85, color="gray", ls=":", lw=1)
    ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Percent released (%)"); ax[0].set_title("A. Release profiles")
    ax[0].legend(fontsize=7, loc="lower right"); ax[0].grid(alpha=.3)
    for i, (k, col) in enumerate(((S["kR"], C_REF), (S["kT"], C_TST))):
        ax[1].boxplot(k, positions=[i], widths=.5, patch_artist=True, boxprops=dict(facecolor=col, alpha=.4), medianprops=dict(color="k"), showfliers=False)
        ax[1].scatter(np.full(len(k), i) + np.random.default_rng(0).uniform(-.12, .12, len(k)), k, color=col, s=16, zorder=3)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Reference", "Test"]); ax[1].set_ylabel("Fitted k (1/min)")
    ax[1].set_title(f"B. Rate constant, ratio {c['k_ratio']:.1f}% (90% CI {c['k_lo']:.1f}-{c['k_hi']:.1f})", fontsize=9); ax[1].grid(alpha=.3)
    ax[2].hist(c["boots"], bins=40, color="#7f7f7f", alpha=.7)
    ax[2].axvline(F2_MIN, color="r", ls="--", label="f2 = 50"); ax[2].axvline(c["f2"], color="k", label=f"point f2 = {c['f2']:.1f}")
    ax[2].axvline(c["f2_lo"], color="b", ls=":", label=f"90% CI lower = {c['f2_lo']:.1f}")
    ax[2].set_xlabel("Bootstrap f2 (-)"); ax[2].set_ylabel("Count"); ax[2].set_title("C. Bootstrap distribution of f2"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def estimator_mc(rng, n_sim, outdir):
    rows = []
    for sd in (1.0, 3.0, 6.0):
        est = []
        for _ in range(n_sim):
            y = f_first(TIME, 100, 0.07) + rng.normal(0, sd, len(TIME))
            f_ = fit_model(TIME, y, "First-order")
            if f_ is None:
                continue
            est.append([*f_["params"], *f_["ci_low"], *f_["ci_high"]])
        e = np.array(est)
        rows.append(dict(noise_sd_pct=sd, n_fits=len(e),
                         Cinf_bias_pct=e[:, 0].mean() - 100, Cinf_rmse_pct=np.sqrt(np.mean((e[:, 0] - 100) ** 2)),
                         Cinf_cov95=np.mean((e[:, 2] <= 100) & (e[:, 4] >= 100)) * 100,
                         k_bias_pct=100 * (e[:, 1].mean() / 0.07 - 1), k_rmse_pct=100 * np.sqrt(np.mean((e[:, 1] / 0.07 - 1) ** 2)),
                         k_cov95=np.mean((e[:, 3] <= 0.07) & (e[:, 5] >= 0.07)) * 100))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "data", "part4_estimator_performance.csv"), index=False, float_format="%.5g")
    return df


def operating_characteristics(rng, n_reps, n_units, outdir, ratios):
    rows = []
    ref = Product("Reference", 0.07)
    for r in ratios:
        test = Product("Test", 0.07 * r)
        flags = []
        for _ in range(n_reps):
            R, _, _ = simulate_units(rng, ref, n_units)
            T, _, _ = simulate_units(rng, test, n_units)
            kR = np.array([quick_first_order(y)[1] for y in R]); kT = np.array([quick_first_order(y)[1] for y in T])
            c = compare(R, T, kR, kT)
            flags.append([c["f2_pass"], c["k_pass"], c["s_pass"], c["all_pass"]])
        f = np.mean(flags, axis=0)
        rows.append(dict(true_k_ratio=r, reps=n_reps, p_f2_ge_50=f[0], p_k_ratio_in_limits=f[1], p_rate_ratio_in_limits=f[2], p_all_criteria=f[3]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "data", "part5_operating_characteristics.csv"), index=False, float_format="%.4g")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for col, lab, st in (("p_f2_ge_50", "f2 (point estimate) \u2265 50", "--"), ("p_k_ratio_in_limits", "k ratio 90% CI in 80.00-125.00%", "-."),
                         ("p_rate_ratio_in_limits", "Rate ratio 90% CI in 75.00-133.33%", ":"), ("p_all_criteria", "All three criteria", "-")):
        ax.plot(df.true_k_ratio, df[col], st, marker="o", ms=4, lw=2 if col == "p_all_criteria" else 1.3, label=lab)
    ax.axvline(1, color="gray", lw=.6); ax.axvspan(0, .8, color="red", alpha=.04); ax.axvspan(1.25, 2, color="red", alpha=.04)
    ax.set_xlim(df.true_k_ratio.min() - .03, df.true_k_ratio.max() + .03)
    ax.set_xlabel("True Test/Reference rate-constant ratio (-)"); ax.set_ylabel("Probability of declaring similarity (-)")
    ax.set_title(f"Operating characteristics ({n_reps} simulated studies per point, n={n_units} units/arm)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "figures", "fig5_operating_characteristics.png"), dpi=150); plt.close(fig)
    return df


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_report(path, outdir, P1, summ, diag, A, B, est, oc, n_units, mc_reps):
    from PIL import Image as PI
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(fdir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(fdir, "DejaVuSans-Bold.ttf")))
    registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
    ss = getSampleStyleSheet()
    for n in ("Title", "Heading2", "Heading3"):
        ss[n].fontName = "DejaVu-Bold"
    ss["Title"].fontSize, ss["Title"].leading = 17, 21
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="DejaVu", fontSize=8.6, leading=12.3)
    small = ParagraphStyle("s", parent=body, fontSize=7.6, leading=9.8, textColor=colors.HexColor("#444444"))
    W = A4[0] - 4 * cm

    def tbl(data, widths, color_col=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        st = [("FONTNAME", (0, 0), (-1, -1), "DejaVu"), ("FONTSIZE", (0, 0), (-1, -1), 7.3), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
              ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")), ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold")]
        if color_col is not None:
            for i, row in enumerate(data[1:], start=1):
                if row[color_col] in ("Pass", "Fail", "SIMILAR", "NOT SIMILAR"):
                    ok = row[color_col] in ("Pass", "SIMILAR")
                    st.append(("TEXTCOLOR", (color_col, i), (color_col, i), colors.HexColor("#1b7f32" if ok else "#b00020")))
        t.setStyle(TableStyle(st)); return t

    def img(name, width=W):
        p = os.path.join(outdir, "figures", name)
        w, h = PI.open(p).size
        return Image(p, width=width, height=width * h / w)

    def study_rows(S):
        c = S["cmp"]; pw = lambda b: "Pass" if b else "Fail"
        f = S["fits"]
        return [["Criterion (unit)", "Estimate", "90% CI", "Acceptance", "Result"],
                ["f2 similarity factor (-)", f"{c['f2']:.1f}", f"{c['f2_lo']:.1f} - {c['f2_hi']:.1f}", "\u2265 50 (CI lower bound)", pw(c["f2_pass"])],
                ["f1 difference factor (%)", f"{c['f1']:.1f}", "-", "0 - 15 (supportive)", "Pass" if c["f1"] <= 15 else "Fail"],
                ["k ratio, Test/Reference (%)", f"{c['k_ratio']:.1f}", f"{c['k_lo']:.1f} - {c['k_hi']:.1f}", "80.00 - 125.00", pw(c["k_pass"])],
                ["Release-rate ratio vs \u221at (%)", f"{c['s_ratio']:.1f}", f"{c['s_lo']:.1f} - {c['s_hi']:.1f}", "75.00 - 133.33", pw(c["s_pass"])]]

    def param_rows(S):
        f = S["fits"]; rows = [["Product", "Cinf (%)", "k (1/min)", "t50 (min)", "R\u00b2 (-)", "RMSE (%)"]]
        for prod in (S["ref"].name, S["test"].name):
            g = f[f["product"] == prod]
            rows.append([prod, f"{g.Cinf_pct.mean():.1f} \u00b1 {g.Cinf_pct.std():.1f}", f"{g.k_per_min.mean():.4f} \u00b1 {g.k_per_min.std():.4f}",
                         f"{g.t50_min.mean():.1f} \u00b1 {g.t50_min.std():.1f}", f"{g.r2.mean():.4f}", f"{g.rmse_pct.mean():.2f}"])
        return rows

    def jn(n):
        return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]

    def verdict(S):
        c = S["cmp"]
        failed = [nm for nm, ok in (("the f2 similarity factor", c["f2_pass"]), ("the rate-constant ratio", c["k_pass"]),
                                    ("the release-rate ratio", c["s_pass"])) if not ok]
        if not failed:
            return ("The test product met the predefined similarity criteria: f2 was at least 50 (lower 90% bootstrap bound "
                    f"{c['f2_lo']:.1f}) and the 90% confidence intervals of the rate-constant ratio and release-rate ratio were within "
                    "80.00%-125.00% and 75.00%-133.33%, respectively.", True)
        return ("The test product did not meet the predefined similarity criteria because " + jn(failed) +
                " fell outside the acceptance limits.", False)

    vA, okA = verdict(A); vB, okB = verdict(B)
    cA, cB = A["cmp"], B["cmp"]
    fit1 = P1["fit"]
    pn = fit1["params"]; ci_l, ci_h = fit1["ci_low"], fit1["ci_high"]
    allA = oc.loc[(oc.true_k_ratio - 1.0).abs().idxmin()]
    top = summ.loc[summ.mean_akaike_weight.idxmax()]
    r70 = oc.loc[(oc.true_k_ratio - 0.7).abs().idxmin()]
    S = [Paragraph("Kinetic Modelling, Simulation and Statistical Comparison of In-Vitro Release (IVRT) Profiles: A Python Implementation with Similar and Dissimilar Case Studies", ss["Title"]),
         Paragraph("<b>All data in this report are synthetic</b> (simulated release profiles with known true parameters). The report demonstrates and tests an "
                   "analysis workflow; it contains no measurements of any real product and is not a validated regulatory method.", small),
         Spacer(1, 6), Paragraph("Abstract", ss["Heading2"]),
         Paragraph("A Python workflow was developed to simulate, model and statistically compare in-vitro release profiles. A first-order release "
                   "model, C(t) = C<sub>inf</sub>(1 - exp(-kt)), was fitted by nonlinear least squares and its parameter uncertainty quantified. "
                   "Alternative release models were ranked by corrected Akaike information criterion (AICc). Two Test-versus-Reference case studies "
                   f"with unit-to-unit variability (n = {n_units} units per product) were compared using the f2 similarity factor with a bias-corrected "
                   "bootstrap confidence interval, the ratio of first-order rate constants, and the ratio of release rates against the square root of time. "
                   f"Case Study A (comparable release): {'similar' if okA else 'not similar'}; Case Study B (slower release): {'similar' if okB else 'not similar'}. "
                   f"A simulation of {mc_reps} studies per effect size describes how the probability of declaring similarity changes with the true rate-constant ratio.", body),
         Spacer(1, 4), Paragraph("1. Methods", ss["Heading2"]),
         Paragraph("<b>Data generation.</b> Release at time t (0 to 60 min, every 5 min) for unit i was simulated as C<sub>inf,i</sub>(1 - exp(-k<sub>i</sub>t)) "
                   "plus additive Gaussian noise (SD 3 percentage points, as in the MATLAB script), with log-normal unit-to-unit variability in k (log SD 0.07) "
                   "and C<sub>inf</sub> (log SD 0.02). Time zero was fixed at 0%. <b>Fitting.</b> Nonlinear least squares (Levenberg-Marquardt/trust-region "
                   "via SciPy <i>curve_fit</i>, the counterpart of <i>fminsearch</i>) with standard errors from the covariance matrix and t-based 95% CIs. "
                   "<b>Model selection.</b> AICc and Akaike weights for zero-order, Higuchi, first-order and Weibull models. "
                   "<b>Comparison.</b> (i) f2 = 50 log<sub>10</sub>{100/\u221a[1 + (1/n)\u03a3(R<sub>t</sub> - T<sub>t</sub>)<super>2</super>]} over the points up to the first "
                   "time both means reach 85% (at most one point beyond 85%), with a bias-corrected percentile bootstrap (3000 resamples of units) and a "
                   "lower-bound criterion of 50; (ii) geometric-mean ratio of per-unit k with a 90% Welch CI on the log scale against 80.00%-125.00%; "
                   "(iii) ratio of per-unit release rates (slope of release vs \u221at over time points where the Reference mean is at most 80%) against "
                   "75.00%-133.33%, as used in semisolid IVRT comparisons. A product pair is called similar only if all three criteria are met. "
                   "The f1 factor, a Welch t-test and a Mann-Whitney test are given as supportive information.", body),
         PageBreak(),
         Paragraph("2. Part 1: Reproduction of the MATLAB Example", ss["Heading2"]),
         img("fig1_single_profile.png"),
         Paragraph("Figure 1. Single noisy profile (true C<sub>inf</sub> = 100%, k = 0.07 1/min) with fitted curve, 95% confidence band and residuals.", small), Spacer(1, 4),
         tbl([["Parameter (unit)", "True", "Fitted (nonlinear LS)", "Std. error", "95% CI", "Nelder-Mead (check)"],
              ["Cinf (%)", "100", f"{pn[0]:.2f}", f"{fit1['se'][0]:.2f}", f"{ci_l[0]:.2f} - {ci_h[0]:.2f}", f"{P1['nm'][0]:.2f}"],
              ["k (1/min)", "0.0700", f"{pn[1]:.4f}", f"{fit1['se'][1]:.4f}", f"{ci_l[1]:.4f} - {ci_h[1]:.4f}", f"{P1['nm'][1]:.4f}"]],
             [3.2*cm, 1.6*cm, 3.4*cm, 2.2*cm, 3.6*cm, 3.2*cm]), Spacer(1, 3),
         Paragraph(f"Goodness of fit: R\u00b2 = {fit1['r2']:.4f}, RMSE = {fit1['rmse']:.2f}% points (true noise SD 3.0). The simplex search (equivalent to MATLAB's fminsearch) "
                   "reproduces the least-squares solution. The numbers differ from the MATLAB run only because the random-number generators differ.", body),
         Spacer(1, 8), Paragraph("3. Part 2: Model Selection and Residual Diagnostics", ss["Heading2"]), img("fig2_model_selection.png"),
         Paragraph(f"Figure 2. Candidate models, and residual diagnostics for the first-order model (n = {diag['n_res']} residuals from Reference units of Case Study A).", small),
         Spacer(1, 4),
         tbl([["Model", "Mean AICc (-)", "Mean Akaike weight (-)", "Best-ranked units (of %d)" % n_units, "Mean adj. R\u00b2 (-)", "Mean RMSE (%)"]] +
             [[r.model, f"{r.mean_aicc:.1f}", f"{r.mean_akaike_weight:.3f}", int(r.units_best), f"{r.mean_adj_r2:.4f}", f"{r.mean_rmse:.2f}"] for r in summ.itertuples()],
             [2.6*cm, 2.3*cm, 3.4*cm, 3.9*cm, 2.8*cm, 2.2*cm]), Spacer(1, 3),
         Paragraph(f"Residual diagnostics (first-order): Shapiro-Wilk W = {diag['shapiro_W']:.3f} (p = {diag['shapiro_p']:.2f}); mean Durbin-Watson statistic = {diag['dw_mean']:.2f} "
                   "(values near 2 indicate little serial correlation). The data were generated from a first-order process. "
                   f"{top.model} had the highest mean Akaike weight ({top.mean_akaike_weight:.2f}) and was the best-ranked model in {int(top.units_best)} of {n_units} units; "
                   "the Weibull model (which contains first-order kinetics as a special case) is competitive because it has an extra parameter. "
                   "This is a check on the ranking procedure, not evidence about real products, where several models may be indistinguishable.", body),
         PageBreak()]

    for lab, SS_, v, ok, fig in (("A", A, vA, okA, "fig3_study_A.png"), ("B", B, vB, okB, "fig4_study_B.png")):
        c = SS_["cmp"]
        S += [Paragraph(f"{4 if lab == 'A' else 5}. Case Study {lab}: Test with k = {SS_['test'].k:.3f} 1/min vs Reference k = {SS_['ref'].k:.3f} 1/min (true ratio {100*SS_['test'].k/SS_['ref'].k:.1f}%)", ss["Heading2"]),
              img(fig), Paragraph(f"Figure {3 if lab == 'A' else 4}. Case Study {lab}: profiles, fitted rate constants and bootstrap f2.", small), Spacer(1, 4),
              tbl(param_rows(SS_), [2.6*cm, 3*cm, 3.6*cm, 3*cm, 2*cm, 2*cm]), Spacer(1, 4),
              tbl(study_rows(SS_), [4.6*cm, 2.3*cm, 3*cm, 4.2*cm, 2.2*cm], color_col=4), Spacer(1, 3),
              Paragraph(f"f2 window: 5 to {c['f2_last_time']:.0f} min ({c['f2_points']} points). Release-rate window: {c['s_window'][0]:.0f} to {c['s_window'][1]:.0f} min. "
                        f"Point-wise variability rule (CV \u2264 20% at first point, \u2264 10% afterwards): {'met' if c['cv_ok'] else 'not met'} "
                        f"(maximum CV {c['cv_max_first']:.1f}% first point, {c['cv_max_later']:.1f}% later); the bootstrap interval is used for f2 regardless. "
                        f"Supportive tests on log k: Welch t-test p = {c['p_t_logk']:.2g}; Mann-Whitney p = {c['p_mwu_k']:.2g}. These test for any difference and are not similarity "
                        "criteria: a small p-value can coexist with similarity inside the acceptance limits.", small), Spacer(1, 4),
              Paragraph(f"<b>Conclusion.</b> {v} <b>Outcome: {'SIMILAR' if ok else 'NOT SIMILAR'}</b> (simulated data).", body)]
        S.append(PageBreak() if lab == "A" else Spacer(1, 8))
    S += [PageBreak(), Paragraph("6. Part 4: Estimator Performance (Monte Carlo)", ss["Heading2"]),
          Paragraph(f"For the single-profile design of Part 1 (13 time points), {int(est.n_fits.iloc[0]):,} noisy profiles were simulated at each noise level and fitted. "
                    "Bias and RMSE are relative to the true values; coverage is the percentage of 95% CIs containing the true value.", body), Spacer(1, 3),
          tbl([["Noise SD (% pts)", "Cinf bias (%)", "Cinf RMSE (%)", "Cinf coverage (%)", "k bias (%)", "k RMSE (%)", "k coverage (%)"]] +
              [[f"{r.noise_sd_pct:.0f}", f"{r.Cinf_bias_pct:+.2f}", f"{r.Cinf_rmse_pct:.2f}", f"{r.Cinf_cov95:.1f}", f"{r.k_bias_pct:+.2f}", f"{r.k_rmse_pct:.2f}", f"{r.k_cov95:.1f}"]
               for r in est.itertuples()], [2.6*cm, 2.2*cm, 2.4*cm, 2.8*cm, 2*cm, 2.2*cm, 2.6*cm]), Spacer(1, 8),
          Paragraph("7. Part 5: Operating Characteristics of the Similarity Decision", ss["Heading2"]),
          Paragraph(f"For each true Test/Reference rate-constant ratio, {mc_reps} complete studies (simulation, per-unit fitting, all criteria; f2 by point estimate only, without "
                    "bootstrap, to keep the simulation fast) were generated. Curves show the probability that each criterion, and all three together, declare similarity.", body),
          img("fig5_operating_characteristics.png", W * 0.85), Spacer(1, 3),
          tbl([["True k ratio (-)", "P(f2 \u2265 50) (-)", "P(k ratio in limits) (-)", "P(rate ratio in limits) (-)", "P(all three) (-)"]] +
              [[f"{r.true_k_ratio:.2f}", f"{r.p_f2_ge_50:.2f}", f"{r.p_k_ratio_in_limits:.2f}", f"{r.p_rate_ratio_in_limits:.2f}", f"{r.p_all_criteria:.2f}"] for r in oc.itertuples()],
              [3*cm, 3*cm, 3.6*cm, 3.8*cm, 3*cm]), Spacer(1, 3),
          Paragraph(f"Monte Carlo standard error is at most {0.5/np.sqrt(mc_reps):.3f} for each probability. At the true ratio of {allA.true_k_ratio:.2f} the probability of declaring "
                    f"similarity was {allA.p_all_criteria:.2f}; near and beyond the limits it falls, which describes the method's discrimination (and the consumer's risk "
                    "at ratios outside the limits) for this design, noise level and sample size only.", body),
          PageBreak(), Paragraph("8. Discussion and Limitations", ss["Heading2"]),
          Paragraph(f"&bull; The fitting procedure recovered the true parameters of the single profile and, in the Monte Carlo, its 95% CIs covered the truth at about the nominal rate "
                    f"(k coverage {est.k_cov95.min():.0f}-{est.k_cov95.max():.0f}% across noise levels).<br/>"
                    f"&bull; Case Study A (true k ratio about {100*A['test'].k/A['ref'].k:.0f}%) was declared {'similar' if okA else 'not similar'}; Case Study B (true ratio about "
                    f"{100*B['test'].k/B['ref'].k:.0f}%) was declared {'similar' if okB else 'not similar'}. A single draw does not show reliability, which is why the operating-characteristic "
                    "simulation is included.<br/>"
                    f"&bull; The release-rate (vs \u221at) criterion was the least sensitive: at a true ratio of {r70.true_k_ratio:.2f} it declared similarity with probability {r70.p_rate_ratio_in_limits:.2f}, "
                    "because it is evaluated over the early part of the profile and has wider limits (75.00%-133.33%). Because all criteria must pass, the most sensitive one drives the decision.<br/>"
                    "&bull; f2 has known limitations: it is a point-estimate metric that ignores variability, so the bootstrap interval and the variability rule are reported alongside it.<br/>"
                    "&bull; Several criteria are combined with a simple 'all must pass' rule. This is an illustration, not a harmonised regulatory decision rule; real submissions follow "
                    "the product-specific guidance and pre-specified statistical plan agreed with the agency.<br/>"
                    "&bull; Semisolid IVRT usually uses vertical diffusion cells and release proportional to \u221at (with several cells and lots), whereas first-order kinetics is typical for oral "
                    "dissolution. Both are covered here only as a modelling demonstration, and unit counts, sampling times and acceptance limits must be adapted to the real method.<br/>"
                    "&bull; Data are generated by the same model that is fitted, with Gaussian additive noise; real data show heteroscedasticity, lag times, sink-condition loss and "
                    "membrane effects that this simulation does not represent.", body), Spacer(1, 8),
          Paragraph("9. Conclusion", ss["Heading2"]),
          Paragraph("The Python workflow simulated release data, fitted first-order kinetics with quantified uncertainty, ranked alternative release models, and compared Test with "
                    "Reference products using f2 with a bootstrap interval, a rate-constant ratio and a release-rate ratio. "
                    f"It returned a '{'similar' if okA else 'not similar'}' outcome for the comparable product (Case Study A) and a '{'similar' if okB else 'not similar'}' outcome for the "
                    "slower product (Case Study B), and the operating-characteristic simulation shows how that decision varies with the true rate-constant ratio. "
                    "Use with real release data would need method-specific validation and an agency-agreed statistical approach.", body)]
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.7*cm, bottomMargin=1.7*cm,
                            title="IVRT kinetic modelling and statistical comparison")
    doc.build(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--units", type=int, default=12)
    ap.add_argument("--mc-reps", type=int, default=150)
    ap.add_argument("--est-sims", type=int, default=1000)
    a = ap.parse_args()
    for sub in ("data", "figures"):
        os.makedirs(os.path.join(a.outdir, sub), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    P1 = part1(a.outdir)
    ref = Product("Reference", 0.07)
    A = run_study(rng, "A", ref, Product("Test", 0.072), a.units, a.outdir)
    B = run_study(rng, "B", ref, Product("Test", 0.045), a.units, a.outdir)
    summ, diag = part2(A["R"], a.outdir)
    fig_study(A, os.path.join(a.outdir, "figures", "fig3_study_A.png"))
    fig_study(B, os.path.join(a.outdir, "figures", "fig4_study_B.png"))
    est = estimator_mc(rng, a.est_sims, a.outdir)
    oc = operating_characteristics(rng, a.mc_reps, a.units, a.outdir, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6])

    rows = []
    for S in (A, B):
        c = S["cmp"]
        rows.append({k: v for k, v in c.items() if k not in ("boots", "slopes", "s_window")} | dict(study=S["label"], true_k_ratio=S["test"].k / S["ref"].k))
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "data", "comparison_results.csv"), index=False, float_format="%.5g")
    report = os.path.join(a.outdir, "IVRT_kinetic_report.pdf")
    build_report(report, a.outdir, P1, summ, diag, A, B, est, oc, a.units, a.mc_reps)

    print("Part 1 fit:", dict(zip(["Cinf", "k"], P1["fit"]["params"].round(4))), "R2", round(P1["fit"]["r2"], 4))
    print(summ.round(3).to_string(index=False))
    for S in (A, B):
        c = S["cmp"]
        print(S["label"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k in
              ("f2", "f2_lo", "f1", "k_ratio", "k_lo", "k_hi", "s_ratio", "s_lo", "s_hi", "f2_pass", "k_pass", "s_pass", "all_pass", "cv_ok")})
    print(est.round(3).to_string(index=False)); print(oc.round(2).to_string(index=False)); print("Report:", report)


if __name__ == "__main__":
    main()
