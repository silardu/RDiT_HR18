from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

# DGP imports
from _1_mc_sims import (
    dgp_step,
    dgp_ar1,
    dgp_sharp_decay,
    poly_terms,
    ols_fit,
    bic_from_rss,
    rescale_to_unit_interval,
    _add_const,
)

# utilss
def ensure_dir(p: str) -> None:
    if p:
        os.makedirs(p, exist_ok=True)

def simulate_one_path(
    *,
    dgp_func,
    dgp_kwargs: dict,
    T: int,
    t0: int,
    beta_true: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, r=t-t0, y, D_est) from your DGP."""
    rng = np.random.default_rng(seed)
    y, t, D = dgp_func(T=T, t0=t0, beta=beta_true, rng=rng, **dgp_kwargs)
    r = (t - t0).astype(float)
    return t.astype(int), r, y.astype(float), D.astype(float)


def global_poly_bic_fitcurve(
    y: np.ndarray,
    t: np.ndarray,
    D: np.ndarray,
    *,
    max_order: int = 9,
    min_order: int = 1,
) -> dict:
    """
    Mirrors est_global_poly_bic:
      t0 = min t with D=1
      r  = rescale_to_unit_interval(t - t0)
      y ~ 1 + D + poly(r)
      choose order by BIC
    Returns fitted yhat over the FULL sample (same t grid).
    """
    t0_hat = int(t[D == 1].min())
    r = rescale_to_unit_interval(t - t0_hat)

    best = {"bic": np.inf, "order": None, "params": None, "t0": t0_hat}
    for P in range(min_order, max_order + 1):
        Z = poly_terms(r, P)
        X = np.column_stack([np.ones(len(y)), D, Z])
        params, rss = ols_fit(y, X)
        bic = bic_from_rss(rss, len(y), X.shape[1])
        if bic < best["bic"]:
            best.update(bic=bic, order=P, params=params)

    Zbest = poly_terms(r, best["order"])
    Xfull = np.column_stack([np.ones(len(y)), D, Zbest])
    yhat = Xfull @ best["params"]

    return {"order": best["order"], "yhat": yhat, "bic": best["bic"], "t0": best["t0"]}

def local_linear_fit_lines(
    y: np.ndarray,
    t: np.ndarray,
    D: np.ndarray,
    *,
    bw: int = 60,
) -> dict:
    """
    Mirrors est_local_linear_rdit 
      t0 = min t with D=1
      r = t - t0
      restrict |r|<=bw
      regress y on [1, D, r, D*r]
    Returns fitted line segments (pre/post) within the window.
    """
    t0_hat = int(t[D == 1].min())
    r = (t - t0_hat).astype(float)
    mask = np.abs(r) <= bw

    yy = y[mask]
    DD = D[mask]
    rr = r[mask]

    X = np.column_stack([DD, rr, DD * rr])
    X = _add_const(X)  # -> [1, D, r, D*r]
    params, _rss = ols_fit(yy, X)

    a, tau, b, c = [float(v) for v in params]

    xpre = np.linspace(-bw, 0, 150)
    xpost = np.linspace(0, bw, 150)
    ypre = a + b * xpre
    ypost = a + tau + (b + c) * xpost

    return {"t0": t0_hat, "xpre": xpre, "ypre": ypre, "xpost": xpost, "ypost": ypost}

# -------------------------
# Plot helpers
# -------------------------
def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def plot_global_poly_vs_local_linear_60d(
    *,
    r: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    title: str,
    outpath: str,
    ll_bw_days: int = 60,
    poly_max_order: int = 9,
) -> None:
    """
    LEFT: Global polynomial (BIC) exactly like est_global_poly_bic
    RIGHT: Local linear within +/- bw days exactly like est_local_linear_rdit
    """
    ensure_dir(os.path.dirname(outpath))

    c_pts = "#7aa0c4"
    c_fit = "#084c7a"
    c_cut = "#6b6b6b"

    t = np.arange(len(y))

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)

    # --- LEFT: Global polynomial (full sample) ---
    axL.scatter(r, y, s=18, alpha=0.65, color=c_pts, edgecolor="none", zorder=2)

    fit = global_poly_bic_fitcurve(y, t, D, max_order=poly_max_order, min_order=1)
    axL.plot(r, fit["yhat"], lw=4.0, color=c_fit, zorder=3)

    axL.axvline(0.0, color=c_cut, lw=2.0, alpha=0.85, zorder=1)
    axL.set_title("Global polynomial")
    axL.set_xlabel("Days relative to cutoff (t - t0)")
    axL.set_ylabel("Simulated data")
    _style_axes(axL)

    # --- RIGHT: Local linear (+/- bw days) ---
    h = int(ll_bw_days)
    m = (r >= -h) & (r <= h)
    axR.scatter(r[m], y[m], s=28, alpha=0.65, color=c_pts, edgecolor="none", zorder=2)

    ll = local_linear_fit_lines(y, t, D, bw=h)
    axR.plot(ll["xpre"], ll["ypre"], lw=4.0, color=c_fit, zorder=3)
    axR.plot(ll["xpost"], ll["ypost"], lw=4.0, color=c_fit, zorder=3)

    axR.axvline(0.0, color=c_cut, lw=2.0, alpha=0.85, zorder=1)
    axR.set_title("Local linear")
    axR.set_xlabel("Days relative to cutoff (t - t0)")
    _style_axes(axR)

    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)

def plot_sharp_decay_bic_misspecification(
    *,
    r: np.ndarray,
    y: np.ndarray,
    t0: int,
    L: int,
    title: str,
    outpath: str,
    poly_max_order: int = 9,
) -> None:
    """
    Same global-poly-BIC estimator, two specifications for D:
      - Misspecified: permanent D = 1{t>=t0}
      - Correct:      one-year D = 1{t0<=t<t0+L}
    """
    ensure_dir(os.path.dirname(outpath))

    c_pts = "#7aa0c4"
    c_good = "#084c7a"
    c_bad = "#b22222"
    c_cut = "#6b6b6b"

    t = np.arange(len(y))
    D_perm = (t >= t0).astype(float)
    D_1yr = ((t >= t0) & (t < t0 + L)).astype(float)

    fit_perm = global_poly_bic_fitcurve(y, t, D_perm, max_order=poly_max_order, min_order=1)
    fit_1yr = global_poly_bic_fitcurve(y, t, D_1yr, max_order=poly_max_order, min_order=1)

    fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.6))

    ax.scatter(r, y, s=18, alpha=0.65, color=c_pts, edgecolor="none", label="Residuals", zorder=2)
    ax.plot(r, fit_1yr["yhat"], lw=4.2, color=c_good, label="Correctly specified", zorder=4)
    ax.plot(r, fit_perm["yhat"], lw=2.2, color=c_bad, label="Misspecified)", zorder=3)

    ax.axvline(0.0, color=c_cut, lw=2.0, alpha=0.85, zorder=1)
    ax.set_title(title)
    ax.set_xlabel("Days relative to cutoff (t - t0)")
    ax.set_ylabel("Simulated data")
    _style_axes(ax)
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    FIG_DIR = "figures/rdit"
    ensure_dir(FIG_DIR)

    T = 8 * 365
    t0 = 4 * 365

    beta_true = -0.2
    seed = 123

    # 1) No-confounders (step) — global poly (full) + local linear (+/-60d)
    t, r, y, D = simulate_one_path(
        dgp_func=dgp_step,
        dgp_kwargs={},
        T=T, t0=t0, beta_true=beta_true,
        seed=seed,
    )
    plot_global_poly_vs_local_linear_60d(
        r=r, y=y, D=D,
        title="No confounders",
        outpath=os.path.join(FIG_DIR, "fig_step_global_vs_locallinear60.png"),
        ll_bw_days=60,
        poly_max_order=9,
    )

    # 2) Sharp decay (L=365): misspecified permanent D vs correct one-year D
    L = 365
    t, r, y, _D_est = simulate_one_path(
        dgp_func=dgp_sharp_decay,
        dgp_kwargs={"L": L},
        T=T, t0=t0, beta_true=beta_true,
        seed=seed + 30_000,
    )
    plot_sharp_decay_bic_misspecification(
        r=r, y=y,
        t0=t0, L=L,
        title="Global polynomial overfitting with sharp decay",
        outpath=os.path.join(FIG_DIR, "fig_sharp_decay_bic_misspec.png"),
        poly_max_order=9,
    )

    # 3) AR(1) — daily only (no monthly bins anywhere)
    for alpha in [0.3, 0.7]:
        t, r, y, D = simulate_one_path(
            dgp_func=dgp_ar1,
            dgp_kwargs={"alpha": alpha},
            T=T, t0=t0, beta_true=beta_true,
            seed=seed + 20_000 + int(alpha * 1000),
        )
        plot_global_poly_vs_local_linear_60d(
            r=r, y=y, D=D,
            title=f"AR(1), α={alpha}",
            outpath=os.path.join(FIG_DIR, f"fig_ar1_alpha{alpha}_global_vs_ll60.png"),
            ll_bw_days=60,
            poly_max_order=9,
        )

    print("Saved figures to:", FIG_DIR)
