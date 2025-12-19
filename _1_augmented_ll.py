import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Some helpers
def ensure_dir(p: str) -> None:
    if p:
        os.makedirs(p, exist_ok=True)

def _ols_beta(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta

def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle=(0, (4, 4)), linewidth=1.0, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def _ll_fit_lines(y: np.ndarray, t: np.ndarray, t0: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mask = np.abs(t - t0) <= h
    r = (t[mask] - t0).astype(float)
    D = (t[mask] >= t0).astype(float)
    yw = y[mask]

    X = np.column_stack([np.ones_like(r), D, r, D * r])
    b = _ols_beta(yw, X)
    a, beta, slope_pre, slope_change = [float(v) for v in b]

    xpre = np.linspace(-h, 0, 200)
    xpost = np.linspace(0, h, 200)
    ypre = a + slope_pre * xpre
    ypost = a + beta + (slope_pre + slope_change) * xpost
    return xpre, ypre, xpost, ypost

def plot_raw_vs_augmented(
    *,
    y: np.ndarray,
    dow: np.ndarray,
    t0: int,
    h: int,
    title: str,
    outpath: str,
) -> None:
    """
    Panel 1: raw y points in +/-h (no fit)
    Panel 2: residuals after full-sample DOW de-meaning + local linear fit
    """
    ensure_dir(os.path.dirname(outpath))

    c_pts = "#7aa0c4"
    c_fit = "#084c7a"
    c_cut = "#6b6b6b"

    t = np.arange(len(y))
    r = (t - t0).astype(float)
    m = np.abs(r) <= h

    # augmented residuals: subtract full-sample DOW means
    dow_means = np.array([y[dow == k].mean() for k in range(7)])
    y_res = y - dow_means[dow]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)

    # raw points only
    ax1.scatter(r[m], y[m], s=28, alpha=0.65, color=c_pts, edgecolor="none", zorder=2)
    ax1.axvline(0.0, color=c_cut, lw=2.0, alpha=0.85, zorder=1)
    ax1.set_title("Raw outcome (window only)")
    ax1.set_xlabel("Days relative to cutoff (t - t0)")
    ax1.set_ylabel("Outcome")
    _style_axes(ax1)

    # residuals + local linear fit
    ax2.scatter(r[m], y_res[m], s=28, alpha=0.65, color=c_pts, edgecolor="none", zorder=2)
    xpre, ypre, xpost, ypost = _ll_fit_lines(y_res, t, t0, h)
    ax2.plot(xpre, ypre, lw=4.0, color=c_fit, zorder=3)
    ax2.plot(xpost, ypost, lw=4.0, color=c_fit, zorder=3)
    ax2.axvline(0.0, color=c_cut, lw=2.0, alpha=0.85, zorder=1)
    ax2.set_title("Residuals (DOW de-meaned on full sample)")
    ax2.set_xlabel("Days relative to cutoff (t - t0)")
    _style_axes(ax2)

    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)

def _beta_local_linear(yw: np.ndarray, rw: np.ndarray, Dw: np.ndarray) -> float:
    # y = a + beta*D + b*r + c*(D*r) + e
    X = np.column_stack([np.ones_like(rw), Dw, rw, Dw * rw])
    return float(_ols_beta(yw, X)[1])

def _beta_local_linear_with_dow_fe(yw: np.ndarray, rw: np.ndarray, Dw: np.ndarray, doww: np.ndarray) -> float:
    # Mon baseline; include Tue..Sun dummies (6)
    dummies = np.column_stack([(doww == k).astype(float) for k in range(1, 7)])
    X = np.column_stack([np.ones_like(rw), Dw, rw, Dw * rw, dummies])
    return float(_ols_beta(yw, X)[1])

# DGP
def simulate_series(
    T: int,
    beta: float,
    alpha: float,
    gamma: np.ndarray,
    sigma: float,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    dow = t % 7  # 0=Mon,...,6=Sun

    # Force cutoff to be Monday near the middle
    t0 = (T // 2) - ((T // 2) % 7)
    D = (t >= t0).astype(float)

    eps = rng.normal(0.0, sigma, size=T)

    y = np.zeros(T, dtype=float)
    for k in range(1, T):
        y[k] = alpha * y[k - 1] + gamma[dow[k]] + beta * D[k] + eps[k]

    return y, dow, t0

def estimate_three_ways(y: np.ndarray, dow: np.ndarray, t0: int, h: int) -> tuple[float, float, float]:
    t = np.arange(len(y))
    mask = np.abs(t - t0) <= h

    rw = (t[mask] - t0).astype(float)
    Dw = (t[mask] >= t0).astype(float)
    yw = y[mask]
    doww = dow[mask]

    # (i) local linear, omit DOW
    beta1 = _beta_local_linear(yw, rw, Dw)

    # (ii) local linear + DOW FE estimated in-window
    beta2 = _beta_local_linear_with_dow_fe(yw, rw, Dw, doww)

    # (iii) augmented: estimate DOW means on full sample, residualize, then local linear
    dow_means = np.array([y[dow == k].mean() for k in range(7)])
    y_res = y - dow_means[dow]
    beta3 = _beta_local_linear(y_res[mask], rw, Dw)

    return beta1, beta2, beta3

##### MC and tables
def run_mc(
    R: int = 1500,
    T: int = 8 * 365,
    h: int = 5,
    beta_true: float = -0.2,
    alpha: float = 0.2,
    sigma: float = 1.0,
    gamma: np.ndarray | None = None,
    seed0: int = 50_000,
) -> tuple[np.ndarray, dict]:
    if gamma is None:
        gamma = np.array([0.40, 0.10, 0.05, 0.00, -0.05, -0.10, -0.20], dtype=float)

    out = np.empty((R, 3), dtype=float)
    for r in range(R):
        y, dow, t0 = simulate_series(
            T=T, beta=beta_true, alpha=alpha, gamma=gamma, sigma=sigma, seed=seed0 + r
        )
        out[r] = estimate_three_ways(y, dow, t0, h)

    meta = dict(
        R=R,
        T=T,
        h=h,
        n_local=2 * h + 1,   # observations in local window
        beta_true=beta_true,
        alpha=alpha,
        sigma=sigma,
    )
    return out, meta

def make_results_table(out: np.ndarray, meta: dict) -> pd.DataFrame:
    labels = [
        "(i) local linear, omit DOW",
        "(ii) local linear + DOW FE (in-window)",
        "(iii) augmented local linear (DOW full-sample)",
    ]
    beta_true = float(meta["beta_true"])

    df = pd.DataFrame({
        "Estimator": labels,
        "Mean(beta_hat)": out.mean(axis=0),
        "SD(beta_hat)": out.std(axis=0, ddof=1),
        "Bias": out.mean(axis=0) - beta_true,
        "RMSE": np.sqrt(((out - beta_true) ** 2).mean(axis=0)),
        "R (reps)": meta["R"],
        "T (days)": meta["T"],
        "h (days)": meta["h"],
        "Local N (=2h+1)": meta["n_local"],
        "alpha": meta["alpha"],
        "sigma": meta["sigma"],
        "beta_true": beta_true,
    })
    return df

def make_design_table(meta: dict) -> pd.DataFrame:
    rows = [
        ("Replications (R)", meta["R"]),
        ("Sample length (T)", meta["T"]),
        ("Cutoff alignment", "Forced to Monday"),
        ("Local bandwidth (h)", meta["h"]),
        ("Local sample size (2h+1)", meta["n_local"]),
        ("True treatment effect (beta)", meta["beta_true"]),
        ("AR(1) persistence (alpha)", meta["alpha"]),
        ("Shock SD (sigma)", meta["sigma"]),
        ("Day-of-week pattern", "gamma[Mon..Sun] set ex ante"),
    ]
    return pd.DataFrame(rows, columns=["Design element", "Value"])


def sweep_bandwidth_means(
    *,
    R: int,
    T: int,
    h_min: int,
    h_max: int,
    beta_true: float,
    alpha: float,
    sigma: float,
    gamma: np.ndarray,
    seed0: int,
) -> pd.DataFrame:
    hs = np.arange(h_min, h_max + 1)
    rows = []
    for h in hs:
        out, _ = run_mc(
            R=R, T=T, h=int(h),
            beta_true=beta_true, alpha=alpha, sigma=sigma,
            gamma=gamma, seed0=seed0
        )
        rows.append({
            "h": int(h),
            "mean_beta_dow_fe": float(out[:, 1].mean()),
            "mean_beta_aug": float(out[:, 2].mean()),
            "sd_beta_dow_fe": float(out[:, 1].std(ddof=1)),
            "sd_beta_aug": float(out[:, 2].std(ddof=1)),
        })
    return pd.DataFrame(rows)

def plot_bandwidth_sweep(
    df: pd.DataFrame,
    *,
    beta_true: float,
    title: str,
    outpath: str,
) -> None:
    ensure_dir(os.path.dirname(outpath))

    c_pts = "#7aa0c4"
    c_fit = "#084c7a"
    c_cut = "#6b6b6b"

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot(df["h"], df["mean_beta_dow_fe"], lw=3.2, color=c_fit,
            label="Local linear + DOW FE (in-window)")
    ax.plot(df["h"], df["mean_beta_aug"], lw=3.2, color=c_pts,
            label="Augmented local linear")
    ax.axhline(beta_true, color=c_cut, lw=2.0, alpha=0.85, linestyle=(0, (6, 4)),
               label="True effect")

    ax.set_xlabel("Bandwidth h (days)")
    ax.set_ylabel(f"Mean $\hat{{\\beta}}$ ")
    ax.set_title(title)
    _style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)

# Main
if __name__ == "__main__":
    # outputs
    ensure_dir("mc_outputs/3_augmented_ll")
    ensure_dir("mc_outputs/3_tables")

    gamma = np.array([0.40, 0.10, 0.05, 0.00, -0.05, -0.10, -0.20], dtype=float)

    # Monte Carlo for h = 5 and h = 12
    out5, meta5 = run_mc(R=1500, h=5, beta_true=-0.2, alpha=0.2, gamma=gamma)
    out12, meta12 = run_mc(R=1500, h=12, beta_true=-0.2, alpha=0.2, gamma=gamma)

    design5 = make_design_table(meta5)
    res5 = make_results_table(out5, meta5)

    design12 = make_design_table(meta12)
    res12 = make_results_table(out12, meta12)

    # save design and results tables used in the paper
    design5.to_csv("mc_outputs/3_tables/design_table_h5.csv", index=False)
    res5.to_csv("mc_outputs/3_tables/results_table_h5.csv", index=False)
    design12.to_csv("mc_outputs/3_tables/design_table_h12.csv", index=False)
    res12.to_csv("mc_outputs/3_tables/results_table_h12.csv", index=False)

    # illustrative figure (raw vs augmented)
    y, dow, t0 = simulate_series(T=8*365, beta=-0.2, alpha=0.2, gamma=gamma, sigma=1.0, seed=123)
    plot_raw_vs_augmented(
        y=y, dow=dow, t0=t0, h=12,
        title="Monday effect + cutoff on Monday: raw vs augmented residuals",
        outpath="mc_outputs/3_tables/fig_raw_vs_augmented_h12.png",
    )

    # DGP bandwidth 5 to 30 sweep + plot (kept in augmented-ll folder)
    sweep = sweep_bandwidth_means(
        R=1500,
        T=8 * 365,
        h_min=5,
        h_max=30,
        beta_true=-0.2,
        alpha=0.2,
        sigma=1.0,
        gamma=gamma,
        seed0=50_000,   # keep same seeds across h for clean comparisons
    )
    sweep.to_csv("mc_outputs/3_augmented_ll/bandwidth_sweep_means_h5_to_h30.csv", index=False)

    plot_bandwidth_sweep(
        sweep,
        beta_true=-0.2,
        title="Mean $\\hat{\\beta}$ on different bandwidth selections",
        outpath="mc_outputs/3_augmented_ll/fig_bandwidth_sweep_means_h5_to_h30.png",
    )
