from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import statsmodels.api as sm


####### Utilities
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def bic_from_rss(rss: float, n: int, k: int) -> float:
    rss = max(float(rss), 1e-12)
    return n * math.log(rss / n) + k * math.log(n)

def ols_fit(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    res = sm.OLS(y, X).fit()
    rss = float(np.sum(res.resid ** 2))
    return res.params, rss

def rescale_to_unit_interval(r: np.ndarray) -> np.ndarray:
    """Map r to roughly [-1, 1] to avoid numerical blowups in r^p."""
    denom = np.max(np.abs(r))
    if denom <= 0:
        return r.astype(float)
    return (r / denom).astype(float)

def poly_terms(r: np.ndarray, order: int) -> np.ndarray:
    if order <= 0:
        return np.empty((len(r), 0))
    return np.column_stack([r ** p for p in range(1, order + 1)])

def _add_const(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X])

def _ols_beta(y: np.ndarray, X: np.ndarray, beta_idx: int = 1) -> float:
    res = sm.OLS(y, X).fit()
    return float(res.params[beta_idx])


####### DGPs
def dgp_step(T, t0, beta, rng):
    t = np.arange(T)
    D = (t >= t0).astype(float)
    y = beta * D + rng.normal(0.0, 1.0, size=T)
    return y, t, D

def dgp_sharp_decay(T, t0, L, beta, rng):
    t = np.arange(T)
    D_est = (t >= t0).astype(float)
    D_true = ((t >= t0) & (t < t0 + L)).astype(float)
    y = beta * D_true + rng.normal(0.0, 1.0, size=T)
    return y, t, D_est

def smooth_decay_intensity(date: np.ndarray, B: float, M: float, A: float = 0.0, K: float = 1.0, v: float = 0.5, Q: float = 0.01) -> np.ndarray:
    date = np.asarray(date, dtype=float)
    return A + (K - A) / (1.0 + Q * np.exp(-B * (date - M))) ** (1.0 / v)


def dgp_smooth_decay(T: int, t0: int, beta: float, B: float, M: float, rng: np.random.Generator,
                     A: float = 0.0, K: float = 1.0, v: float = 0.5, Q: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(T)
    D_est = (t >= t0).astype(float)

    date = (t - t0).astype(float)
    intensity = np.zeros(T, dtype=float)
    mask = t >= t0
    intensity[mask] = smooth_decay_intensity(date[mask], B=B, M=M, A=A, K=K, v=v, Q=Q)

    y = beta * intensity + rng.normal(0.0, 1.0, size=T)
    return y, t, D_est


def dgp_ar1(T, t0, alpha, beta, rng):
    t = np.arange(T)
    D = (t >= t0).astype(float)
    eps = rng.normal(0.0, 1.0, size=T)
    y = np.empty(T)
    y[0] = rng.normal(0.0, 1.0 / np.sqrt(1 - alpha**2))
    for i in range(1, T):
        y[i] = alpha * y[i-1] + beta * D[i] + eps[i]
    return y, t, D

def dgp_ar1_y0_zero(T: int, t0: int, alpha: float, beta: float, rng: np.random.Generator):
    """
    AR(1) outcome with y0 fixed at 0 (non-stationary initialization).
      y_t = alpha*y_{t-1} + beta*D_t + eps_t
      y_0 = 0
    """
    t = np.arange(T)
    D = (t >= t0).astype(float)
    eps = rng.normal(0.0, 1.0, size=T)

    y = np.empty(T, dtype=float)
    y[0] = 0.0
    for i in range(1, T):
        y[i] = alpha * y[i - 1] + beta * D[i] + eps[i]

    return y, t, D


def dgp_trending_errors(T, t0, beta, trend_slope, rng):
    t = np.arange(T)
    D = (t >= t0).astype(float)
    trend = trend_slope * (t - t.mean())
    y = beta * D + trend + rng.normal(0.0, 1.0, size=T)
    return y, t, D


######## Estimators
def est_global_poly_bic(y: np.ndarray, t: np.ndarray, D: np.ndarray, max_order: int = 9, min_order: int = 1) -> dict:
    t0 = t[D == 1].min()
    r = rescale_to_unit_interval(t - t0)

    best = {"bic": np.inf, "beta": np.nan, "order": None, "n": int(len(y))}
    for P in range(min_order, max_order + 1):
        Z = poly_terms(r, P)
        X = np.column_stack([np.ones(len(y)), D, Z])
        params, rss = ols_fit(y, X)
        bic = bic_from_rss(rss, len(y), X.shape[1])
        if bic < best["bic"]:
            best.update(bic=bic, beta=float(params[1]), order=P)
    return best


def est_separate_poly_bic(y: np.ndarray, t: np.ndarray, D: np.ndarray, orders=(1, 2, 3)) -> dict:
    t0 = t[D == 1].min()
    r = rescale_to_unit_interval(t - t0)
    pre = (1 - D)
    post = D

    best = {"bic": np.inf, "beta": np.nan, "order_pre": None, "order_post": None, "n": int(len(y))}
    for P0 in orders:
        for P1 in orders:
            Z0 = poly_terms(r, P0) * pre[:, None]
            Z1 = poly_terms(r, P1) * post[:, None]
            X = np.column_stack([np.ones(len(y)), D, Z0, Z1])
            params, rss = ols_fit(y, X)
            bic = bic_from_rss(rss, len(y), X.shape[1])
            if bic < best["bic"]:
                best.update(bic=bic, beta=float(params[1]), order_pre=P0, order_post=P1)
    return best



def est_local_linear_rdit(y: np.ndarray, t: np.ndarray, D: np.ndarray, bw: int = 60) -> dict:
 
    t0 = int(t[D == 1].min())
    r = (t - t0).astype(float)
    mask = np.abs(r) <= bw

    yy = y[mask]
    DD = D[mask]
    rr = r[mask]

    X = np.column_stack([DD, rr, DD * rr])
    X = _add_const(X)
    tau = _ols_beta(yy, X, beta_idx=1)
    return {"beta": tau, "bw": int(bw), "n": int(mask.sum())}

def est_prepost_monthly(y: np.ndarray, t: np.ndarray, D: np.ndarray, days_per_month: int = 30) -> dict:

    t0 = int(t[D == 1].min())
    month = (t // days_per_month).astype(int)

    # Month FE (drop first to avoid collinearity with constant)
    month_dum = pd.get_dummies(month, drop_first=True).to_numpy()

    X = np.column_stack([D, month_dum])
    X = _add_const(X)
    beta = _ols_beta(y, X, beta_idx=1)

    return {"beta": beta, "days_per_month": int(days_per_month), "n": int(len(y)), "t0": t0}


def est_global_poly_fixed(y: np.ndarray, t: np.ndarray, D: np.ndarray, order: int) -> dict:
    t0 = int(t[D == 1].min())
    r = rescale_to_unit_interval(t - t0)
    Z = poly_terms(r, order)
    X = np.column_stack([np.ones(len(y)), D, Z])
    params, _ = ols_fit(y, X)
    return {"beta": float(params[1]), "order": int(order), "n": int(len(y))}

def est_separate_poly_fixed(y: np.ndarray, t: np.ndarray, D: np.ndarray, order_pre: int, order_post: int) -> dict:
    t0 = int(t[D == 1].min())
    r = rescale_to_unit_interval(t - t0)
    pre = (1 - D)
    post = D

    Z0 = poly_terms(r, order_pre) * pre[:, None]
    Z1 = poly_terms(r, order_post) * post[:, None]
    X = np.column_stack([np.ones(len(y)), D, Z0, Z1])
    params, _ = ols_fit(y, X)
    return {
        "beta": float(params[1]),
        "order_pre": int(order_pre),
        "order_post": int(order_post),
        "n": int(len(y)),
    }


###### Monte carlo
def run_mc(
    *,
    dgp_name: str,
    dgp_func,
    dgp_kwargs: dict,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
    out_dir: str,
    # estimator settings
    max_order_global: int = 9,
    orders_sep=(1, 2, 3),
    bw_local: int = 60,
    days_per_month: int = 30,
    season_period: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs R replications:
      - generate y,t,D from dgp
      - compute all estimators
      - save draws and summary tables
    """
    ensure_dir(out_dir)

    rng_master = np.random.default_rng(seed)
    rows = []

    for r in range(R):
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))

        y, tt, D = dgp_func(T=T, t0=t0, beta=beta_true, rng=rng, **dgp_kwargs)

        # --- estimators ---
        g = est_global_poly_bic(y, tt, D, max_order=max_order_global, min_order=1)
        s = est_separate_poly_bic(y, tt, D, orders=orders_sep)
        ll = est_local_linear_rdit(y, tt, D, bw=bw_local)
        mm = est_prepost_monthly(y, tt, D, days_per_month=days_per_month)
        # fixed-order global polynomials for the whole grid
        fixed_globals = {
            P: est_global_poly_fixed(y, tt, D, order=P) for P in range(1, max_order_global + 1)
        }

        row = {
            "rep": r,
            "dgp": dgp_name,
            **{f"param_{k}": v for k, v in dgp_kwargs.items()},
            "beta_true": beta_true,
            "T": int(T),

            # BIC-selected global polynomial
            "beta_global_bic": g["beta"],
            "order_global_bic": g["order"],
        
            # BIC-selected separate polynomials
            "beta_sep_bic": s["beta"],
            "order_pre_bic": s["order_pre"],
            "order_post_bic": s["order_post"],
            
            "beta_local_linear": ll["beta"],
            "n_local_linear": ll["n"],

            "beta_prepost_monthly": mm["beta"],
        }

        # add all fixed-order global polynomial betas and their (fixed) order
        for P in range(1, max_order_global + 1):
            tag = f"P{P:02d}"
            row[f"beta_global_{tag}"] = fixed_globals[P]["beta"]
            row[f"order_global_{tag}"] = fixed_globals[P]["order"]

        rows.append(row)

    draws = pd.DataFrame(rows)

    # summary table (mean, sd, bias, rmse for each estimator)
    est_cols = [
        "beta_global_bic",
        "beta_sep_bic",
        "beta_local_linear",
        "beta_prepost_monthly",
    ] + [f"beta_global_P{P:02d}" for P in range(1, max_order_global + 1)]

    def _summ(df: pd.DataFrame) -> pd.DataFrame:
        out = []
        T_mean = float(df["T"].mean()) if "T" in df.columns else float("nan")
        nll_mean = float(df["n_local_linear"].mean()) if "n_local_linear" in df.columns else float("nan")


        for c in est_cols:
            x = df[c].to_numpy(dtype=float)
            mu = float(np.mean(x))
            sd = float(np.std(x, ddof=1))
            beta0 = float(df["beta_true"].iloc[0])
            bias = mu - beta0
            rmse = float(np.sqrt(np.mean((x - beta0) ** 2)))
            # mean sample size used by this estimator
            if c == "beta_local_linear":
                n_mean = nll_mean
            else:
                n_mean = T_mean
            out.append(
                {
                    "estimator": c,
                    "mean": mu,
                    "sd": sd,
                    "bias": bias,
                    "rmse": rmse,
                    "n_mean": n_mean,  
                    "R": len(df),
                }
            )

    
        return pd.DataFrame(out)

    # group summaries by DGP + parameter values
    group_cols = ["dgp"] + [c for c in draws.columns if c.startswith("param_")] + ["beta_true"]
    summary = draws.groupby(group_cols, dropna=False).apply(_summ).reset_index(drop=False)

    # save
    tag_parts = [dgp_name] + [f"{k}={v}" for k, v in dgp_kwargs.items()]
    tag = "__".join(tag_parts).replace(" ", "")
    draws_path = os.path.join(out_dir, f"draws__{tag}.csv")
    summ_path = os.path.join(out_dir, f"summary__{tag}.csv")

    draws.to_csv(draws_path, index=False)
    summary.to_csv(summ_path, index=False)

    return draws, summary


def mc_poly_means(
    *,
    dgp_name: str,
    dgp_func,
    dgp_kwargs: dict,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
    orders: range = range(1, 10),  # 1..9
) -> pd.DataFrame:
    rng_master = np.random.default_rng(seed)

    # Accumulators for means (GLOBAL ONLY)
    sum_global = {P: 0.0 for P in orders}

    for r in range(R):
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
        y, tt, D = dgp_func(T=T, t0=t0, beta=beta_true, rng=rng, **dgp_kwargs)

        # global P=1..9
        for P in orders:
            b = est_global_poly_fixed(y, tt, D, order=P)["beta"]
            sum_global[P] += b

    rows = []
    # global means
    for P in orders:
        rows.append({
            "dgp": dgp_name,
            **{f"param_{k}": v for k, v in dgp_kwargs.items()},
            "beta_true": beta_true,
            "estimator": "global_poly",
            "poly_spec": f"P{P:02d}",
            "order_global": P,
            "order_pre": np.nan,
            "order_post": np.nan,
            "mean_beta": sum_global[P] / R,
            "R": R,
        })

    return pd.DataFrame(rows)


############################
# Parallel helpers
############################


def _run_sharp_decay_one_L(
    L: int,
    *,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
) -> pd.DataFrame:
    df = mc_poly_means(
        dgp_name="sharp_decay",
        dgp_func=dgp_sharp_decay,
        dgp_kwargs={"L": int(L)},
        T=T,
        t0=t0,
        beta_true=beta_true,
        R=R,
        seed=seed + 1_000_000 + int(L),
    )
    out_dir = "mc_outputs/4_decay"
    ensure_dir(out_dir)
    df.to_csv(os.path.join(out_dir, f"means_sharp_decay_polygrid_L{L}.csv"), index=False)
    return df


def _run_smooth_decay_one_BM(
    B: float,
    M: int,
    *,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
    require_90pct: bool,
) -> pd.DataFrame | None:
    if require_90pct and (not valid_90pct_decay(T, t0, B, M)):
        return None

    _, summ = run_mc(
        dgp_name="smooth_decay",
        dgp_func=dgp_smooth_decay,
        dgp_kwargs={"B": B, "M": M},
        T=T,
        t0=t0,
        beta_true=beta_true,
        R=R,
        seed=seed + int(1e6 * (B + 1)) + int(M),
        out_dir=os.path.join("mc_outputs", "4_decay"),
    )

    out_dir = "mc_outputs/4_decay"
    ensure_dir(out_dir)
    summ.to_csv(
        os.path.join(out_dir, f"summary_smooth_decay_B{B}_M{M}.csv"),
        index=False,
    )
    return summ


###### Run specific studies
def run_sharp_decay_poly_grid(
    *,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
    L_grid: list[int],            
    n_jobs: int = 6,
):
    _ = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_sharp_decay_one_L)(
            L,
            T=T,
            t0=t0,
            beta_true=beta_true,
            R=R,
            seed=seed,
        )
        for L in L_grid
    )


def run_all_studies(
    *,
    out_dir: str = "mc_outputs",
    T: int = 500,
    t0: int = 250,
    beta_true: float = 1.0,
    R: int = 1000,
    seed: int = 123,
):
    ensure_dir(out_dir)

    # 1) Correctly specified: step
    print("Running MC: Correctly Specified DGP")
    run_mc(
        dgp_name="step",
        dgp_func=dgp_step,
        dgp_kwargs={},
        T=T, t0=t0, beta_true=beta_true, R=R, seed=seed,
        out_dir=os.path.join(out_dir, "1_step"),
    )
    # 2) AR(1) outcome dynamics with different alphas
    print("Running MC: AR(1) Outcome Dynamics")
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        run_mc(
            dgp_name="ar1",
            dgp_func=dgp_ar1,
            dgp_kwargs={"alpha": alpha},
            T=T, t0=t0, beta_true=beta_true, R=R, seed=seed + 20_000 + int(alpha * 1000),
            out_dir=os.path.join(out_dir, "2_ar1_alphas"),
        )
    


    # 3) One year effect
    print("Running MC: One-Year Decay")
    run_mc(
        dgp_name="sharp_decay",
        dgp_func=dgp_sharp_decay,
        dgp_kwargs={"L": 365},
        T=T, t0=t0, beta_true=beta_true, R=R, seed=seed + 30_000,
        out_dir=os.path.join(out_dir, "3_one_year_decay"),
    )


def valid_90pct_decay(T: int, t0: int, B: float, M: float, A=0.0, K=1.0, v=0.5, Q=0.01) -> bool:
    end_date = (T - 1 - t0)
    if end_date <= 0:
        return False
    end_val = smooth_decay_intensity(np.array([end_date]), B=B, M=M, A=A, K=K, v=v, Q=Q)[0]
    return end_val <= 0.10  # decayed by at least 90%


def run_smooth_decay_grid(
    *,
    T: int,
    t0: int,
    beta_true: float,
    R: int,
    seed: int,
    B_grid: list[float],
    M_grid: list[int],
    require_90pct: bool = True,
    n_jobs: int = 6,
):
    _ = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_smooth_decay_one_BM)(
            B,
            M,
            T=T,
            t0=t0,
            beta_true=beta_true,
            R=R,
            seed=seed,
            require_90pct=require_90pct,
        )
        for B in B_grid
        for M in M_grid
    )


if __name__ == "__main__":
    T = 8 * 365
    t0 = 4 * 365
    beta_true = -0.2
    R = 1000
    seed = 123
    out_dir="mc_outputs"

    run_all_studies(out_dir="mc_outputs", T=T, t0=t0, beta_true=beta_true, R=R, seed=seed)
  
    L_grid = list(range(0, 1500, 100))
    print("Running MC: Sharp Decay Poly Grid")
    run_sharp_decay_poly_grid(
        T=T,
        t0=t0,
        beta_true=beta_true,
        R=R,
        seed=seed,
        L_grid=L_grid,
        n_jobs=6,
    )

    B_grid = [-0.005, -0.0075, -0.010, -0.0125, -0.015]
    M_grid = list(range(0, 1001, 100))
    print("Running MC: Smooth Decay Grid")
    run_smooth_decay_grid(
        T=T,
        t0=t0,
        beta_true=beta_true,
        R=R,
        seed=seed,
        B_grid=B_grid,
        M_grid=M_grid,
        require_90pct=True,
        n_jobs=6,
    )

    print("Done!!!!")


