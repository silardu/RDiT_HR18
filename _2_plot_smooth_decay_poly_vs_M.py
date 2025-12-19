from __future__ import annotations

import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_smooth_summaries(root: str = "mc_outputs/4_decay") -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(root, "summary_smooth_decay_B*_M*.csv")))
    if not paths:
        raise FileNotFoundError(f"No smooth decay summary csvs found under {root}/")

    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)

    need = ["dgp", "estimator", "mean", "param_B", "param_M"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in smooth summaries: {miss}")

    df = df[df["dgp"] == "smooth_decay"].copy()
    df["param_B"] = df["param_B"].astype(float)
    df["param_M"] = df["param_M"].astype(int)

    df = (df.groupby(["param_B", "param_M", "estimator"], as_index=False)
            .agg(mean=("mean", "mean"))
            .sort_values(["param_B", "param_M", "estimator"])
            .reset_index(drop=True))
    return df


def plot_bic_vs_M(
    df: pd.DataFrame,
    estimator: str,
    outpath: str,
    title: str,
) -> None:
    ensure_dir(os.path.dirname(outpath))

    Bs = sorted(df["param_B"].unique())
    blues = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1"]
    colors = {B: blues[i % len(blues)] for i, B in enumerate(Bs)}

    subE = df[df["estimator"] == estimator].copy()
    if subE.empty:
        raise ValueError(f"Estimator '{estimator}' not found. Available: {sorted(df['estimator'].unique())}")

    fig, ax = plt.subplots(figsize=(9.5, 4.5))

    for B in Bs:
        sub = subE[subE["param_B"] == B].sort_values("param_M")
        if sub.empty:
            continue
        x = sub["param_M"].to_numpy()
        y = sub["mean"].to_numpy()
        ax.plot(x, y, lw=2.6, color=colors[B], alpha=0.95)
        ax.scatter(x, y, s=18, color=colors[B], alpha=0.35, edgecolor="none")

    ax.set_title(title)
    ax.set_xlabel(r"$M$")
    ax.set_ylabel(r"Mean estimate $\hat{\beta}$")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [plt.Line2D([0], [0], color=colors[B], lw=3) for B in Bs]
    labels = [rf"$B={B:g}$" for B in Bs]
    ax.legend(handles, labels, frameon=False, ncol=min(5, len(Bs)), loc="best")

    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load_smooth_summaries("mc_outputs/4_decay")

    plot_bic_vs_M(
        df,
        estimator="beta_global_bic",
        outpath="figures/decay/smooth_global_bic_vs_M.png",
        title=r"Smooth decay: $\hat{\beta}$ vs $M$ for each $B$ (global poly chosen by BIC)",
    )

    # optional: also do the separate-pre/post BIC one
    plot_bic_vs_M(
        df,
        estimator="beta_sep_bic",
        outpath="figures/decay/smooth_sep_bic_vs_M.png",
        title=r"Smooth decay: $\hat{\beta}$ vs $M$ for each $B$ (separate polynomials chosen by BIC)",
    )

    print("Saved: figures/decay/smooth_global_bic_vs_M.png")
    print("Saved: figures/decay/smooth_sep_bic_vs_M.png")
