from __future__ import annotations

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_sharp_polygrid(root: str = "mc_outputs/4_decay") -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(root, "means_sharp_decay_polygrid_L*.csv")))
    if not paths:
        raise FileNotFoundError(f"No means_sharp_decay_polygrid_L*.csv found under {root}/")

    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)

    # standardize column names from your generator
    if "param_L" not in df.columns:
        raise ValueError("Expected column param_L in sharp polygrid means files.")
    if "order_global" not in df.columns:
        raise ValueError("Expected column order_global in sharp polygrid means files.")
    if "mean_beta" not in df.columns:
        raise ValueError("Expected column mean_beta in sharp polygrid means files.")

    # in case of reruns/duplicates
    df = (
        df.groupby(["param_L", "order_global"], as_index=False)
          .agg(mean_beta=("mean_beta", "mean"),
               beta_true=("beta_true", "first"))
          .sort_values(["order_global", "param_L"])
          .reset_index(drop=True)
    )
    return df


def plot_sharp_polygrid_3x3(
    df: pd.DataFrame,
    outpath: str = "figures/decay/sharp_polygrid_3x3.png",
) -> None:
    ensure_dir(os.path.dirname(outpath))

    # blue-ish palette for the single line per panel
    line_c = "#1f77b4"
    pts_c = "#9ecae1"
    cutoff_c = "#4d4d4d"

    beta_true = float(df["beta_true"].dropna().iloc[0]) if "beta_true" in df.columns else None
    orders = list(range(1, 10))

    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey=True)
    axes = axes.ravel()

    for i, P in enumerate(orders):
        ax = axes[i]
        sub = df[df["order_global"] == P].sort_values("param_L")

        x = sub["param_L"].to_numpy(dtype=float)
        y = sub["mean_beta"].to_numpy(dtype=float)

        ax.plot(x, y, lw=2.6, color=line_c, zorder=2)
        ax.scatter(x, y, s=18, color=pts_c, edgecolor="none", alpha=0.85, zorder=3)

        # optional reference (can comment out if you dislike)
        if beta_true is not None and np.isfinite(beta_true):
            ax.axhline(beta_true, lw=1.2, color=cutoff_c, alpha=0.7, linestyle="--", zorder=1)

        ax.set_title(rf"$P={P}$", fontsize=11)
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # labels
    for ax in axes[6:]:
        ax.set_xlabel("Decay length $L$ (days)")
    for ax in axes[::3]:
        ax.set_ylabel(r"Mean estimate $\hat{\beta}$")

    fig.suptitle(r"Sharp decay: $\hat{\beta}$ vs $L$ by global polynomial order", y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load_sharp_polygrid("mc_outputs/4_decay")
    plot_sharp_polygrid_3x3(df, outpath="figures/decay/sharp_polygrid_3x3.png")
    print("Saved: figures/decay/sharp_polygrid_3x3.png")
