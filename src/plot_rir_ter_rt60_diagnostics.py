#!/usr/bin/env python3
"""Create clearer diagnostic plots for TER and RT60 bucket comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _prep_df(csv_path: Path, rt60_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if rt60_col not in df.columns:
        raise ValueError(f"{csv_path} does not contain column {rt60_col}")
    df = df.rename(columns={rt60_col: "rt60_s"})
    df = df[df["bucket"].isin(["mild", "severe"])].copy()
    df["bucket"] = pd.Categorical(df["bucket"], categories=["mild", "severe"], ordered=True)
    df = df[np.isfinite(df["ter"]) & np.isfinite(df["rt60_s"])].copy()
    return df


def _colors() -> dict[str, str]:
    return {"mild": "#4C78A8", "severe": "#E45756"}


def plot_marginal_hist(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    for bucket in ["mild", "severe"]:
        g = df[df["bucket"] == bucket]
        axes[0].hist(g["ter"], bins=45, alpha=0.62, color=colors[bucket], label=f"{bucket} (n={len(g)})")
    axes[0].set_xlabel("Tail energy ratio (TER)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("TER distribution")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    bins = np.linspace(0, np.nanpercentile(df["rt60_s"], 99.5), 50)
    for bucket in ["mild", "severe"]:
        g = df[df["bucket"] == bucket]
        axes[1].hist(g["rt60_s"], bins=bins, alpha=0.62, color=colors[bucket], label=f"{bucket} (n={len(g)})")
    axes[1].set_xlabel("Estimated RT60 / T60 (s)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("RT60 distribution")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    fig.suptitle("TER is well separated; RT60 is partially overlapping", y=1.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_box_ecdf(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    data = [df[df["bucket"] == b]["rt60_s"].to_numpy() for b in ["mild", "severe"]]
    bp = axes[0].boxplot(data, tick_labels=["mild", "severe"], patch_artist=True, showfliers=True)
    for patch, bucket in zip(bp["boxes"], ["mild", "severe"]):
        patch.set_facecolor(colors[bucket])
        patch.set_alpha(0.55)
    axes[0].set_ylabel("Estimated RT60 / T60 (s)")
    axes[0].set_title("RT60 boxplot")
    axes[0].grid(axis="y", alpha=0.25)

    for bucket in ["mild", "severe"]:
        vals = np.sort(df[df["bucket"] == bucket]["rt60_s"].to_numpy())
        y = np.arange(1, len(vals) + 1) / len(vals)
        axes[1].plot(vals, y, color=colors[bucket], label=bucket, linewidth=2)
    axes[1].set_xlabel("Estimated RT60 / T60 (s)")
    axes[1].set_ylabel("Cumulative probability")
    axes[1].set_title("RT60 empirical CDF")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.suptitle("RT60 median shifts slightly, but the two buckets overlap", y=1.02)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_joint_with_marginals(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = _colors()
    fig = plt.figure(figsize=(8, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1.1), height_ratios=(1.1, 4), hspace=0.05, wspace=0.05)
    ax_histx = fig.add_subplot(gs[0, 0])
    ax_scatter = fig.add_subplot(gs[1, 0], sharex=ax_histx)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_scatter)

    for bucket in ["mild", "severe"]:
        g = df[df["bucket"] == bucket]
        ax_scatter.scatter(g["rt60_s"], g["ter"], s=10, alpha=0.35, linewidths=0, color=colors[bucket], label=bucket)
        ax_histx.hist(g["rt60_s"], bins=50, alpha=0.55, color=colors[bucket])
        ax_histy.hist(g["ter"], bins=50, orientation="horizontal", alpha=0.55, color=colors[bucket])

    ax_scatter.set_xlabel("Estimated RT60 / T60 (s)")
    ax_scatter.set_ylabel("Tail energy ratio (TER)")
    ax_scatter.grid(alpha=0.22)
    ax_scatter.legend(frameon=False, loc="upper right")

    ax_histx.set_ylabel("Count")
    ax_histy.set_xlabel("Count")
    ax_histx.tick_params(labelbottom=False)
    ax_histy.tick_params(labelleft=False)
    ax_histx.grid(axis="y", alpha=0.2)
    ax_histy.grid(axis="x", alpha=0.2)
    fig.suptitle("Joint view: TER separation with RT60 overlap")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_binned_rt60_ter(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = _colors()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for bucket in ["mild", "severe"]:
        g = df[df["bucket"] == bucket].sort_values("rt60_s")
        # Quantile bins are more readable than raw scatter for dense point clouds.
        q = pd.qcut(g["rt60_s"], q=12, duplicates="drop")
        b = g.groupby(q, observed=True).agg(
            rt60_mid=("rt60_s", "median"),
            ter_median=("ter", "median"),
            ter_q1=("ter", lambda x: float(np.quantile(x, 0.25))),
            ter_q3=("ter", lambda x: float(np.quantile(x, 0.75))),
        )
        yerr = np.vstack([b["ter_median"] - b["ter_q1"], b["ter_q3"] - b["ter_median"]])
        ax.errorbar(
            b["rt60_mid"],
            b["ter_median"],
            yerr=yerr,
            marker="o",
            capsize=3,
            linewidth=1.6,
            color=colors[bucket],
            label=bucket,
        )
    ax.set_xlabel("RT60 quantile-bin median (s)")
    ax.set_ylabel("TER median with IQR")
    ax.set_title("Binned TER versus RT60 trend")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--csv",
        default="outputs/analysis/rir_t60_pyroomacoustics_check/rir_t60_pyroomacoustics_per_rir.csv",
        help="Per-RIR CSV from the T60 analysis.",
    )
    ap.add_argument("--rt60_col", default="rt60_pra_t30_s")
    ap.add_argument("--out_dir", default="outputs/analysis/rir_t60_visual_diagnostics")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    df = _prep_df(Path(args.csv), args.rt60_col)

    plot_marginal_hist(df, out_dir / "rir_ter_rt60_marginal_hist.png")
    plot_box_ecdf(df, out_dir / "rir_rt60_box_ecdf.png")
    plot_joint_with_marginals(df, out_dir / "rir_rt60_ter_joint_marginals.png")
    plot_binned_rt60_ter(df, out_dir / "rir_rt60_ter_binned_trend.png")

    print(f"[write] {out_dir / 'rir_ter_rt60_marginal_hist.png'}")
    print(f"[write] {out_dir / 'rir_rt60_box_ecdf.png'}")
    print(f"[write] {out_dir / 'rir_rt60_ter_joint_marginals.png'}")
    print(f"[write] {out_dir / 'rir_rt60_ter_binned_trend.png'}")


if __name__ == "__main__":
    main()
