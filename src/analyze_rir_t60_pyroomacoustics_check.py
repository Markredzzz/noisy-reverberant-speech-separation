#!/usr/bin/env python3
"""Double-check TER buckets with pyroomacoustics RT60 estimates.

This script intentionally uses the third-party implementation
``pyroomacoustics.experimental.rt60.measure_rt60`` instead of the local
transparent Schroeder-EDC implementation in ``analyze_rir_t60_sanity.py``.
It is meant as an independent sanity check, not as a replacement for the main
TER-based RIR bucketing rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import soundfile as sf
from pyroomacoustics.experimental.rt60 import measure_rt60


def list_wavs(root: Path) -> list[Path]:
    return sorted(root.rglob("*.wav"))


def read_mono_wav(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if sr != target_sr:
        raise ValueError(f"{path} has samplerate {sr}, expected {target_sr}")
    return x.mean(axis=1), sr


def tail_energy_ratio(x: np.ndarray, sr: int, t0_ms: float) -> float:
    n0 = int(round(sr * t0_ms / 1000.0))
    e = np.asarray(x, dtype=np.float64) ** 2
    total = float(e.sum())
    if total <= 1e-18:
        return float("nan")
    tail = float(e[n0:].sum()) if n0 < len(e) else 0.0
    return tail / (total + 1e-18)


def safe_measure_rt60(x: np.ndarray, sr: int, decay_db: float, energy_thres: float) -> float:
    try:
        y = np.nan_to_num(np.asarray(x, dtype=np.float64), copy=False)
        value = float(measure_rt60(y, fs=sr, decay_db=decay_db, energy_thres=energy_thres, plot=False))
        if value <= 0 or not np.isfinite(value):
            return float("nan")
        return value
    except Exception:
        return float("nan")


def analyze_bucket(
    bucket: str,
    wavs: Iterable[Path],
    sample_rate: int,
    ter_t0_ms: float,
    energy_thres: float,
) -> list[dict]:
    wavs = list(wavs)
    rows = []
    for i, path in enumerate(wavs, 1):
        x, sr = read_mono_wav(path, sample_rate)
        rows.append(
            {
                "bucket": bucket,
                "rir_path": str(path),
                "sample_rate": sr,
                "num_samples": int(len(x)),
                "duration_s": float(len(x) / sr),
                "ter": tail_energy_ratio(x, sr, ter_t0_ms),
                "rt60_pra_t30_s": safe_measure_rt60(x, sr, decay_db=30.0, energy_thres=energy_thres),
                "rt60_pra_t20_s": safe_measure_rt60(x, sr, decay_db=20.0, energy_thres=energy_thres),
                "rt60_pra_t10_s": safe_measure_rt60(x, sr, decay_db=10.0, energy_thres=energy_thres),
            }
        )
        if i % 250 == 0 or i == len(wavs):
            print(f"[{bucket}] {i}/{len(wavs)} processed")
    return rows


def summarize(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for bucket, g in df.groupby("bucket", sort=True):
        valid = g[np.isfinite(g[metric])]
        rows.append(
            {
                "bucket": bucket,
                "metric": metric,
                "n_total": int(len(g)),
                "n_valid": int(len(valid)),
                "ter_mean": float(valid["ter"].mean()),
                "ter_median": float(valid["ter"].median()),
                "rt60_mean_s": float(valid[metric].mean()),
                "rt60_std_s": float(valid[metric].std(ddof=1)),
                "rt60_median_s": float(valid[metric].median()),
                "rt60_q1_s": float(valid[metric].quantile(0.25)),
                "rt60_q3_s": float(valid[metric].quantile(0.75)),
                "rt60_min_s": float(valid[metric].min()),
                "rt60_max_s": float(valid[metric].max()),
            }
        )
    return pd.DataFrame(rows)


def run_tests(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    mild = df[(df["bucket"] == "mild") & np.isfinite(df[metric])][metric].to_numpy()
    severe = df[(df["bucket"] == "severe") & np.isfinite(df[metric])][metric].to_numpy()
    rows = []
    try:
        from scipy import stats

        mw = stats.mannwhitneyu(severe, mild, alternative="greater")
        ks = stats.ks_2samp(severe, mild, alternative="two-sided", mode="auto")
        rows.append({"metric": metric, "test": "Mann-Whitney U (severe > mild)", "statistic": float(mw.statistic), "p_value": float(mw.pvalue)})
        rows.append({"metric": metric, "test": "Kolmogorov-Smirnov two-sample", "statistic": float(ks.statistic), "p_value": float(ks.pvalue)})
    except Exception as exc:
        rows.append({"metric": metric, "test": "scipy tests unavailable", "statistic": float("nan"), "p_value": float("nan"), "note": str(exc)})

    if len(mild) and len(severe):
        combined = pd.DataFrame(
            {
                metric: np.concatenate([mild, severe]),
                "bucket": ["mild"] * len(mild) + ["severe"] * len(severe),
            }
        )
        ranks = combined[metric].rank(method="average").to_numpy()
        rank_severe = ranks[combined["bucket"].to_numpy() == "severe"].sum()
        u_severe = rank_severe - len(severe) * (len(severe) + 1) / 2.0
        cles = u_severe / (len(mild) * len(severe))
        rows.append({"metric": metric, "test": "Common-language effect size P(severe > mild)", "statistic": float(cles), "p_value": float("nan")})
    return pd.DataFrame(rows)


def plot_scatter(df: pd.DataFrame, metric: str, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = {"mild": "#4C78A8", "severe": "#E45756"}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for bucket in ["mild", "severe"]:
        g = df[(df["bucket"] == bucket) & np.isfinite(df[metric])]
        ax.scatter(
            g[metric],
            g["ter"],
            s=12,
            alpha=0.45,
            linewidths=0,
            color=colors[bucket],
            label=f"{bucket} (n={len(g)})",
        )
    ax.set_xlabel(f"pyroomacoustics RT60 estimate ({metric}, s)")
    ax.set_ylabel("Tail energy ratio (TER)")
    ax.set_title("TER buckets versus pyroomacoustics RT60 estimates")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                vals.append("nan" if not np.isfinite(val) else f"{float(val):.6g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown(
    out_md: Path,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    per_rir_csv: Path,
    scatter_png: Path,
) -> None:
    lines = [
        "# pyroomacoustics RT60 Double Check",
        "",
        "This analysis uses `pyroomacoustics.experimental.rt60.measure_rt60` on the same TER mild/severe RIR buckets.",
        "",
        "## Inputs",
        "",
        f"- Mild RIR dir: `{args.mild_dir}`",
        f"- Severe RIR dir: `{args.severe_dir}`",
        f"- Sample rate: `{args.sample_rate}` Hz",
        f"- TER early/late boundary: `{args.ter_t0_ms}` ms",
        f"- pyroomacoustics `energy_thres`: `{args.energy_thres}`",
        "- Main reported metric: `rt60_pra_t30_s`, computed with `decay_db=30` and extrapolated by pyroomacoustics.",
        "",
        "## Bucket Summary",
        "",
        md_table(summary),
        "",
        "## Statistical Tests",
        "",
        md_table(tests),
        "",
        "## Interpretation",
        "",
        "- This is an independent library-based check of the same RIR buckets.",
        "- TER and RT60 are not expected to be identical: TER measures late-energy proportion after 50 ms, while RT60 estimates decay time.",
        "",
        "## Outputs",
        "",
        f"- Per-RIR CSV: `{per_rir_csv}`",
        f"- Scatter plot: `{scatter_png}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mild_dir", default="data/RIR_bucket2_small/mild")
    ap.add_argument("--severe_dir", default="data/RIR_bucket2_small/severe")
    ap.add_argument("--out_dir", default="outputs/analysis/rir_t60_pyroomacoustics_check")
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--ter_t0_ms", type=float, default=50.0)
    ap.add_argument("--energy_thres", type=float, default=1.0)
    ap.add_argument("--max_per_bucket", type=int, default=0, help="Debug limit; 0 means use all RIRs.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mild_wavs = list_wavs(Path(args.mild_dir))
    severe_wavs = list_wavs(Path(args.severe_dir))
    if args.max_per_bucket > 0:
        mild_wavs = mild_wavs[: args.max_per_bucket]
        severe_wavs = severe_wavs[: args.max_per_bucket]
    if not mild_wavs:
        raise SystemExit(f"No .wav files found in {args.mild_dir}")
    if not severe_wavs:
        raise SystemExit(f"No .wav files found in {args.severe_dir}")

    print(f"[info] mild wavs={len(mild_wavs)} severe wavs={len(severe_wavs)}")
    rows = []
    rows.extend(analyze_bucket("mild", mild_wavs, args.sample_rate, args.ter_t0_ms, args.energy_thres))
    rows.extend(analyze_bucket("severe", severe_wavs, args.sample_rate, args.ter_t0_ms, args.energy_thres))
    df = pd.DataFrame(rows)

    metric = "rt60_pra_t30_s"
    summary = summarize(df, metric)
    tests = run_tests(df, metric)

    per_rir_csv = out_dir / "rir_t60_pyroomacoustics_per_rir.csv"
    summary_csv = out_dir / "rir_t60_pyroomacoustics_bucket_summary.csv"
    tests_csv = out_dir / "rir_t60_pyroomacoustics_stat_tests.csv"
    scatter_png = out_dir / "rir_t60_pyroomacoustics_vs_ter_scatter.png"
    summary_md = out_dir / "rir_t60_pyroomacoustics_summary.md"

    df.to_csv(per_rir_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    tests.to_csv(tests_csv, index=False)
    plot_scatter(df, metric, scatter_png)
    write_markdown(summary_md, args, summary, tests, per_rir_csv, scatter_png)

    print(f"[write] {per_rir_csv}")
    print(f"[write] {summary_csv}")
    print(f"[write] {tests_csv}")
    print(f"[write] {scatter_png}")
    print(f"[write] {summary_md}")
    print("")
    print(summary.to_string(index=False))
    print("")
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
