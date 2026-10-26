#!/usr/bin/env python3
"""Estimate RT60/T60 for TER mild/severe RIR buckets.

This script is a sanity check for the thesis RIR bucketing rule.  The existing
bucket labels are TER-based; this script estimates a standard reverberation-time
quantity from the same RIRs using Schroeder energy decay curves and compares
the TER-mild and TER-severe buckets.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import soundfile as sf


@dataclass
class Rt60Estimate:
    rt60_s: float
    method: str
    slope_db_per_s: float
    intercept_db: float
    fit_start_db: float
    fit_end_db: float
    fit_points: int
    peak_sample: int


def list_wavs(root: Path) -> list[Path]:
    return sorted(root.rglob("*.wav"))


def read_mono_wav(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if sr != target_sr:
        raise ValueError(f"{path} has samplerate {sr}, expected {target_sr}")
    x = x.mean(axis=1)
    return x, sr


def tail_energy_ratio(x: np.ndarray, sr: int, t0_ms: float) -> float:
    n0 = int(round(sr * t0_ms / 1000.0))
    e = np.asarray(x, dtype=np.float64) ** 2
    total = float(e.sum())
    if total <= 1e-18:
        return float("nan")
    tail = float(e[n0:].sum()) if n0 < len(e) else 0.0
    return tail / (total + 1e-18)


def schroeder_rt60(
    x: np.ndarray,
    sr: int,
    min_fit_points: int = 20,
) -> Rt60Estimate:
    """Estimate RT60 by fitting the Schroeder EDC decay.

    The preferred range is T30 (-5 to -35 dB). If the RIR does not decay far
    enough, the estimator falls back to T20 (-5 to -25 dB), then T10 (-5 to
    -15 dB). Returned rt60_s is always extrapolated to a 60 dB decay.
    """

    if len(x) == 0 or not np.isfinite(x).any():
        return Rt60Estimate(float("nan"), "invalid", float("nan"), float("nan"), float("nan"), float("nan"), 0, -1)

    x = np.nan_to_num(np.asarray(x, dtype=np.float64), copy=False)
    peak = int(np.argmax(np.abs(x)))
    h = x[peak:]
    if h.size < min_fit_points:
        return Rt60Estimate(float("nan"), "too_short", float("nan"), float("nan"), float("nan"), float("nan"), 0, peak)

    energy = h * h
    edc = np.cumsum(energy[::-1])[::-1]
    if edc[0] <= 1e-18:
        return Rt60Estimate(float("nan"), "zero_energy", float("nan"), float("nan"), float("nan"), float("nan"), 0, peak)

    edc_db = 10.0 * np.log10(np.maximum(edc / edc[0], 1e-300))
    t = np.arange(edc_db.size, dtype=np.float64) / float(sr)

    ranges = [
        ("T30", -5.0, -35.0),
        ("T20", -5.0, -25.0),
        ("T10", -5.0, -15.0),
    ]
    for method, start_db, end_db in ranges:
        mask = (edc_db <= start_db) & (edc_db >= end_db)
        n = int(mask.sum())
        if n < min_fit_points:
            continue
        slope, intercept = np.polyfit(t[mask], edc_db[mask], 1)
        if not np.isfinite(slope) or slope >= 0:
            continue
        rt60 = -60.0 / float(slope)
        return Rt60Estimate(
            rt60_s=float(rt60),
            method=method,
            slope_db_per_s=float(slope),
            intercept_db=float(intercept),
            fit_start_db=start_db,
            fit_end_db=end_db,
            fit_points=n,
            peak_sample=peak,
        )

    return Rt60Estimate(float("nan"), "insufficient_decay", float("nan"), float("nan"), float("nan"), float("nan"), 0, peak)


def summarize_bucket(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bucket, g in df.groupby("bucket", sort=True):
        valid = g[np.isfinite(g["rt60_s"])]
        rows.append(
            {
                "bucket": bucket,
                "n_total": int(len(g)),
                "n_valid": int(len(valid)),
                "ter_mean": float(valid["ter"].mean()),
                "ter_median": float(valid["ter"].median()),
                "rt60_mean_s": float(valid["rt60_s"].mean()),
                "rt60_median_s": float(valid["rt60_s"].median()),
                "rt60_q1_s": float(valid["rt60_s"].quantile(0.25)),
                "rt60_q3_s": float(valid["rt60_s"].quantile(0.75)),
                "rt60_min_s": float(valid["rt60_s"].min()),
                "rt60_max_s": float(valid["rt60_s"].max()),
                "t30_count": int((valid["rt60_method"] == "T30").sum()),
                "t20_count": int((valid["rt60_method"] == "T20").sum()),
                "t10_count": int((valid["rt60_method"] == "T10").sum()),
            }
        )
    return pd.DataFrame(rows)


def run_tests(df: pd.DataFrame) -> pd.DataFrame:
    mild = df[(df["bucket"] == "mild") & np.isfinite(df["rt60_s"])]["rt60_s"].to_numpy()
    severe = df[(df["bucket"] == "severe") & np.isfinite(df["rt60_s"])]["rt60_s"].to_numpy()
    rows = []

    try:
        from scipy import stats

        mw = stats.mannwhitneyu(severe, mild, alternative="greater")
        ks = stats.ks_2samp(severe, mild, alternative="two-sided", mode="auto")
        rows.append({"test": "Mann-Whitney U (severe > mild)", "statistic": float(mw.statistic), "p_value": float(mw.pvalue)})
        rows.append({"test": "Kolmogorov-Smirnov two-sample", "statistic": float(ks.statistic), "p_value": float(ks.pvalue)})
    except Exception as exc:  # pragma: no cover - depends on optional scipy
        rows.append({"test": "scipy tests unavailable", "statistic": float("nan"), "p_value": float("nan"), "note": str(exc)})

    # Common-language effect size: probability that a severe RIR has larger
    # estimated RT60 than a mild RIR. Use ranks to avoid O(n^2) memory.
    try:
        combined = pd.DataFrame(
            {
                "rt60_s": np.concatenate([mild, severe]),
                "bucket": ["mild"] * len(mild) + ["severe"] * len(severe),
            }
        )
        ranks = combined["rt60_s"].rank(method="average").to_numpy()
        rank_severe = ranks[combined["bucket"].to_numpy() == "severe"].sum()
        u_severe = rank_severe - len(severe) * (len(severe) + 1) / 2.0
        cles = u_severe / (len(mild) * len(severe))
        rows.append({"test": "Common-language effect size P(severe > mild)", "statistic": float(cles), "p_value": float("nan")})
    except Exception as exc:
        rows.append({"test": "Common-language effect size failed", "statistic": float("nan"), "p_value": float("nan"), "note": str(exc)})

    return pd.DataFrame(rows)


def plot_scatter(df: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    colors = {"mild": "#4C78A8", "severe": "#E45756"}
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for bucket in ["mild", "severe"]:
        g = df[(df["bucket"] == bucket) & np.isfinite(df["rt60_s"])]
        ax.scatter(
            g["rt60_s"],
            g["ter"],
            s=12,
            alpha=0.45,
            linewidths=0,
            color=colors[bucket],
            label=f"{bucket} (n={len(g)})",
        )
    ax.set_xlabel("Estimated RT60 / T60 (s)")
    ax.set_ylabel("Tail energy ratio (TER)")
    ax.set_title("TER buckets versus Schroeder EDC RT60 estimates")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def write_markdown(
    out_md: Path,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    per_rir_csv: Path,
    scatter_png: Path,
) -> None:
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

    lines = [
        "# RIR T60 / RT60 Sanity Check",
        "",
        "This analysis keeps the thesis TER mild/severe buckets fixed and estimates RT60/T60 from the same RIRs using a Schroeder energy decay curve.",
        "",
        "## Inputs",
        "",
        f"- Mild RIR dir: `{args.mild_dir}`",
        f"- Severe RIR dir: `{args.severe_dir}`",
        f"- Sample rate: `{args.sample_rate}` Hz",
        f"- TER early/late boundary: `{args.ter_t0_ms}` ms",
        "- RT60 estimator: direct-peak aligned Schroeder EDC; preferred T30 (-5 to -35 dB), fallback T20 then T10.",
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
        "- If severe RT60 is higher than mild RT60, the TER split is directionally consistent with a standard reverberation-time measure.",
        "- If distributions overlap, this does not invalidate TER; it means TER and RT60 capture different acoustic aspects. TER is a late-energy proxy, while RT60 is a decay-time estimate.",
        "",
        "## Outputs",
        "",
        f"- Per-RIR CSV: `{per_rir_csv}`",
        f"- Scatter plot: `{scatter_png}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_bucket(bucket: str, wavs: Iterable[Path], sample_rate: int, ter_t0_ms: float) -> list[dict]:
    rows = []
    wavs = list(wavs)
    for i, path in enumerate(wavs, 1):
        x, sr = read_mono_wav(path, sample_rate)
        ter = tail_energy_ratio(x, sr, ter_t0_ms)
        rt = schroeder_rt60(x, sr)
        rows.append(
            {
                "bucket": bucket,
                "rir_path": str(path),
                "sample_rate": sr,
                "num_samples": int(len(x)),
                "duration_s": float(len(x) / sr),
                "ter": float(ter),
                "rt60_s": rt.rt60_s,
                "rt60_method": rt.method,
                "slope_db_per_s": rt.slope_db_per_s,
                "intercept_db": rt.intercept_db,
                "fit_start_db": rt.fit_start_db,
                "fit_end_db": rt.fit_end_db,
                "fit_points": rt.fit_points,
                "peak_sample": rt.peak_sample,
            }
        )
        if i % 250 == 0 or i == len(wavs):
            print(f"[{bucket}] {i}/{len(wavs)} processed")
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mild_dir", default="data/RIR_bucket2_small/mild")
    ap.add_argument("--severe_dir", default="data/RIR_bucket2_small/severe")
    ap.add_argument("--out_dir", default="outputs/analysis/rir_t60_sanity")
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--ter_t0_ms", type=float, default=50.0)
    ap.add_argument("--max_per_bucket", type=int, default=0, help="Debug limit; 0 means use all RIRs.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    mild_dir = Path(args.mild_dir)
    severe_dir = Path(args.severe_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mild_wavs = list_wavs(mild_dir)
    severe_wavs = list_wavs(severe_dir)
    if args.max_per_bucket > 0:
        mild_wavs = mild_wavs[: args.max_per_bucket]
        severe_wavs = severe_wavs[: args.max_per_bucket]
    if not mild_wavs:
        raise SystemExit(f"No .wav files found in {mild_dir}")
    if not severe_wavs:
        raise SystemExit(f"No .wav files found in {severe_dir}")

    print(f"[info] mild wavs={len(mild_wavs)} severe wavs={len(severe_wavs)}")
    rows = []
    rows.extend(analyze_bucket("mild", mild_wavs, args.sample_rate, args.ter_t0_ms))
    rows.extend(analyze_bucket("severe", severe_wavs, args.sample_rate, args.ter_t0_ms))

    df = pd.DataFrame(rows)
    summary = summarize_bucket(df)
    tests = run_tests(df)

    per_rir_csv = out_dir / "rir_t60_per_rir.csv"
    summary_csv = out_dir / "rir_t60_bucket_summary.csv"
    tests_csv = out_dir / "rir_t60_stat_tests.csv"
    scatter_png = out_dir / "rir_t60_vs_ter_scatter.png"
    summary_md = out_dir / "rir_t60_sanity_summary.md"

    df.to_csv(per_rir_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    tests.to_csv(tests_csv, index=False)
    plot_scatter(df, scatter_png)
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
