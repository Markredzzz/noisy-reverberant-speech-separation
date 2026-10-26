#!/usr/bin/env python3
"""Sanity-check RIR mild/severe buckets with tail energy ratio.

This script recomputes TER for the sampled mild/severe RIR directories and can
also summarize the full bucket score CSV produced by ``make_rir_buckets.py``.
It does not touch model checkpoints or run separation inference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.make_rir_buckets import tail_energy_ratio_stream


DEFAULT_MILD_DIR = "data/RIR_bucket2_small/mild"
DEFAULT_SEVERE_DIR = "data/RIR_bucket2_small/severe"
DEFAULT_SCORE_CSV = "outputs/rir/rir_bucket2_scores.csv"
DEFAULT_OUT_DIR = "outputs/analysis/rir_ter_sanity"


def list_wavs(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"missing RIR directory: {root}")
    return sorted(root.rglob("*.wav"))


def maybe_limited(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0:
        return paths
    return paths[:limit]


def compute_dir_scores(bucket: str, root: Path, t0_ms: float, target_sr: int, limit: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for wav_path in maybe_limited(list_wavs(root), limit):
        score = tail_energy_ratio_stream(wav_path, t0_ms=t0_ms, target_sr=target_sr)
        rows.append(
            {
                "source": "sampled_dir",
                "bucket": bucket,
                "rir_path": str(wav_path),
                "resolved_path": str(wav_path.resolve()),
                "score_tail_ratio": score,
                "status": "ok" if score is not None else f"skipped_sr_not_{target_sr}",
            }
        )
    return pd.DataFrame(rows)


def q(series: pd.Series, quantile: float) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return float("nan")
    return float(clean.quantile(quantile))


def summarize_scores(df: pd.DataFrame, source: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    ok_df = df[pd.to_numeric(df["score_tail_ratio"], errors="coerce").notna()].copy()
    for bucket, group in ok_df.groupby("bucket", sort=True):
        scores = pd.to_numeric(group["score_tail_ratio"], errors="coerce").dropna()
        rows.append(
            {
                "source": source,
                "bucket": bucket,
                "n": int(len(scores)),
                "mean": float(scores.mean()),
                "median": float(scores.median()),
                "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "min": float(scores.min()),
                "p05": q(scores, 0.05),
                "p25": q(scores, 0.25),
                "p75": q(scores, 0.75),
                "p95": q(scores, 0.95),
                "max": float(scores.max()),
            }
        )
    return pd.DataFrame(rows)


def separation_check(summary: pd.DataFrame, source: str) -> dict[str, object]:
    src = summary[summary["source"] == source]
    mild = src[src["bucket"] == "mild"]
    severe = src[src["bucket"] == "severe"]
    if mild.empty or severe.empty:
        return {
            "source": source,
            "mild_max": float("nan"),
            "severe_min": float("nan"),
            "separation_gap": float("nan"),
            "has_overlap": True,
        }

    mild_max = float(mild["max"].iloc[0])
    severe_min = float(severe["min"].iloc[0])
    return {
        "source": source,
        "mild_max": mild_max,
        "severe_min": severe_min,
        "separation_gap": severe_min - mild_max,
        "has_overlap": severe_min <= mild_max,
    }


def load_score_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"rir_path", "score_tail_ratio", "bucket"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = df[["bucket", "rir_path", "score_tail_ratio"]].copy()
    out["source"] = "full_score_csv"
    out["resolved_path"] = ""
    out["status"] = "ok"
    return out[["source", "bucket", "rir_path", "resolved_path", "score_tail_ratio", "status"]]


def save_figures(per_file: pd.DataFrame, out_dir: Path) -> str:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return f"matplotlib unavailable: {exc}"

    ok = per_file[
        (per_file["source"] == "sampled_dir")
        & pd.to_numeric(per_file["score_tail_ratio"], errors="coerce").notna()
    ].copy()
    if ok.empty:
        return "no sampled TER scores available"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for bucket, color in (("mild", "#1f77b4"), ("severe", "#d62728")):
        scores = ok[ok["bucket"] == bucket]["score_tail_ratio"].astype(float)
        if scores.empty:
            continue
        axes[0].hist(scores, bins=40, alpha=0.65, label=bucket, color=color)
        axes[1].hist(np.log10(np.clip(scores, 1e-12, None)), bins=40, alpha=0.65, label=bucket, color=color)

    axes[0].set_xlabel("Tail energy ratio")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Sampled RIR TER")
    axes[0].legend()
    axes[1].set_xlabel("log10 tail energy ratio")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Sampled RIR TER (log scale)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rir_ter_hist.png", dpi=180)
    fig.savefig(out_dir / "rir_ter_hist.pdf")
    plt.close(fig)
    return ""


def fmt(value: object, digits: int = 6) -> str:
    try:
        val = float(value)
    except Exception:
        return ""
    if not np.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def write_markdown(
    summary: pd.DataFrame,
    checks: pd.DataFrame,
    out_path: Path,
    *,
    mild_dir: Path,
    severe_dir: Path,
    score_csv: Path,
    figure_note: str,
) -> None:
    rows = [
        "# RIR TER Bucket Sanity Check",
        "",
        f"- Mild directory: `{mild_dir}`",
        f"- Severe directory: `{severe_dir}`",
        f"- Full score CSV: `{score_csv}`",
        "",
        "## Summary",
        "",
        "| Source | Bucket | n | Mean | Median | Min | Max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in summary.iterrows():
        rows.append(
            "| {source} | {bucket} | {n} | {mean} | {median} | {minv} | {maxv} |".format(
                source=row["source"],
                bucket=row["bucket"],
                n=int(row["n"]),
                mean=fmt(row["mean"]),
                median=fmt(row["median"]),
                minv=fmt(row["min"]),
                maxv=fmt(row["max"]),
            )
        )

    rows.extend(["", "## Separation Check", "", "| Source | Mild Max | Severe Min | Gap | Overlap? |", "|---|---:|---:|---:|---|"])
    for _, row in checks.iterrows():
        rows.append(
            "| {source} | {mild_max} | {severe_min} | {gap} | {overlap} |".format(
                source=row["source"],
                mild_max=fmt(row["mild_max"]),
                severe_min=fmt(row["severe_min"]),
                gap=fmt(row["separation_gap"]),
                overlap="yes" if bool(row["has_overlap"]) else "no",
            )
        )

    rows.extend(
        [
            "",
            "## Reading Guide",
            "",
            "- TER is `tail energy after t0 / total RIR energy`; higher TER means stronger late reverberant tail.",
            "- The bucket design is sane when severe TER is consistently above mild TER and the overlap check is `no`.",
            "- This validates the bucket construction only; it does not by itself prove dereverberation performance.",
        ]
    )
    if figure_note:
        rows.extend(["", f"Figure note: {figure_note}"])

    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mild_dir", default=DEFAULT_MILD_DIR)
    parser.add_argument("--severe_dir", default=DEFAULT_SEVERE_DIR)
    parser.add_argument("--score_csv", default=DEFAULT_SCORE_CSV)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--t0_ms", type=float, default=50.0)
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--limit_per_bucket", type=int, default=0)
    parser.add_argument("--no_figures", action="store_true")
    args = parser.parse_args()

    mild_dir = Path(args.mild_dir)
    severe_dir = Path(args.severe_dir)
    score_csv = Path(args.score_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sampled = pd.concat(
        [
            compute_dir_scores("mild", mild_dir, args.t0_ms, args.target_sr, args.limit_per_bucket),
            compute_dir_scores("severe", severe_dir, args.t0_ms, args.target_sr, args.limit_per_bucket),
        ],
        ignore_index=True,
    )
    frames = [sampled]
    score_rows = load_score_csv(score_csv)
    if score_rows is not None:
        frames.append(score_rows)

    per_file = pd.concat(frames, ignore_index=True)
    summary = pd.concat(
        [
            summarize_scores(sampled, "sampled_dir"),
            summarize_scores(score_rows, "full_score_csv") if score_rows is not None else pd.DataFrame(),
        ],
        ignore_index=True,
    )
    checks = pd.DataFrame(
        [separation_check(summary, source) for source in summary["source"].dropna().unique()]
    )

    per_file.to_csv(out_dir / "rir_ter_per_file.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "rir_ter_summary.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(out_dir / "rir_ter_separation_check.csv", index=False, encoding="utf-8-sig")

    figure_note = ""
    if not args.no_figures:
        figure_note = save_figures(per_file, out_dir)
    write_markdown(
        summary,
        checks,
        out_dir / "summary.md",
        mild_dir=mild_dir,
        severe_dir=severe_dir,
        score_csv=score_csv,
        figure_note=figure_note,
    )
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
