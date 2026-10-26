#!/usr/bin/env python3
"""Paired statistics for the PESQ subset evaluation.

This script only post-processes an existing ``per_utt_pesq.csv`` file. It does
not regenerate mixtures, load separation models, or recompute PESQ.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_INPUT = "outputs/runs/pesq_subset_limit3000_with_unprocessed/per_utt_pesq.csv"
DEFAULT_OUT_DIR = "outputs/analysis/pesq_paired_stats"
DEFAULT_METRICS = ("pesq_wb_mean", "sisdri_mean")
DEFAULT_PAIRS = (
    ("pretrained", "unprocessed"),
    ("nomask", "pretrained"),
    ("maskv4", "nomask"),
    ("newsev", "maskv4"),
    ("cabr_rule", "maskv4"),
    ("cabr_rule", "pretrained"),
    ("cabr_rule", "unprocessed"),
    ("newsev", "cabr_rule"),
)
CONDITION_ORDER = ("rir_only_mild", "rir_only_severe", "both_mild", "both_severe")
CONDITION_LABELS = {
    "rir_only_mild": "RIR Mild",
    "rir_only_severe": "RIR Severe",
    "both_mild": "Both Mild",
    "both_severe": "Both Severe",
}


def parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_pairs(raw: str) -> list[tuple[str, str]]:
    if raw.strip().lower() == "default":
        return list(DEFAULT_PAIRS)

    pairs: list[tuple[str, str]] = []
    for item in parse_csv_list(raw):
        if ":" not in item:
            raise ValueError(f"pair must use test:baseline format, got {item!r}")
        test_method, baseline_method = [part.strip() for part in item.split(":", 1)]
        if not test_method or not baseline_method:
            raise ValueError(f"invalid pair {item!r}")
        pairs.append((test_method, baseline_method))
    return pairs


def quantile(values: pd.Series, q: float) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return float("nan")
    return float(clean.quantile(q))


def optional_p_values(deltas: np.ndarray) -> tuple[float, float]:
    """Return Wilcoxon and paired-t p-values when scipy is available."""

    clean = deltas[np.isfinite(deltas)]
    if clean.size < 2:
        return float("nan"), float("nan")
    if np.all(np.abs(clean) <= 1e-12):
        return 1.0, 1.0

    try:
        from scipy import stats
    except Exception:
        return float("nan"), float("nan")

    try:
        wilcoxon_p = float(stats.wilcoxon(clean, zero_method="wilcox").pvalue)
    except Exception:
        wilcoxon_p = float("nan")

    try:
        paired_t_p = float(stats.ttest_1samp(clean, popmean=0.0).pvalue)
    except Exception:
        paired_t_p = float("nan")

    return wilcoxon_p, paired_t_p


def summarize_deltas(
    deltas: pd.Series,
    *,
    metric: str,
    pair_label: str,
    test_method: str,
    baseline_method: str,
    condition: str,
    condition_label: str,
    note: str = "",
) -> dict[str, object]:
    clean = pd.to_numeric(deltas, errors="coerce").dropna()
    arr = clean.to_numpy(dtype=float)
    n = int(arr.size)

    if n == 0:
        return {
            "metric": metric,
            "pair": pair_label,
            "test_method": test_method,
            "baseline_method": baseline_method,
            "condition": condition,
            "condition_label": condition_label,
            "n": 0,
            "mean_delta": float("nan"),
            "median_delta": float("nan"),
            "std_delta": float("nan"),
            "se_delta": float("nan"),
            "ci95_half_width": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "positive_ratio": float("nan"),
            "negative_ratio": float("nan"),
            "zero_ratio": float("nan"),
            "q05": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "q95": float("nan"),
            "min_delta": float("nan"),
            "max_delta": float("nan"),
            "wilcoxon_p": float("nan"),
            "paired_t_p": float("nan"),
            "note": note,
        }

    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = float(std / np.sqrt(n)) if n > 0 else float("nan")
    ci95 = float(1.96 * se) if n > 1 else 0.0
    mean_delta = float(np.mean(arr))
    eps = 1e-9
    wilcoxon_p, paired_t_p = optional_p_values(arr)

    return {
        "metric": metric,
        "pair": pair_label,
        "test_method": test_method,
        "baseline_method": baseline_method,
        "condition": condition,
        "condition_label": condition_label,
        "n": n,
        "mean_delta": mean_delta,
        "median_delta": float(np.median(arr)),
        "std_delta": std,
        "se_delta": se,
        "ci95_half_width": ci95,
        "ci95_low": mean_delta - ci95,
        "ci95_high": mean_delta + ci95,
        "positive_ratio": float(np.mean(arr > eps)),
        "negative_ratio": float(np.mean(arr < -eps)),
        "zero_ratio": float(np.mean(np.abs(arr) <= eps)),
        "q05": quantile(clean, 0.05),
        "q25": quantile(clean, 0.25),
        "q75": quantile(clean, 0.75),
        "q95": quantile(clean, 0.95),
        "min_delta": float(np.min(arr)),
        "max_delta": float(np.max(arr)),
        "wilcoxon_p": wilcoxon_p,
        "paired_t_p": paired_t_p,
        "note": note,
    }


def paired_table(df: pd.DataFrame, metric: str, test_method: str, baseline_method: str) -> pd.DataFrame:
    key_cols = ["condition", "condition_label", "manifest_index", "utt_id"]
    needed = key_cols + ["method", metric]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"input CSV missing columns for {metric}: {missing}")

    subset = df[df["method"].isin([test_method, baseline_method])][needed].copy()
    subset[metric] = pd.to_numeric(subset[metric], errors="coerce")
    return (
        subset.pivot_table(index=key_cols, columns="method", values=metric, aggfunc="mean")
        .reset_index()
        .dropna(subset=[test_method, baseline_method])
    )


def available_conditions(df: pd.DataFrame) -> list[str]:
    present = set(df["condition"].dropna().astype(str))
    ordered = [condition for condition in CONDITION_ORDER if condition in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def build_stats(df: pd.DataFrame, metrics: Iterable[str], pairs: Iterable[tuple[str, str]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    available_methods = set(df["method"].dropna().astype(str))
    conditions = available_conditions(df)

    for metric in metrics:
        if metric not in df.columns:
            rows.append(
                summarize_deltas(
                    pd.Series(dtype=float),
                    metric=metric,
                    pair_label="missing_metric",
                    test_method="",
                    baseline_method="",
                    condition="ALL",
                    condition_label="All",
                    note=f"missing metric column: {metric}",
                )
            )
            continue

        for test_method, baseline_method in pairs:
            pair_label = f"{test_method}-{baseline_method}"
            missing_methods = sorted({test_method, baseline_method} - available_methods)
            if missing_methods:
                rows.append(
                    summarize_deltas(
                        pd.Series(dtype=float),
                        metric=metric,
                        pair_label=pair_label,
                        test_method=test_method,
                        baseline_method=baseline_method,
                        condition="ALL",
                        condition_label="All",
                        note=f"missing methods: {missing_methods}",
                    )
                )
                continue

            paired = paired_table(df, metric, test_method, baseline_method)
            paired["delta"] = paired[test_method] - paired[baseline_method]
            rows.append(
                summarize_deltas(
                    paired["delta"],
                    metric=metric,
                    pair_label=pair_label,
                    test_method=test_method,
                    baseline_method=baseline_method,
                    condition="MACRO",
                    condition_label="Macro",
                )
            )

            for condition in conditions:
                condition_rows = paired[paired["condition"] == condition]
                label = CONDITION_LABELS.get(condition)
                if label is None and not condition_rows.empty:
                    label = str(condition_rows["condition_label"].iloc[0])
                rows.append(
                    summarize_deltas(
                        condition_rows["delta"],
                        metric=metric,
                        pair_label=pair_label,
                        test_method=test_method,
                        baseline_method=baseline_method,
                        condition=condition,
                        condition_label=label or condition,
                    )
                )

    return pd.DataFrame(rows)


def fmt(value: object, digits: int = 4) -> str:
    try:
        val = float(value)
    except Exception:
        return ""
    if not np.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def pct(value: object, digits: int = 1) -> str:
    try:
        val = float(value)
    except Exception:
        return ""
    if not np.isfinite(val):
        return ""
    return f"{val * 100:.{digits}f}%"


def write_markdown(stats: pd.DataFrame, out_path: Path, input_csv: Path) -> None:
    pesq_macro = stats[(stats["metric"] == "pesq_wb_mean") & (stats["condition"] == "MACRO")]
    rows = [
        "# PESQ Paired Statistics",
        "",
        f"- Input: `{input_csv}`",
        "- Delta definition: `test_method - baseline_method` on paired utterances.",
        "- `positive_ratio` is the fraction of paired utterances where the test method is higher.",
        "",
        "## PESQ-WB Macro Pairs",
        "",
        "| Pair | n | Mean Delta | 95% CI Half Width | Positive Ratio | Wilcoxon p |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in pesq_macro.iterrows():
        rows.append(
            "| {pair} | {n} | {mean} | {ci} | {pos} | {p} |".format(
                pair=row["pair"],
                n=int(row["n"]) if pd.notna(row["n"]) else 0,
                mean=fmt(row["mean_delta"], 5),
                ci=fmt(row["ci95_half_width"], 5),
                pos=pct(row["positive_ratio"], 1),
                p=fmt(row["wilcoxon_p"], 3),
            )
        )

    rows.extend(
        [
            "",
            "## Reading Guide",
            "",
            "- Use `cabr_rule-unprocessed`, `cabr_rule-pretrained`, and `cabr_rule-maskv4` to defend incremental PESQ evidence.",
            "- Use `newsev-maskv4` to show whether the severe expert itself changes PESQ on the same utterances.",
            "- This is a paired post-hoc analysis; it does not change the original metric protocol.",
        ]
    )

    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", default=DEFAULT_INPUT)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument(
        "--pairs",
        default="default",
        help="Use 'default' or comma-separated test:baseline pairs.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    metrics = parse_csv_list(args.metrics)
    pairs = parse_pairs(args.pairs)
    stats = build_stats(df, metrics, pairs)

    stats.to_csv(out_dir / "paired_stats.csv", index=False, encoding="utf-8-sig")
    write_markdown(stats, out_dir / "paired_stats.md", input_csv)
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
