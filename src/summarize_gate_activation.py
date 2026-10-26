"""Summarize MaskV4/NewSev gate activation from evaluation CSVs.

The MaskV4 evaluation script writes per-utterance gate diagnostics:

- ``gamma_mean``: mean frame-wise gate activation for one utterance.
- ``gamma_max``: maximum observed frame-wise gate activation for one utterance.

This script aggregates those diagnostics across the four final thesis
conditions and emits both CSV and Markdown tables for thesis writing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CONDITIONS = ("rir_only_mild", "rir_only_severe", "both_mild", "both_severe")

CONDITION_LABELS = {
    "rir_only_mild": "RIR Mild",
    "rir_only_severe": "RIR Severe",
    "both_mild": "Both Mild",
    "both_severe": "Both Severe",
}


@dataclass(frozen=True)
class GateCsvSpec:
    method: str
    condition: str
    csv_path: Path
    gamma_cap: float


def _default_specs() -> list[GateCsvSpec]:
    specs: list[GateCsvSpec] = []
    for condition in CONDITIONS:
        specs.append(
            GateCsvSpec(
                method="MaskV4",
                condition=condition,
                csv_path=Path(f"outputs/tables/V2__{condition}_ft_v15_multicond4_maskv4.csv"),
                gamma_cap=0.25,
            )
        )
        specs.append(
            GateCsvSpec(
                method="NewSev",
                condition=condition,
                csv_path=Path(
                    "outputs/runs/newsev/tables/"
                    f"newsev__{condition}.csv"
                ),
                gamma_cap=0.80,
            )
        )
    return specs


def _parse_extra_spec(raw: str) -> GateCsvSpec:
    """Parse METHOD:CONDITION:CSV_PATH:GAMMA_CAP."""
    parts = raw.split(":", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "extra specs must use METHOD:CONDITION:CSV_PATH:GAMMA_CAP"
        )
    method, condition, csv_path, gamma_cap_raw = parts
    if not method:
        raise argparse.ArgumentTypeError("METHOD cannot be empty")
    if not condition:
        raise argparse.ArgumentTypeError("CONDITION cannot be empty")
    try:
        gamma_cap = float(gamma_cap_raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid GAMMA_CAP: {gamma_cap_raw}") from exc
    if gamma_cap <= 0:
        raise argparse.ArgumentTypeError("GAMMA_CAP must be positive")
    return GateCsvSpec(method=method, condition=condition, csv_path=Path(csv_path), gamma_cap=gamma_cap)


def _condition_group(condition: str) -> tuple[str, str]:
    disturbance = "Both" if condition.startswith("both") else "RIR only"
    severity = "Severe" if condition.endswith("severe") else "Mild"
    return disturbance, severity


def _safe_percentile(values: pd.Series, q: float) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return float("nan")
    return float(np.percentile(clean.to_numpy(dtype=float), q))


def _summarize_one(spec: GateCsvSpec) -> dict[str, object]:
    if not spec.csv_path.exists():
        raise FileNotFoundError(f"missing input CSV: {spec.csv_path}")

    df = pd.read_csv(spec.csv_path)
    required = {"gamma_mean", "gamma_max"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{spec.csv_path} missing required columns: {', '.join(missing)}")

    gamma_mean = pd.to_numeric(df["gamma_mean"], errors="coerce")
    observed_gamma_peak = pd.to_numeric(df["gamma_max"], errors="coerce")
    valid = pd.DataFrame(
        {
            "gamma_mean": gamma_mean,
            "observed_gamma_peak": observed_gamma_peak,
        }
    ).dropna()
    if valid.empty:
        raise ValueError(f"{spec.csv_path} has no valid gamma rows")

    disturbance, severity = _condition_group(spec.condition)
    cap = float(spec.gamma_cap)
    gm = valid["gamma_mean"]
    gp = valid["observed_gamma_peak"]

    return {
        "method": spec.method,
        "condition": spec.condition,
        "condition_label": CONDITION_LABELS.get(spec.condition, spec.condition),
        "disturbance": disturbance,
        "severity": severity,
        "csv_path": str(spec.csv_path),
        "n": int(len(valid)),
        "gamma_cap": cap,
        "gamma_mean_mean": float(gm.mean()),
        "gamma_mean_std": float(gm.std(ddof=1)),
        "gamma_mean_p10": _safe_percentile(gm, 10),
        "gamma_mean_median": float(gm.median()),
        "gamma_mean_p90": _safe_percentile(gm, 90),
        "gamma_mean_min": float(gm.min()),
        "gamma_mean_max": float(gm.max()),
        "gamma_mean_pct_cap": float(gm.mean() / cap * 100.0),
        "observed_gamma_peak_mean": float(gp.mean()),
        "observed_gamma_peak_std": float(gp.std(ddof=1)),
        "observed_gamma_peak_p10": _safe_percentile(gp, 10),
        "observed_gamma_peak_median": float(gp.median()),
        "observed_gamma_peak_p90": _safe_percentile(gp, 90),
        "observed_gamma_peak_min": float(gp.min()),
        "observed_gamma_peak_max": float(gp.max()),
        "observed_gamma_peak_pct_cap": float(gp.mean() / cap * 100.0),
        "frac_gamma_mean_gt_1pct_cap": float((gm > 0.01 * cap).mean()),
        "frac_gamma_mean_gt_5pct_cap": float((gm > 0.05 * cap).mean()),
        "frac_peak_gt_10pct_cap": float((gp > 0.10 * cap).mean()),
    }


def _format_float(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if np.isnan(number):
        return ""
    return f"{number:.{digits}f}"


def _format_pct(value: object, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if np.isnan(number):
        return ""
    return f"{number:.{digits}f}%"


def _write_markdown(summary: pd.DataFrame, by_severity: pd.DataFrame, out_path: Path) -> None:
    rows = [
        "# Gate Activation Summary",
        "",
        "Per-utterance `gamma_mean` is the average frame-wise gate activation.",
        "`observed_gamma_peak` is the per-utterance maximum observed gate value;",
        "`gamma_cap` is the configured upper bound used by the method.",
        "",
        "## Per Condition",
        "",
        "| Method | Condition | n | gamma cap | mean gamma | mean/cap | peak mean | peak/cap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    sort_cols = ["method", "condition"]
    for _, r in summary.sort_values(sort_cols).iterrows():
        rows.append(
            "| {method} | {cond} | {n} | {cap} | {gm} | {gmp} | {gp} | {gpp} |".format(
                method=r["method"],
                cond=r["condition_label"],
                n=int(r["n"]),
                cap=_format_float(r["gamma_cap"], 2),
                gm=_format_float(r["gamma_mean_mean"], 5),
                gmp=_format_pct(r["gamma_mean_pct_cap"], 3),
                gp=_format_float(r["observed_gamma_peak_mean"], 5),
                gpp=_format_pct(r["observed_gamma_peak_pct_cap"], 3),
            )
        )

    rows.extend(
        [
            "",
            "## Mild vs Severe Aggregate",
            "",
            "| Method | Severity | n | mean gamma | mean/cap | peak mean | peak/cap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in by_severity.sort_values(["method", "severity"]).iterrows():
        rows.append(
            "| {method} | {severity} | {n} | {gm} | {gmp} | {gp} | {gpp} |".format(
                method=r["method"],
                severity=r["severity"],
                n=int(r["n"]),
                gm=_format_float(r["gamma_mean_mean"], 5),
                gmp=_format_pct(r["gamma_mean_pct_cap"], 3),
                gp=_format_float(r["observed_gamma_peak_mean"], 5),
                gpp=_format_pct(r["observed_gamma_peak_pct_cap"], 3),
            )
        )

    rows.extend(
        [
            "",
            "## Thesis Interpretation Template",
            "",
            "The gate activation statistics show how strongly each expert uses the",
            "bounded residual-correction branch at test time. Values close to zero",
            "indicate behavior close to the underlying Conv-TasNet estimate, while",
            "larger values indicate stronger use of the correction branch. The",
            "observed gate values should be interpreted together with each method's",
            "configured `gamma_cap`, because MaskV4 and NewSev use different caps.",
            "",
        ]
    )
    out_path.write_text("\n".join(rows), encoding="utf-8")


def _aggregate_by_severity(summary: pd.DataFrame) -> pd.DataFrame:
    weighted_rows: list[dict[str, object]] = []
    for (method, severity), group in summary.groupby(["method", "severity"], sort=False):
        n_total = int(group["n"].sum())
        weights = group["n"].astype(float)
        gamma_cap = float(np.average(group["gamma_cap"], weights=weights))
        gamma_mean_mean = float(np.average(group["gamma_mean_mean"], weights=weights))
        observed_gamma_peak_mean = float(np.average(group["observed_gamma_peak_mean"], weights=weights))
        weighted_rows.append(
            {
                "method": method,
                "severity": severity,
                "n": n_total,
                "gamma_cap": gamma_cap,
                "gamma_mean_mean": gamma_mean_mean,
                "gamma_mean_pct_cap": gamma_mean_mean / gamma_cap * 100.0,
                "observed_gamma_peak_mean": observed_gamma_peak_mean,
                "observed_gamma_peak_pct_cap": observed_gamma_peak_mean / gamma_cap * 100.0,
            }
        )
    return pd.DataFrame(weighted_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/analysis/gate_activation"),
        help="Directory for summary CSV/Markdown outputs.",
    )
    parser.add_argument(
        "--extra_csv",
        type=_parse_extra_spec,
        action="append",
        default=[],
        metavar="METHOD:CONDITION:CSV_PATH:GAMMA_CAP",
        help="Add an extra gate CSV beyond the final MaskV4/NewSev defaults.",
    )
    parser.add_argument(
        "--only_extra",
        action="store_true",
        help="Use only --extra_csv specs instead of the final thesis defaults.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs: Iterable[GateCsvSpec]
    if args.only_extra:
        specs = args.extra_csv
    else:
        specs = [*_default_specs(), *args.extra_csv]

    specs = list(specs)
    if not specs:
        raise SystemExit("no input CSVs configured")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame([_summarize_one(spec) for spec in specs])
    by_severity = _aggregate_by_severity(summary)

    summary_path = args.out_dir / "gate_activation_summary.csv"
    severity_path = args.out_dir / "gate_activation_by_severity.csv"
    markdown_path = args.out_dir / "gate_activation_summary.md"

    summary.to_csv(summary_path, index=False)
    by_severity.to_csv(severity_path, index=False)
    _write_markdown(summary, by_severity, markdown_path)

    print(f"[done] wrote {summary_path}")
    print(f"[done] wrote {severity_path}")
    print(f"[done] wrote {markdown_path}")


if __name__ == "__main__":
    main()
