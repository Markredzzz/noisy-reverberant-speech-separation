#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
oracle_expert_selection.py

Robust oracle expert selection for paired speech-separation evaluations.

This version is intentionally simple:
- reads condition:method:path inputs
- verifies row counts
- aligns by utt_id
- selects per-utterance best expert by sisdri_mean
- compares oracle against baseline_method
- writes:
  oracle_loaded_long.csv
  oracle_rows.csv
  oracle_summary.csv
  oracle_winner_distribution.csv
  oracle_condition_best.csv
"""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def parse_input(s: str):
    parts = s.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"--input must be condition:method:path, got {s}")
    condition, method, path = parts
    return condition.strip(), method.strip(), Path(path.strip())


def find_col(df: pd.DataFrame, candidates: list[str], name: str):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot find {name}. Candidates={candidates}. Columns={list(df.columns)}")


def load_eval(condition: str, method: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    id_col = find_col(df, ["utt_id", "mixture_ID", "mixture_id", "id", "sample_id"], "id column")
    sisdri_col = find_col(df, ["sisdri_mean", "si_sdri_mean", "sisdr_i_mean", "sisdri", "si_sdri"], "SI-SDRi column")
    stoi_col = None
    for c in ["stoi_mean", "stoi"]:
        if c in df.columns:
            stoi_col = c
            break

    out = pd.DataFrame({
        "condition": condition,
        "method": method,
        "utt_id": df[id_col].astype(str),
        "sisdri_mean": pd.to_numeric(df[sisdri_col], errors="coerce"),
        "stoi_mean": pd.to_numeric(df[stoi_col], errors="coerce") if stoi_col else np.nan,
        "source_csv": str(path),
    })

    # Keep useful metadata if present
    for c in ["rir_path", "noise_path", "snr_db", "best_perm", "alpha_mean", "beta_mean", "gamma_mean", "gamma_max"]:
        if c in df.columns:
            out[c] = df[c].values

    out = out.dropna(subset=["utt_id", "sisdri_mean"]).reset_index(drop=True)

    print(f"[load] {condition:16s} {method:12s} rows={len(out):5d} file={path}")
    return out


def process_condition(df_cond: pd.DataFrame, baseline_method: str):
    condition = str(df_cond["condition"].iloc[0])
    methods = sorted(df_cond["method"].unique().tolist())

    print(f"\n[condition] {condition}")
    print(f"  methods={methods}")

    if baseline_method not in methods:
        raise ValueError(f"Condition {condition}: baseline_method={baseline_method} not in methods={methods}")

    # show row count and unique utt count by method
    for m in methods:
        d = df_cond[df_cond["method"] == m]
        print(f"  {m:12s}: rows={len(d):5d}, unique_utt={d['utt_id'].nunique():5d}, first={d['utt_id'].iloc[0] if len(d) else 'NA'}")

    # If duplicate utt_id within a method exists, average metrics for safety.
    df_avg = (
        df_cond
        .groupby(["condition", "method", "utt_id"], as_index=False)
        .agg({
            "sisdri_mean": "mean",
            "stoi_mean": "mean",
        })
    )

    sis = df_avg.pivot(index="utt_id", columns="method", values="sisdri_mean")
    stoi = df_avg.pivot(index="utt_id", columns="method", values="stoi_mean")

    # require common utterances across all methods
    sis_common = sis.dropna(subset=methods, how="any")
    stoi_common = stoi.reindex(sis_common.index)

    n_common = len(sis_common)
    print(f"  common_utt_across_all_methods={n_common}")

    if n_common == 0:
        # print diagnostic overlap with baseline
        base_ids = set(df_avg[df_avg["method"] == baseline_method]["utt_id"])
        for m in methods:
            ids = set(df_avg[df_avg["method"] == m]["utt_id"])
            print(f"  overlap baseline vs {m}: {len(base_ids & ids)}")
        raise ValueError(f"Condition {condition}: no common utt_id across all methods.")

    winner = sis_common.idxmax(axis=1)
    oracle_sisdri = sis_common.max(axis=1)
    base_sisdri = sis_common[baseline_method]

    oracle_stoi = pd.Series(index=sis_common.index, dtype=float)
    for utt, m in winner.items():
        oracle_stoi.loc[utt] = stoi_common.loc[utt, m] if m in stoi_common.columns else np.nan

    base_stoi = stoi_common[baseline_method] if baseline_method in stoi_common.columns else pd.Series(np.nan, index=sis_common.index)

    rows = pd.DataFrame({
        "condition": condition,
        "utt_id": sis_common.index.astype(str),
        "baseline_method": baseline_method,
        "baseline_sisdri": base_sisdri.values,
        "oracle_method": winner.values,
        "oracle_sisdri": oracle_sisdri.values,
        "delta_sisdri_vs_baseline": (oracle_sisdri - base_sisdri).values,
        "baseline_stoi": base_stoi.values,
        "oracle_stoi": oracle_stoi.values,
        "delta_stoi_vs_baseline": (oracle_stoi - base_stoi).values,
    })

    # Add method columns for inspection
    for m in methods:
        rows[f"{m}_sisdri"] = sis_common[m].values
        if m in stoi_common.columns:
            rows[f"{m}_stoi"] = stoi_common[m].values

    summary = {
        "condition": condition,
        "n_common": int(n_common),
        "baseline_method": baseline_method,
        "baseline_sisdri_mean": float(rows["baseline_sisdri"].mean()),
        "oracle_sisdri_mean": float(rows["oracle_sisdri"].mean()),
        "delta_sisdri_vs_baseline_mean": float(rows["delta_sisdri_vs_baseline"].mean()),
        "delta_sisdri_vs_baseline_median": float(rows["delta_sisdri_vs_baseline"].median()),
        "delta_sisdri_vs_baseline_p10": float(rows["delta_sisdri_vs_baseline"].quantile(0.10)),
        "delta_sisdri_vs_baseline_p90": float(rows["delta_sisdri_vs_baseline"].quantile(0.90)),
        "baseline_stoi_mean": float(rows["baseline_stoi"].mean()),
        "oracle_stoi_mean": float(rows["oracle_stoi"].mean()),
        "delta_stoi_vs_baseline_mean": float(rows["delta_stoi_vs_baseline"].mean()),
        "oracle_win_rate_over_baseline": float((rows["delta_sisdri_vs_baseline"] > 1e-8).mean()),
    }

    win_dist = rows.groupby(["condition", "oracle_method"]).size().reset_index(name="n_win")
    win_dist["win_rate"] = win_dist["n_win"] / n_common

    mean_by_method = sis_common.mean(axis=0).sort_values(ascending=False)
    best_method = str(mean_by_method.index[0])
    cond_best = {
        "condition": condition,
        "n_common": int(n_common),
        "best_single_method": best_method,
        "best_single_sisdri_mean": float(mean_by_method.iloc[0]),
        "baseline_method": baseline_method,
        "baseline_sisdri_mean": float(mean_by_method[baseline_method]),
        "delta_best_single_vs_baseline": float(mean_by_method.iloc[0] - mean_by_method[baseline_method]),
    }

    return rows, summary, win_dist, cond_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_method", default="nomask")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--input", action="append", required=True,
                    help="condition:method:path")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = []
    for spec in args.input:
        condition, method, path = parse_input(spec)
        loaded.append(load_eval(condition, method, path))

    if len(loaded) == 0:
        raise RuntimeError("No input CSV loaded.")

    df_all = pd.concat(loaded, ignore_index=True)
    print("\n[loaded summary]")
    print(df_all.groupby(["condition", "method"]).size().reset_index(name="n_rows").to_string(index=False))

    df_all.to_csv(out_dir / "oracle_loaded_long.csv", index=False, encoding="utf-8-sig")

    oracle_rows_all = []
    summary_all = []
    win_dist_all = []
    cond_best_all = []

    for condition, df_cond in df_all.groupby("condition", sort=False):
        rows, summary, win_dist, cond_best = process_condition(df_cond, args.baseline_method)
        oracle_rows_all.append(rows)
        summary_all.append(summary)
        win_dist_all.append(win_dist)
        cond_best_all.append(cond_best)

    oracle_rows = pd.concat(oracle_rows_all, ignore_index=True)
    summary_df = pd.DataFrame(summary_all)
    win_dist_df = pd.concat(win_dist_all, ignore_index=True)
    cond_best_df = pd.DataFrame(cond_best_all)

    if len(summary_df) > 1:
        macro = {
            "condition": "MACRO_MEAN",
            "n_common": int(summary_df["n_common"].sum()),
            "baseline_method": args.baseline_method,
            "baseline_sisdri_mean": float(summary_df["baseline_sisdri_mean"].mean()),
            "oracle_sisdri_mean": float(summary_df["oracle_sisdri_mean"].mean()),
            "delta_sisdri_vs_baseline_mean": float(summary_df["delta_sisdri_vs_baseline_mean"].mean()),
            "delta_sisdri_vs_baseline_median": float(summary_df["delta_sisdri_vs_baseline_median"].mean()),
            "delta_sisdri_vs_baseline_p10": float(summary_df["delta_sisdri_vs_baseline_p10"].mean()),
            "delta_sisdri_vs_baseline_p90": float(summary_df["delta_sisdri_vs_baseline_p90"].mean()),
            "baseline_stoi_mean": float(summary_df["baseline_stoi_mean"].mean()),
            "oracle_stoi_mean": float(summary_df["oracle_stoi_mean"].mean()),
            "delta_stoi_vs_baseline_mean": float(summary_df["delta_stoi_vs_baseline_mean"].mean()),
            "oracle_win_rate_over_baseline": float(summary_df["oracle_win_rate_over_baseline"].mean()),
        }
        summary_df = pd.concat([summary_df, pd.DataFrame([macro])], ignore_index=True)

    oracle_rows.to_csv(out_dir / "oracle_rows.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "oracle_summary.csv", index=False, encoding="utf-8-sig")
    win_dist_df.to_csv(out_dir / "oracle_winner_distribution.csv", index=False, encoding="utf-8-sig")
    cond_best_df.to_csv(out_dir / "oracle_condition_best.csv", index=False, encoding="utf-8-sig")

    print("\n[oracle_summary]")
    print(summary_df.to_string(index=False))

    print("\n[winner_distribution]")
    print(win_dist_df.to_string(index=False))

    print("\n[condition_best_single_expert]")
    print(cond_best_df.to_string(index=False))

    print(f"\n[done] wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
