#!/usr/bin/env python3
"""On-the-fly PESQ subset evaluation for thesis systems.

This script regenerates the deterministic RIR/noise test mixtures used by the
existing SI-SDRi/STOI evaluation, runs selected systems, aligns the two outputs
with PIT, and computes PESQ-WB against the full reverberant image targets.

It is intended as a lightweight thesis supplement, not a replacement for the
full SI-SDRi/STOI protocol.
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import torch
from pesq import pesq
from scipy.signal import fftconvolve

from src.data_utils import apply_linear_gain, make_item_rng, normalize_manifest_row, resolve_audio_path
from src.run_sep_eval_rir import (
    build_model as build_base_model,
    first_arrival_delay,
    infer_with_norm as infer_base,
    l2_normalize_rir,
    list_wavs,
    load_mono,
    pick_noise_segment,
    si_sdr,
)
from src.run_sep_eval_rir_maskv4 import (
    build_model as build_v4_model,
    infer_with_norm as infer_v4,
)
from src.severity_mask_v4 import V4Config


CONDITIONS = ("rir_only_mild", "rir_only_severe", "both_mild", "both_severe")
CONDITION_LABELS = {
    "rir_only_mild": "RIR Mild",
    "rir_only_severe": "RIR Severe",
    "both_mild": "Both Mild",
    "both_severe": "Both Severe",
}
DEFAULT_MODEL_ID = "JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    kind: str
    ckpt: Path | None = None
    gamma_max: float = 0.25
    gate_bias_init: float = -4.0
    detach_q: bool = False


@dataclass(frozen=True)
class TestExample:
    manifest_index: int
    utt_id: str
    condition: str
    y: np.ndarray
    target1: np.ndarray
    target2: np.ndarray
    rir_path: str
    noise_path: str
    snr_db: float
    delay_fa: int


def default_methods(newsev_run: str) -> dict[str, MethodSpec]:
    return {
        "unprocessed": MethodSpec(name="unprocessed", kind="unprocessed", ckpt=None),
        "pretrained": MethodSpec(name="pretrained", kind="base", ckpt=None),
        "nomask": MethodSpec(
            name="nomask",
            kind="base",
            ckpt=Path("outputs/checkpoints/ft_v15_multicond4_nomask.pt"),
        ),
        "maskv4": MethodSpec(
            name="maskv4",
            kind="maskv4",
            ckpt=Path("outputs/checkpoints/ft_v15_multicond4_maskv4.pt"),
            gamma_max=0.25,
            gate_bias_init=-4.0,
            detach_q=False,
        ),
        "newsev": MethodSpec(
            name="newsev",
            kind="maskv4",
            ckpt=Path("outputs/runs") / newsev_run / "checkpoints" / f"{newsev_run}__maskv4_sevfocus.pt",
            gamma_max=0.80,
            gate_bias_init=-2.5,
            detach_q=True,
        ),
    }


def parse_list(raw: str, allowed: tuple[str, ...], name: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(allowed)
    values = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {name}: {unknown}; allowed={allowed}")
    return values


def select_manifest_rows(df: pd.DataFrame, limit: int, sample_mode: str, seed: int) -> pd.DataFrame:
    if limit <= 0 or limit >= len(df):
        return df
    if sample_mode == "head":
        return df.head(limit)
    sampled = df.sample(n=limit, random_state=seed)
    return sampled.sort_index()


def condition_dirs(condition: str, mild_rir_dir: Path, severe_rir_dir: Path, noise_dir: Path) -> tuple[Path, Path | None]:
    rir_dir = severe_rir_dir if condition.endswith("severe") else mild_rir_dir
    use_noise = condition.startswith("both")
    return rir_dir, noise_dir if use_noise else None


def make_example(
    manifest_row: pd.Series,
    manifest_index: int,
    condition: str,
    rir_list: list[str],
    noise_list: list[str],
    source_roots: list[str],
    noise_roots: list[str],
    snr_db: float,
    seed: int,
    use_noise: bool,
) -> TestExample:
    row = manifest_row.to_dict()
    sample = normalize_manifest_row(row)
    utt_id = sample["utt_id"]
    rng = make_item_rng(seed, utt_id, manifest_index)

    s1 = load_mono(resolve_audio_path(sample["s1_path"], source_roots))
    s2 = load_mono(resolve_audio_path(sample["s2_path"], source_roots))
    x1 = apply_linear_gain(s1, sample["s1_gain"]).astype(np.float32)
    x2 = apply_linear_gain(s2, sample["s2_gain"]).astype(np.float32)

    length = min(len(x1), len(x2))
    x1 = x1[:length]
    x2 = x2[:length]

    rir_path = rir_list[int(rng.integers(0, len(rir_list)))]
    h = l2_normalize_rir(load_mono(rir_path))
    delay_fa = first_arrival_delay(h, frac=0.05, K=3, thr_floor=1e-6)

    t1 = fftconvolve(x1, h, mode="full")[:length].astype(np.float32)
    t2 = fftconvolve(x2, h, mode="full")[:length].astype(np.float32)
    speech_rev = (t1 + t2).astype(np.float32)
    y = speech_rev.copy()

    noise_path = ""
    if use_noise:
        if sample.get("noise_path", ""):
            noise_path = resolve_audio_path(sample["noise_path"], noise_roots)
            nseg = pick_noise_segment(noise_path, length, rng).astype(np.float32)
            nseg = apply_linear_gain(nseg, sample.get("noise_gain", 1.0)).astype(np.float32)
            y = (y + nseg).astype(np.float32)
        elif noise_list:
            noise_path = noise_list[int(rng.integers(0, len(noise_list)))]
            nseg = pick_noise_segment(noise_path, length, rng).astype(np.float32)
            ps = float(np.mean(speech_rev**2) + 1e-8)
            pn = float(np.mean(nseg**2) + 1e-8)
            alpha = float(np.sqrt(ps / (pn * (10.0 ** (snr_db / 10.0)))))
            y = (y + alpha * nseg).astype(np.float32)

    return TestExample(
        manifest_index=int(manifest_index),
        utt_id=utt_id,
        condition=condition,
        y=y,
        target1=t1,
        target2=t2,
        rir_path=rir_path,
        noise_path=noise_path,
        snr_db=float(snr_db),
        delay_fa=int(delay_fa),
    )


def safe_pesq_wb(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    ref = np.asarray(ref, dtype=np.float32)
    deg = np.asarray(deg, dtype=np.float32)
    length = min(len(ref), len(deg))
    if length < sr // 4:
        return float("nan")
    ref = np.nan_to_num(ref[:length], nan=0.0, posinf=0.0, neginf=0.0)
    deg = np.nan_to_num(deg[:length], nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(ref))), float(np.max(np.abs(deg))), 1e-8)
    scale = max(1.0, peak / 0.99)
    ref = np.clip(ref / scale, -1.0, 1.0)
    deg = np.clip(deg / scale, -1.0, 1.0)
    try:
        return float(pesq(sr, ref, deg, "wb"))
    except Exception:
        return float("nan")


def pesq_pair_wb(
    ref1: np.ndarray,
    deg1: np.ndarray,
    ref2: np.ndarray,
    deg2: np.ndarray,
    sr: int = 16000,
) -> tuple[float, float, float]:
    """Worker-side PESQ for one separated two-speaker example."""
    pesq_1 = safe_pesq_wb(ref1, deg1, sr=sr)
    pesq_2 = safe_pesq_wb(ref2, deg2, sr=sr)
    valid = [x for x in (pesq_1, pesq_2) if np.isfinite(x)]
    pesq_mean = float(np.mean(valid)) if valid else float("nan")
    return pesq_1, pesq_2, pesq_mean


def evaluate_pair_prepare_pesq(
    example: TestExample,
    est1: np.ndarray,
    est2: np.ndarray,
) -> tuple[dict[str, object], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute synchronous SI-SDR/PIT metrics and return aligned PESQ arrays.

    PESQ itself is intentionally not computed here so the main process can
    submit it to CPU worker processes while CUDA inference continues.
    """
    t1 = example.target1
    t2 = example.target2
    y = example.y

    s11 = si_sdr(est1, t1)
    s22 = si_sdr(est2, t2)
    s12 = si_sdr(est1, t2)
    s21 = si_sdr(est2, t1)

    if (s11 + s22) >= (s12 + s21):
        perm = "P1(est1->t1, est2->t2)"
        sisdr_1, sisdr_2 = float(s11), float(s22)
        ref1, deg1, ref2, deg2 = t1, est1, t2, est2
    else:
        perm = "P2(est1->t2, est2->t1)"
        sisdr_1, sisdr_2 = float(s21), float(s12)
        ref1, deg1, ref2, deg2 = t1, est2, t2, est1

    mix_1 = si_sdr(y, t1)
    mix_2 = si_sdr(y, t2)
    sisdri_1 = float(sisdr_1 - mix_1)
    sisdri_2 = float(sisdr_2 - mix_2)

    metrics = {
        "best_perm": perm,
        "sisdr_t1": sisdr_1,
        "sisdr_t2": sisdr_2,
        "sisdri_t1": sisdri_1,
        "sisdri_t2": sisdri_2,
        "sisdri_mean": 0.5 * (sisdri_1 + sisdri_2),
    }

    pesq_args = (
        np.ascontiguousarray(ref1, dtype=np.float32),
        np.ascontiguousarray(deg1, dtype=np.float32),
        np.ascontiguousarray(ref2, dtype=np.float32),
        np.ascontiguousarray(deg2, dtype=np.float32),
    )
    return metrics, pesq_args


def attach_pesq_result(row: dict[str, object], result: tuple[float, float, float]) -> dict[str, object]:
    pesq_1, pesq_2, pesq_mean = result
    row["pesq_wb_t1"] = pesq_1
    row["pesq_wb_t2"] = pesq_2
    row["pesq_wb_mean"] = pesq_mean
    return row


def drain_pesq_futures(
    pending: dict[Future, dict[str, object]],
    all_rows: list[dict[str, object]],
    *,
    block: bool = False,
) -> None:
    if not pending:
        return

    if block:
        done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
    else:
        done = {future for future in pending if future.done()}

    for future in done:
        row = pending.pop(future)
        try:
            attach_pesq_result(row, future.result())
            row["pesq_error"] = ""
        except Exception as exc:  # defensive: keep the CSV row instead of aborting.
            row["pesq_wb_t1"] = float("nan")
            row["pesq_wb_t2"] = float("nan")
            row["pesq_wb_mean"] = float("nan")
            row["pesq_error"] = repr(exc)
        all_rows.append(row)
        print(
            "[pesq] {method:10s} {condition:16s} idx={idx:5d} pesq={pesq:.3f} sisdri={sis:.2f}".format(
                method=str(row["method"]),
                condition=str(row["condition"]),
                idx=int(row["manifest_index"]),
                pesq=float(row["pesq_wb_mean"]),
                sis=float(row["sisdri_mean"]),
            )
        )


def evaluate_pair(example: TestExample, est1: np.ndarray, est2: np.ndarray) -> dict[str, object]:
    """Synchronous fallback used when --pesq_workers 0 is selected."""
    metrics, pesq_args = evaluate_pair_prepare_pesq(example, est1, est2)
    return attach_pesq_result(metrics, pesq_pair_wb(*pesq_args))


def infer_unprocessed(
    model: object,
    y: np.ndarray,
    device: str = "cpu",
    mode: str = "rms",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Use the unprocessed mixture as both separated outputs."""
    est = np.asarray(y, dtype=np.float32)
    return est.copy(), est.copy(), {}


def build_method(spec: MethodSpec, model_id: str, device: str):
    if spec.ckpt is not None and not spec.ckpt.exists():
        raise FileNotFoundError(f"{spec.name} checkpoint missing: {spec.ckpt}")
    if spec.kind == "unprocessed":
        return None, infer_unprocessed
    if spec.kind == "base":
        model = build_base_model(model_id, device, ckpt=str(spec.ckpt) if spec.ckpt else None, internal_mask=False)
        return model, infer_base
    if spec.kind == "maskv4":
        assert spec.ckpt is not None
        cfg = V4Config(
            gamma_max=float(spec.gamma_max),
            gate_bias_init=float(spec.gate_bias_init),
            detach_q=bool(spec.detach_q),
        )
        model = build_v4_model(model_id, device, ckpt=str(spec.ckpt), v4_cfg=cfg)
        return model, infer_v4
    raise ValueError(f"unknown method kind: {spec.kind}")


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (method, condition), group in rows.groupby(["method", "condition"], sort=False):
        values = pd.to_numeric(group["pesq_wb_mean"], errors="coerce")
        out.append(
            {
                "method": method,
                "condition": condition,
                "condition_label": CONDITION_LABELS.get(condition, condition),
                "n": int(values.notna().sum()),
                "pesq_wb_mean": float(values.mean()),
                "pesq_wb_std": float(values.std(ddof=1)),
                "pesq_wb_median": float(values.median()),
                "pesq_wb_ci95": float(1.96 * values.std(ddof=1) / np.sqrt(max(values.notna().sum(), 1))),
                "sisdri_mean": float(pd.to_numeric(group["sisdri_mean"], errors="coerce").mean()),
            }
        )

    summary = pd.DataFrame(out)
    macro_rows = []
    for method, group in summary.groupby("method", sort=False):
        macro_rows.append(
            {
                "method": method,
                "condition": "MACRO_MEAN",
                "condition_label": "Macro mean",
                "n": int(group["n"].sum()),
                "pesq_wb_mean": float(group["pesq_wb_mean"].mean()),
                "pesq_wb_std": float("nan"),
                "pesq_wb_median": float(group["pesq_wb_median"].mean()),
                "pesq_wb_ci95": float("nan"),
                "sisdri_mean": float(group["sisdri_mean"].mean()),
            }
        )
    return pd.concat([summary, pd.DataFrame(macro_rows)], ignore_index=True)


def add_cabr_rows(rows: pd.DataFrame) -> pd.DataFrame:
    frames = [rows]
    cabr_parts = []
    for condition in CONDITIONS:
        selected = "maskv4" if condition.endswith("mild") else "newsev"
        part = rows[(rows["method"] == selected) & (rows["condition"] == condition)].copy()
        part["selected_method"] = selected
        part["method"] = "cabr_rule"
        cabr_parts.append(part)
    if cabr_parts:
        frames.append(pd.concat(cabr_parts, ignore_index=True))
    return pd.concat(frames, ignore_index=True)


def write_markdown(summary: pd.DataFrame, out_path: Path) -> None:
    rows = [
        "# PESQ-WB Subset Summary",
        "",
        "PESQ-WB is computed on regenerated test mixtures without saving separated waveforms.",
        "Targets are the PIT-aligned full reverberant image sources used by the SI-SDRi/STOI evaluation.",
        "",
        "## Macro",
        "",
        "| Method | n | PESQ-WB | SI-SDRi |",
        "| --- | ---: | ---: | ---: |",
    ]
    macro = summary[summary["condition"] == "MACRO_MEAN"].sort_values("pesq_wb_mean", ascending=False)
    for _, r in macro.iterrows():
        rows.append(
            f"| {r['method']} | {int(r['n'])} | {float(r['pesq_wb_mean']):.4f} | {float(r['sisdri_mean']):.4f} |"
        )

    rows.extend(
        [
            "",
            "## Per Condition",
            "",
            "| Method | Condition | n | PESQ-WB mean | 95% CI | SI-SDRi |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    per_cond = summary[summary["condition"] != "MACRO_MEAN"].copy()
    for _, r in per_cond.iterrows():
        rows.append(
            "| {method} | {cond} | {n} | {pesq:.4f} | {ci:.4f} | {sis:.4f} |".format(
                method=r["method"],
                cond=r["condition_label"],
                n=int(r["n"]),
                pesq=float(r["pesq_wb_mean"]),
                ci=float(r["pesq_wb_ci95"]),
                sis=float(r["sisdri_mean"]),
            )
        )
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/LibriMix2/Libri2Mix_test_full/libri2mix_test-clean.csv")
    parser.add_argument("--speech_root", default="data/LibriSpeech")
    parser.add_argument("--speech_flat_root", default="data/LibriSpeech_flat")
    parser.add_argument("--noise_dir", default="data/WHAM_noise")
    parser.add_argument("--mild_rir_dir", default="data/RIR_bucket2_small/mild")
    parser.add_argument("--severe_rir_dir", default="data/RIR_bucket2_small/severe")
    parser.add_argument("--newsev_run", default="newsev")
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--methods", default="unprocessed,pretrained,nomask,maskv4,newsev")
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--sample_mode", choices=("head", "random"), default="random")
    parser.add_argument("--subset_seed", type=int, default=20260515)
    parser.add_argument("--eval_seed", type=int, default=1337)
    parser.add_argument("--snr_db", type=float, default=10.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--infer_norm", default="rms", choices=("none", "rms", "peak"))
    parser.add_argument("--pesq_workers", type=int, default=min(8, os.cpu_count() or 1), help="CPU worker processes for async PESQ; use 0 for synchronous PESQ")
    parser.add_argument("--pesq_max_pending", type=int, default=0, help="max queued PESQ jobs before blocking; 0 means 4 * pesq_workers")
    parser.add_argument("--mp_context", default="spawn", choices=("spawn", "fork", "forkserver"), help="multiprocessing start method; spawn is safest with CUDA")
    parser.add_argument("--out_dir", default="outputs/runs/pesq_subset")
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[device] cuda requested but unavailable; falling back to cpu")
        device = "cpu"
    print(f"[device] {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pesq_workers < 0:
        raise ValueError("--pesq_workers must be >= 0")
    if args.pesq_workers > 0 and args.pesq_max_pending <= 0:
        args.pesq_max_pending = 4 * args.pesq_workers

    pesq_pool: ProcessPoolExecutor | None = None
    pending_pesq: dict[Future, dict[str, object]] = {}
    if args.pesq_workers > 0:
        ctx = mp.get_context(args.mp_context)
        pesq_pool = ProcessPoolExecutor(max_workers=args.pesq_workers, mp_context=ctx)
        print(f"[pesq_pool] workers={args.pesq_workers} max_pending={args.pesq_max_pending} mp_context={args.mp_context}")
    else:
        print("[pesq_pool] disabled; using synchronous PESQ")

    methods = parse_list(args.methods, tuple(default_methods(args.newsev_run).keys()), "method")
    conditions = parse_list(args.conditions, CONDITIONS, "condition")
    method_specs = default_methods(args.newsev_run)

    manifest = pd.read_csv(args.manifest)
    manifest = select_manifest_rows(manifest, limit=args.limit, sample_mode=args.sample_mode, seed=args.subset_seed)
    print(f"[subset] rows={len(manifest)} sample_mode={args.sample_mode} manifest={args.manifest}")

    source_roots = [args.speech_flat_root, args.speech_root]
    noise_roots = [args.noise_dir]
    noise_list = list_wavs(args.noise_dir) if args.noise_dir else []

    condition_rirs: dict[str, list[str]] = {}
    condition_noise: dict[str, bool] = {}
    for condition in conditions:
        rir_dir, noise_dir = condition_dirs(condition, Path(args.mild_rir_dir), Path(args.severe_rir_dir), Path(args.noise_dir))
        rirs = list_wavs(str(rir_dir))
        if not rirs:
            raise RuntimeError(f"no RIR wav found for {condition}: {rir_dir}")
        condition_rirs[condition] = rirs
        condition_noise[condition] = noise_dir is not None
        print(f"[condition] {condition:16s} rir={rir_dir} n_rir={len(rirs)} use_noise={condition_noise[condition]}")

    all_rows = []
    infer_fn: Callable[..., tuple[np.ndarray, np.ndarray, dict[str, float]]]
    for method in methods:
        spec = method_specs[method]
        print(f"\n[method] {method} kind={spec.kind} ckpt={spec.ckpt}")
        model, infer_fn = build_method(spec, args.model_id, device)
        for condition in conditions:
            for manifest_index, row in manifest.iterrows():
                example = make_example(
                    row,
                    manifest_index=int(manifest_index),
                    condition=condition,
                    rir_list=condition_rirs[condition],
                    noise_list=noise_list,
                    source_roots=source_roots,
                    noise_roots=noise_roots,
                    snr_db=args.snr_db,
                    seed=args.eval_seed,
                    use_noise=condition_noise[condition],
                )
                est1, est2, aux = infer_fn(model, example.y, device=device, mode=args.infer_norm)
                base_metrics, pesq_args = evaluate_pair_prepare_pesq(example, est1, est2)
                out = {
                    "method": method,
                    "selected_method": method,
                    "condition": condition,
                    "condition_label": CONDITION_LABELS[condition],
                    "manifest_index": example.manifest_index,
                    "utt_id": example.utt_id,
                    "rir_path": example.rir_path,
                    "noise_path": example.noise_path,
                    "snr_db": example.snr_db,
                    "delay_fa": example.delay_fa,
                    "gamma_mean": float(aux.get("gamma_mean", np.nan)),
                    "gamma_max": float(aux.get("gamma_max", np.nan)),
                }
                out.update(base_metrics)

                if pesq_pool is None:
                    attach_pesq_result(out, pesq_pair_wb(*pesq_args))
                    out["pesq_error"] = ""
                    all_rows.append(out)
                    print(
                        "[pesq] {method:10s} {condition:16s} idx={idx:5d} pesq={pesq:.3f} sisdri={sis:.2f}".format(
                            method=method,
                            condition=condition,
                            idx=int(manifest_index),
                            pesq=float(out["pesq_wb_mean"]),
                            sis=float(out["sisdri_mean"]),
                        )
                    )
                else:
                    future = pesq_pool.submit(pesq_pair_wb, *pesq_args)
                    pending_pesq[future] = out
                    drain_pesq_futures(pending_pesq, all_rows, block=False)
                    while len(pending_pesq) >= args.pesq_max_pending:
                        drain_pesq_futures(pending_pesq, all_rows, block=True)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    while pending_pesq:
        drain_pesq_futures(pending_pesq, all_rows, block=True)
    if pesq_pool is not None:
        pesq_pool.shutdown(wait=True)

    base_rows = pd.DataFrame(all_rows)
    if not base_rows.empty:
        base_rows = base_rows.sort_values(["method", "condition", "manifest_index"], kind="stable").reset_index(drop=True)
    per_utt = add_cabr_rows(base_rows)
    summary = summarize(per_utt)

    per_utt.to_csv(out_dir / "per_utt_pesq.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    write_markdown(summary, out_dir / "summary.md")

    print("\n[summary]")
    print(summary.to_string(index=False))
    print(f"\n[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
