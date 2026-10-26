from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np


def detect_manifest_type(fieldnames):
    f = set(fieldnames)

    if {"mixture_ID", "source_1_path", "source_1_gain",
        "source_2_path", "source_2_gain"}.issubset(f):
        return "librimix"

    if {"utt_id", "s1_path", "s2_path"}.issubset(f):
        return "resolved"

    if {"utt_id", "mixture_path"}.issubset(f):
        return "legacy_mixture"

    raise ValueError(f"Unsupported manifest format: {fieldnames}")


def normalize_manifest_row(row):
    # LibriMix csv
    if "mixture_ID" in row and "source_1_path" in row:
        return {
            "utt_id": str(row["mixture_ID"]),
            "s1_path": str(row["source_1_path"]),
            "s2_path": str(row["source_2_path"]),
            "s1_gain": float(row.get("source_1_gain", 1.0)),
            "s2_gain": float(row.get("source_2_gain", 1.0)),
            "noise_path": str(row.get("noise_path", "")),
            "noise_gain": float(row.get("noise_gain", 1.0) or 1.0),
            "mixture_path": str(row.get("mixture_path", "")),
        }

    # resolved manifest
    if "utt_id" in row and "s1_path" in row and "s2_path" in row:
        return {
            "utt_id": str(row["utt_id"]),
            "s1_path": str(row["s1_path"]),
            "s2_path": str(row["s2_path"]),
            "s1_gain": float(row.get("s1_gain", 1.0) or 1.0),
            "s2_gain": float(row.get("s2_gain", 1.0) or 1.0),
            "noise_path": str(row.get("noise_path", "")),
            "noise_gain": float(row.get("noise_gain", 1.0) or 1.0),
            "mixture_path": str(row.get("mixture_path", "")),
        }

    # legacy
    if "utt_id" in row and "mixture_path" in row:
        return {
            "utt_id": str(row["utt_id"]),
            "s1_path": str(row.get("s1_path", "")),
            "s2_path": str(row.get("s2_path", "")),
            "s1_gain": float(row.get("s1_gain", 1.0) or 1.0),
            "s2_gain": float(row.get("s2_gain", 1.0) or 1.0),
            "noise_path": str(row.get("noise_path", "")),
            "noise_gain": float(row.get("noise_gain", 1.0) or 1.0),
            "mixture_path": str(row["mixture_path"]),
        }

    raise ValueError(f"Cannot normalize row keys={list(row.keys())}")


def resolve_audio_path(rel_or_abs: str, roots: list[str | Path]) -> str:
    p = Path(rel_or_abs)

    # 1) absolute path or directly existing path
    if p.is_file():
        return str(p)

    tried = []

    # 2) try root / original relative path
    for r in roots:
        r = Path(r)
        cand = r / rel_or_abs
        tried.append(str(cand))
        if cand.is_file():
            return str(cand)

    # 3) fallback: try basename only (for flat symlink layout)
    base = p.name
    for r in roots:
        r = Path(r)
        cand = r / base
        tried.append(str(cand))
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        f"Cannot resolve path: {rel_or_abs}\n"
        f"Tried:\n" + "\n".join(tried)
    )


def make_item_rng(base_seed: int, utt_id: str, idx: int) -> np.random.Generator:
    key = f"{base_seed}|{utt_id}|{idx}".encode("utf-8")
    h = hashlib.md5(key).hexdigest()
    seed = int(h[:8], 16)
    return np.random.default_rng(seed)


def apply_linear_gain(x, g: float):
    return x * float(g)