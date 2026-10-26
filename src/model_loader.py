# src/model_loader.py
"""
Shared model loading + inference helpers.

Goal:
  - Keep baseline / proposed / finetuned evaluation consistent across scripts.
  - Avoid duplicating model_id selection, input normalization, ckpt loading.

This module is intentionally lightweight: no training loop here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch

try:
    from asteroid.models import ConvTasNet
except Exception:
    ConvTasNet = None


# -----------------------------
# Basic signal utils
# -----------------------------
def _rms(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))


def match_rms(ref: np.ndarray, x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    ref_rms = _rms(ref, eps)
    x_rms = _rms(x, eps)
    return x * (ref_rms / (x_rms + eps))


# -----------------------------
# Model id selection / loading
# -----------------------------
def choose_convtasnet_id(use_noise: bool, model_id: Optional[str] = None) -> str:
    if model_id:
        return model_id
    return (
        "JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k"
        if use_noise
        else "JorisCos/ConvTasNet_Libri2Mix_sepclean_16k"
    )


def load_convtasnet(model_id: str, device: str = "cuda"):
    if ConvTasNet is None:
        raise RuntimeError("asteroid is not available; cannot load ConvTasNet")
    model = ConvTasNet.from_pretrained(model_id).to(device).eval()
    return model


def load_checkpoint_into(model, ckpt_path: str, strict: bool = True) -> None:
    """
    Supports either:
      - raw state_dict
      - dict with key 'state_dict'
    """
    obj = torch.load(str(ckpt_path), map_location="cpu")
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    model.load_state_dict(state, strict=strict)


# -----------------------------
# Inference helpers (match run_sep_eval_rir.py behavior)
# -----------------------------
def infer_with_norm(
    model,
    y: np.ndarray,
    device: str = "cuda",
    mode: str = "rms",
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize mixture before inference to stabilize model output scale.
    mode:
      - "none": no normalization
      - "rms" : divide by RMS
      - "peak": divide by peak

    Return est1, est2 (same length as y), float32 numpy.
    """
    y = np.asarray(y, dtype=np.float32)

    if mode == "none":
        y_in = y
        scale_back = 1.0
    elif mode == "peak":
        scale_back = float(np.max(np.abs(y)) + eps)
        y_in = y / scale_back
    else:  # default "rms"
        scale_back = float(_rms(y) + eps)
        y_in = y / scale_back

    mix_t = torch.from_numpy(y_in)[None, :].to(device)
    with torch.no_grad():
        est = model(mix_t).squeeze(0).detach().cpu().numpy()  # [2, T]

    est1 = (est[0] * scale_back).astype(np.float32)
    est2 = (est[1] * scale_back).astype(np.float32)
    return est1, est2


@dataclass
class RefineCfg:
    enabled: bool = False
    p: float = 1.0
    gamma: float = 1.0
    noise_beta: float = 0.0
    lam: float = 1.0          # blend
    rms_match: bool = False   # match RMS to pre-refine est
    n_fft: int = 512
    hop: int = 128
    win: int = 512
    sr: int = 16000


def apply_refine_pipeline(
    mix: np.ndarray,
    est1: np.ndarray,
    est2: np.ndarray,
    cfg: RefineCfg,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply refine + blend + optional RMS match + final safety scaling
    (same logic style as your run_sep_eval_rir.py).
    """
    if not cfg.enabled:
        return est1.astype(np.float32), est2.astype(np.float32)

    # import lazily (only when refine enabled)
    from src.mask_refine import mix_consistent_refine

    mix = np.asarray(mix, dtype=np.float32)
    est1 = np.asarray(est1, dtype=np.float32)
    est2 = np.asarray(est2, dtype=np.float32)

    e1_before = est1.copy()
    e2_before = est2.copy()

    ref1, ref2 = mix_consistent_refine(
        mix, est1, est2,
        sr=cfg.sr, n_fft=cfg.n_fft, hop=cfg.hop, win=cfg.win,
        p=float(cfg.p),
        gamma=float(cfg.gamma),
        noise_beta=float(cfg.noise_beta),
    )

    lam = max(0.0, min(1.0, float(cfg.lam)))
    est1 = ((1.0 - lam) * est1 + lam * ref1).astype(np.float32)
    est2 = ((1.0 - lam) * est2 + lam * ref2).astype(np.float32)

    if cfg.rms_match:
        est1 = match_rms(e1_before, est1).astype(np.float32)
        est2 = match_rms(e2_before, est2).astype(np.float32)

    # final safety scaling (same idea as your eval script)
    mix_rms = _rms(mix)
    est_pair_rms = max(_rms(est1), _rms(est2), 1e-8)
    scale = mix_rms / est_pair_rms
    est1 = (est1 * scale).astype(np.float32)
    est2 = (est2 * scale).astype(np.float32)

    return est1, est2