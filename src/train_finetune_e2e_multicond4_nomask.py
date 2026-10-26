from __future__ import annotations

"""
train_finetune_e2e_multicond4_nomask.py
=======================================

用途
----
這是一支「不使用 SeverityConditionedMask」的四條件 fine-tuning 訓練程式。

它的目的不是取代現有主線，而是作為一個**乾淨的 no-mask ablation**：
在不修改舊檔案的前提下，回答下列研究問題：

    拿掉 severity-conditioned internal mask 之後，
    `both_mild` 是否會比較不差？
    severe 類條件的提升是否會隨之減弱？

這支程式以既有的 `train_finetune_e2e_multicond4.py` 為基底，保留：
- 四條件資料流程（rir_only_mild / rir_only_severe / both_mild / both_severe）
- image target / early target 設計
- PIT-SI-SDR 訓練目標
- macro-average dev 評估
- early stopping / checkpoint 儲存

但移除：
- SeverityConditionedMask
- alpha / beta 相關 internal mask refine
- 任何 backbone + sev_mask 的訓練耦合

因此本程式實際上是在做：

    pretrained ConvTasNet  -> 直接 fine-tune -> 輸出兩條分離語音

而不是：

    ConvTasNet + SeverityConditionedMask -> fine-tune

注意
----
1. 這支程式是 uniform multicond4 的 no-mask ablation，不是 mode-dependent-loss 版本。
2. eval 輸出的 alpha / beta 會自然是 NaN，因為模型中已不存在這些參數。
3. 若 `ckpt_init` 指向的是舊版含 `backbone.` / `sev_mask.` 的 checkpoint，
   本程式會自動只取 `backbone.` 相關權重來初始化 ConvTasNet。
"""

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from asteroid.models import ConvTasNet

from src.data_utils import (
    normalize_manifest_row,
    resolve_audio_path,
    make_item_rng,
    apply_linear_gain,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# ------------------------------------------------------------
# 四個主條件（與 thesis 主線一致）
# ------------------------------------------------------------
FOUR_MODES = [
    "rir_only_mild",
    "rir_only_severe",
    "both_mild",
    "both_severe",
]


# ------------------------------------------------------------
# 基本工具函式
# ------------------------------------------------------------
def set_seed(seed: int):
    """固定所有主要隨機種子，確保實驗盡可能可重現。"""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def load_mono(path: str, sr: int = 16000) -> np.ndarray:
    """
    讀取單聲道音檔。

    規則：
    - 若音檔是多聲道，直接平均成 mono。
    - 若取樣率不符，直接報錯（這支程式不做 resample）。
    - 將 NaN / inf 清乾淨，避免後續 loss 爆掉。
    """
    x, s = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if s != sr:
        raise RuntimeError(f"Unexpected sr={s} for {path}, expected {sr}")
    x = x.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x



def list_wavs(root: str) -> list[str]:
    """遞迴列出資料夾下所有 `.wav` 檔案。"""
    root_path = Path(root)
    if not root_path.exists():
        return []
    return sorted(str(p) for p in root_path.rglob("*.wav"))



def l2_normalize_rir(rir: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    對 RIR 做 L2 normalization。

    原因：
    - 不同房間 impulse response 的整體能量差異可能很大。
    - 若不做 normalization，模型可能學到的是 RIR 總能量尺度，而不是尾音結構。
    """
    rir = np.asarray(rir, dtype=np.float64)
    return (rir / (np.sqrt(np.sum(rir * rir)) + eps)).astype(np.float32)



def pick_noise_segment(noise_wav: str, length: int, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """
    從一條 noise wav 中隨機切出指定長度的 segment。

    若 noise 太短，會先重複拼接到足夠長，再隨機截取。
    """
    n = load_mono(noise_wav, sr=sr)
    if len(n) < length:
        rep = int(np.ceil(length / len(n)))
        n = np.tile(n, rep)
    start = int(rng.integers(0, len(n) - length + 1))
    return n[start : start + length]



def first_arrival_delay(h: np.ndarray, frac: float = 0.05, K: int = 3, thr_floor: float = 1e-6) -> int:
    """
    估計 RIR 的第一個到達點（first arrival）。

    做法：
    - 找出第一個連續 K 個 sample 都高於 threshold 的位置。
    - threshold 採 max(frac * peak, thr_floor)

    用途：
    - 後續用來切 `early RIR`，建立 early target。
    """
    h_abs = np.abs(h)
    if h_abs.size == 0:
        return 0

    max_val = float(np.max(h_abs))
    thr = max(frac * max_val, thr_floor)
    idx = np.flatnonzero(h_abs >= thr)
    if idx.size == 0:
        return 0

    if K <= 1:
        return int(idx[0])

    for i in idx:
        if i + K <= len(h_abs) and np.all(h_abs[i : i + K] >= thr):
            return int(i)
    return int(idx[0])



def crop_pair(x1: np.ndarray, x2: np.ndarray, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    對兩條語音做同步裁切 / 補零。

    規則：
    - 先對齊到相同長度（取較短者）。
    - 若長度 >= T，隨機裁一段長度 T。
    - 若長度 < T，則後面補零。
    """
    L = min(len(x1), len(x2))
    x1 = x1[:L]
    x2 = x2[:L]

    if L >= T:
        start = int(rng.integers(0, L - T + 1))
        return x1[start : start + T], x2[start : start + T]

    y1 = np.zeros(T, dtype=np.float32)
    y2 = np.zeros(T, dtype=np.float32)
    y1[:L] = x1
    y2[:L] = x2
    return y1, y2


# ------------------------------------------------------------
# SI-SDR / PIT 計算
# ------------------------------------------------------------
def si_sdr_torch(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    計算單一來源的 SI-SDR。

    這裡 est / ref shape 皆為 [B, T]。
    回傳 shape 為 [B]。
    """
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)

    ref_energy = torch.sum(ref * ref, dim=-1, keepdim=True) + eps
    scale = torch.sum(est * ref, dim=-1, keepdim=True) / ref_energy

    s_target = scale * ref
    e_noise = est - s_target

    num = torch.sum(s_target * s_target, dim=-1) + eps
    den = torch.sum(e_noise * e_noise, dim=-1) + eps
    return 10.0 * torch.log10(num / den)



def pit_pair_si_sdr_sum(est: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    兩說話者情境的 PIT SI-SDR。

    est/ref shape: [B, 2, T]

    會同時計算：
    - permutation 1: est1->ref1, est2->ref2
    - permutation 2: est1->ref2, est2->ref1

    回傳：
    - best_sum: 兩個 speaker 的最佳 SI-SDR 總和
    - best_perm: 0 表 permutation 1，1 表 permutation 2
    """
    s11 = si_sdr_torch(est[:, 0], ref[:, 0])
    s12 = si_sdr_torch(est[:, 0], ref[:, 1])
    s21 = si_sdr_torch(est[:, 1], ref[:, 0])
    s22 = si_sdr_torch(est[:, 1], ref[:, 1])

    p1 = s11 + s22
    p2 = s12 + s21

    best_perm = (p2 > p1).long()
    best_sum = torch.where(best_perm.bool(), p2, p1)
    return best_sum, best_perm


# ------------------------------------------------------------
# Dataset：四條件 on-the-fly 合成
# ------------------------------------------------------------
class MultiCond4Dataset(Dataset):
    """
    四條件 on-the-fly acoustic dataset。

    條件定義：
      1) rir_only_mild
      2) rir_only_severe
      3) both_mild
      4) both_severe

    輸入 mixture：
      - `rir_only_*` : 兩個 speaker 經 full RIR convolution 後相加
      - `both_*`     : 上述 mixture 再加上 noise

    supervision targets：
      - image target : s * h_full
      - early target : s * h_early

    此類別同時支援：
      - train：每次取樣可重新抽 mode / RIR / noise segment
      - dev：透過固定 mode_probs，建立 fixed-mode dev loader
    """

    def __init__(
        self,
        manifest_csv: str,
        mild_rir_dir: str,
        severe_rir_dir: str,
        segment_T: int,
        sr: int,
        noise_dir: str,
        snr_db: float,
        early_ms: float,
        fa_frac: float,
        fa_K: int,
        seed: int,
        split: str,
        cache_audio: bool = False,
        max_utts: int = 0,
        speech_roots: list[str] | None = None,
        mode_probs: list[float] | None = None,
    ):
        self.df = pd.read_csv(manifest_csv)
        if max_utts and max_utts > 0:
            self.df = self.df.head(int(max_utts)).reset_index(drop=True)

        # 將 manifest 每一列正規化成統一格式，避免不同 CSV schema 造成後續 if/else 混亂。
        self.rows = [normalize_manifest_row(r.to_dict()) for _, r in self.df.iterrows()]
        self.base_seed = int(seed)
        self.split = str(split)

        self.segment_T = int(segment_T)
        self.sr = int(sr)

        self.mild_rir_list = list_wavs(mild_rir_dir)
        self.severe_rir_list = list_wavs(severe_rir_dir)
        if len(self.mild_rir_list) == 0:
            raise RuntimeError(f"No RIR wav under mild_rir_dir={mild_rir_dir}")
        if len(self.severe_rir_list) == 0:
            raise RuntimeError(f"No RIR wav under severe_rir_dir={severe_rir_dir}")

        self.noise_dir = noise_dir
        self.noise_roots = [noise_dir] if noise_dir else []
        self.noise_list = list_wavs(noise_dir) if noise_dir else []
        self.snr_db = float(snr_db)

        self.early_len = int((float(early_ms) / 1000.0) * self.sr)
        self.fa_frac = float(fa_frac)
        self.fa_K = int(fa_K)

        self.cache_audio = bool(cache_audio)
        self._cache: dict[str, np.ndarray] = {}

        # 語音路徑解析時，優先找 flat 版，再找原本的 LibriSpeech 結構。
        self.source_roots = speech_roots or ["data/LibriSpeech_flat", "data/LibriSpeech"]

        if mode_probs is None:
            self.mode_probs = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        else:
            p = np.asarray(mode_probs, dtype=np.float64)
            if p.size != 4:
                raise ValueError("mode_probs must contain 4 values.")
            p = p / np.sum(p)
            self.mode_probs = p

    def __len__(self) -> int:
        return len(self.rows)

    def _load_cached(self, path: str) -> np.ndarray:
        """
        視設定決定是否啟用音檔 cache。

        cache_audio=True 時，重複被取用的 speech / RIR / noise 可避免反覆讀檔。
        """
        if not self.cache_audio:
            return load_mono(path, sr=self.sr)
        if path not in self._cache:
            self._cache[path] = load_mono(path, sr=self.sr)
        return self._cache[path]

    def _rng(self, idx: int, utt_id: str) -> np.random.Generator:
        """
        建立隨機數產生器。

        - train split：允許真正的隨機抽樣，增加資料多樣性。
        - dev split  ：固定成 item-level deterministic RNG，確保 dev 可重現。
        """
        if self.split == "train":
            return np.random.default_rng()
        return make_item_rng(self.base_seed, utt_id, idx)

    def _pick_mode(self, rng: np.random.Generator) -> str:
        mode_idx = int(rng.choice(len(FOUR_MODES), p=self.mode_probs))
        return FOUR_MODES[mode_idx]

    def _pick_rir(self, mode: str, rng: np.random.Generator) -> str:
        if "mild" in mode:
            return self.mild_rir_list[int(rng.integers(0, len(self.mild_rir_list)))]
        return self.severe_rir_list[int(rng.integers(0, len(self.severe_rir_list)))]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.rows[idx]
        utt_id = sample["utt_id"]
        rng = self._rng(idx, utt_id)
        mode = self._pick_mode(rng)

        # ----------------------------------------------------
        # 1) 讀入兩個 speaker，並先套 manifest 定義的線性 gain
        # ----------------------------------------------------
        s1_path = resolve_audio_path(sample["s1_path"], self.source_roots)
        s2_path = resolve_audio_path(sample["s2_path"], self.source_roots)

        s1 = apply_linear_gain(self._load_cached(s1_path), sample["s1_gain"]).astype(np.float32)
        s2 = apply_linear_gain(self._load_cached(s2_path), sample["s2_gain"]).astype(np.float32)

        # 對兩條 speaker 做同步裁切 / 補零，得到固定長度 segment。
        s1, s2 = crop_pair(s1, s2, self.segment_T, rng)

        # ----------------------------------------------------
        # 2) 依 mode 選 mild / severe RIR，建立 full reverberant image
        # ----------------------------------------------------
        rir_path = self._pick_rir(mode, rng)
        h = l2_normalize_rir(load_mono(rir_path, sr=self.sr))

        # full reverberant image target
        t1 = fftconvolve(s1, h, mode="full")[: self.segment_T].astype(np.float32)
        t2 = fftconvolve(s2, h, mode="full")[: self.segment_T].astype(np.float32)
        speech_rev = (t1 + t2).astype(np.float32)

        # ----------------------------------------------------
        # 3) 建立 early target
        # ----------------------------------------------------
        d_fa = first_arrival_delay(h, frac=self.fa_frac, K=self.fa_K, thr_floor=1e-6)
        cut = min(len(h), d_fa + self.early_len)
        h_early = h[:cut].astype(np.float32)

        t1e = fftconvolve(s1, h_early, mode="full")[: self.segment_T].astype(np.float32)
        t2e = fftconvolve(s2, h_early, mode="full")[: self.segment_T].astype(np.float32)

        # 初始 mixture 先設成 full reverberant speech mixture
        y = speech_rev.copy()

        # ----------------------------------------------------
        # 4) 若 mode 是 both_*，再加入 noise
        # ----------------------------------------------------
        if "both" in mode:
            if sample.get("noise_path", ""):
                # 若 manifest 已提供 noise_path / noise_gain，直接依據 manifest 設定加入 noise。
                noise_wav = resolve_audio_path(sample["noise_path"], self.noise_roots)
                nseg = pick_noise_segment(noise_wav, self.segment_T, rng, sr=self.sr).astype(np.float32)
                nseg = apply_linear_gain(nseg, sample.get("noise_gain", 1.0)).astype(np.float32)
                y = (y + nseg).astype(np.float32)
            elif self.noise_list:
                # 若 manifest 未提供 noise，則退而求其次從 noise_dir 隨機抽一段，
                # 再依 `snr_db` 做能量縮放。
                noise_wav = self.noise_list[int(rng.integers(0, len(self.noise_list)))]
                nseg = pick_noise_segment(noise_wav, self.segment_T, rng, sr=self.sr).astype(np.float32)
                Ps = float(np.mean(speech_rev**2) + 1e-8)
                Pn = float(np.mean(nseg**2) + 1e-8)
                alpha = float(np.sqrt(Ps / (Pn * (10.0 ** (self.snr_db / 10.0)))))
                y = (y + alpha * nseg).astype(np.float32)
            else:
                raise RuntimeError("both_* mode requires noise, but no noise source available.")

        return {
            "mix": torch.from_numpy(y),
            "img_ref": torch.stack([torch.from_numpy(t1), torch.from_numpy(t2)], dim=0),
            "early_ref": torch.stack([torch.from_numpy(t1e), torch.from_numpy(t2e)], dim=0),
            "utt_id": utt_id,
            "mode": mode,
        }


# ------------------------------------------------------------
# Model helpers：no-mask 版本只使用 pure ConvTasNet
# ------------------------------------------------------------
def _strip_backbone_only_state(state_dict: dict) -> dict:
    """
    將 checkpoint state_dict 轉成可直接載入 bare ConvTasNet 的形式。

    支援三種常見情況：
    1. 本來就是 bare ConvTasNet 權重（keys 直接對應 backbone）
    2. 舊版 checkpoint 以 `backbone.` 為前綴
    3. 舊版 checkpoint 同時包含 `sev_mask.`，本函式會自動忽略
    """
    keys = list(state_dict.keys())

    if any(k.startswith("backbone.") for k in keys):
        out = {}
        for k, v in state_dict.items():
            if k.startswith("backbone."):
                out[k[len("backbone.") :]] = v
        return out

    return state_dict



def build_model(model_id: str, device: str, ckpt_init: str | None = None) -> nn.Module:
    """
    建立 no-mask 模型。

    這裡模型永遠是 bare ConvTasNet，不會包 `SeverityConditionedMask`。
    若 `ckpt_init` 來自舊版含 sev_mask 的 checkpoint，也只會取 backbone 權重。
    """
    backbone = ConvTasNet.from_pretrained(model_id)

    if ckpt_init:
        obj = torch.load(ckpt_init, map_location="cpu")
        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        state = _strip_backbone_only_state(state)
        backbone.load_state_dict(state, strict=False)

    return backbone.to(device)



def set_trainable(model: nn.Module):
    """no-mask ablation 版本一律將整個 ConvTasNet 設為可訓練。"""
    for p in model.parameters():
        p.requires_grad = True



def forward_model(model: nn.Module, mix: torch.Tensor) -> tuple[torch.Tensor, None, dict]:
    """
    統一 forward 介面。

    舊版 masked 模型會回傳 `(est, base_est, aux)`；
    本版 pure ConvTasNet 只會回傳 `est`。

    為了讓後續 train / eval 程式碼結構保持簡潔，這裡統一包成：
        (est, None, {})
    """
    out = model(mix)
    if isinstance(out, tuple):
        est = out[0]
    else:
        est = out
    return est, None, {}


# ------------------------------------------------------------
# Evaluation helpers
# ------------------------------------------------------------
@torch.no_grad()
def eval_dev_fixed_mode(model: nn.Module, loader: DataLoader, device: str, w_img: float, w_early: float) -> dict:
    """
    在單一固定 mode 的 dev loader 上做評估。

    回傳：
    - img_s / early_s : 平均 source-level SI-SDR
    - img_i / early_i : 平均 improvement over mixture
    - alpha / beta    : no-mask 版本固定為 NaN
    - combined        : 用於 model selection 的綜合分數
    """
    model.eval()

    img_s_list = []
    early_s_list = []
    img_i_list = []
    early_i_list = []

    for batch in loader:
        mix = batch["mix"].to(device, non_blocking=True)
        img_ref = batch["img_ref"].to(device, non_blocking=True)
        early_ref = batch["early_ref"].to(device, non_blocking=True)

        est, _, _ = forward_model(model, mix)

        img_best, _ = pit_pair_si_sdr_sum(est, img_ref)
        early_best, _ = pit_pair_si_sdr_sum(est, early_ref)

        # 兩位 speaker 的平均 source-level SI-SDR
        img_s = img_best / 2.0
        early_s = early_best / 2.0

        # 以 mixture 本身作為未處理 baseline，計算 improvement
        mix2 = torch.stack([mix, mix], dim=1)
        mix_img_best, _ = pit_pair_si_sdr_sum(mix2, img_ref)
        mix_early_best, _ = pit_pair_si_sdr_sum(mix2, early_ref)

        img_i = (img_best - mix_img_best) / 2.0
        early_i = (early_best - mix_early_best) / 2.0

        img_s_list.append(float(img_s.mean().item()))
        early_s_list.append(float(early_s.mean().item()))
        img_i_list.append(float(img_i.mean().item()))
        early_i_list.append(float(early_i.mean().item()))

    out = {
        "img_s": float(np.mean(img_s_list)) if img_s_list else np.nan,
        "early_s": float(np.mean(early_s_list)) if early_s_list else np.nan,
        "img_i": float(np.mean(img_i_list)) if img_i_list else np.nan,
        "early_i": float(np.mean(early_i_list)) if early_i_list else np.nan,
        # no-mask ablation 沒有 alpha / beta
        "alpha": float("nan"),
        "beta": float("nan"),
    }
    out["combined"] = (w_img * out["img_i"] + w_early * out["early_i"]) / (w_img + w_early)
    return out


@torch.no_grad()
def eval_dev_macro(model: nn.Module, loaders: Dict[str, DataLoader], device: str, w_img: float, w_early: float) -> tuple[dict, dict]:
    """
    對四個固定 mode 的 dev loaders 分別評估，再做 macro-average。

    這是 uniform multicond4 的核心 model-selection 指標。
    """
    per_mode = {mode: eval_dev_fixed_mode(model, loader, device, w_img, w_early) for mode, loader in loaders.items()}

    macro = {}
    for key in ["img_s", "early_s", "img_i", "early_i", "alpha", "beta", "combined"]:
        vals = [per_mode[m][key] for m in FOUR_MODES]
        macro[key] = float(np.mean(vals))
    return macro, per_mode


@dataclass
class EarlyStopper:
    """簡單 early stopping：持續若干次沒有超過 best+min_delta 就停止。"""

    patience: int
    min_delta: float = 0.0
    best: float = -1e9
    bad_count: int = 0

    def step(self, value: float) -> bool:
        improved = value > (self.best + self.min_delta)
        if improved:
            self.best = value
            self.bad_count = 0
        else:
            self.bad_count += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_count >= self.patience



def save_ckpt(path: str, model: nn.Module, step: int, best_combined: float, args):
    """儲存 checkpoint 與必要 metadata。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "state_dict": model.state_dict(),
        "step": step,
        "best_combined": best_combined,
        "args": vars(args),
    }
    torch.save(obj, path)


# ------------------------------------------------------------
# Main training loop
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    # ------------------------------
    # 資料與條件設定
    # ------------------------------
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--dev_manifest", required=True)
    ap.add_argument("--mild_rir_dir", required=True)
    ap.add_argument("--severe_rir_dir", required=True)
    ap.add_argument("--noise_dir", required=True)

    ap.add_argument("--snr_db", type=float, default=10.0)
    ap.add_argument("--early_ms", type=float, default=50.0)
    ap.add_argument("--fa_frac", type=float, default=0.05)
    ap.add_argument("--fa_K", type=int, default=3)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--segment_sec", type=float, default=3.0)

    # ------------------------------
    # 訓練超參數
    # ------------------------------
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min_delta", type=float, default=1e-4)

    # ------------------------------
    # loss 權重
    # ------------------------------
    ap.add_argument("--w_img", type=float, default=1.0)
    ap.add_argument("--w_early", type=float, default=0.5)

    # 四模式 train sampling 機率（uniform 預設 0.25,0.25,0.25,0.25）
    ap.add_argument(
        "--mode_probs",
        default="0.25,0.25,0.25,0.25",
        help="probabilities for rir_only_mild,rir_only_severe,both_mild,both_severe",
    )

    # ------------------------------
    # 模型與 runtime 設定
    # ------------------------------
    ap.add_argument("--model_id", default="JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k")
    ap.add_argument("--ckpt_init", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--cache_audio", action="store_true")
    ap.add_argument("--train_max_utts", type=int, default=0)
    ap.add_argument("--dev_max_utts", type=int, default=100)
    ap.add_argument("--speech_root", default="data/LibriSpeech")
    ap.add_argument("--speech_flat_root", default="data/LibriSpeech_flat")
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    # --------------------------------------------------------
    # 1) 基本初始化
    # --------------------------------------------------------
    set_seed(args.seed)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = args.device
    else:
        device = "cpu"

    segment_T = int(round(args.segment_sec * args.sr))
    mode_probs = [float(x.strip()) for x in args.mode_probs.split(",")]
    if len(mode_probs) != 4:
        raise ValueError("--mode_probs must contain 4 comma-separated values.")

    speech_roots = [args.speech_flat_root, args.speech_root]

    # --------------------------------------------------------
    # 2) 建立 train dataset / loader
    # --------------------------------------------------------
    train_ds = MultiCond4Dataset(
        manifest_csv=args.train_manifest,
        mild_rir_dir=args.mild_rir_dir,
        severe_rir_dir=args.severe_rir_dir,
        segment_T=segment_T,
        sr=args.sr,
        noise_dir=args.noise_dir,
        snr_db=args.snr_db,
        early_ms=args.early_ms,
        fa_frac=args.fa_frac,
        fa_K=args.fa_K,
        seed=args.seed,
        split="train",
        cache_audio=args.cache_audio,
        max_utts=args.train_max_utts,
        speech_roots=speech_roots,
        mode_probs=mode_probs,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=True,
    )

    # --------------------------------------------------------
    # 3) 建立四個固定 mode 的 dev loaders
    # --------------------------------------------------------
    dev_loaders: dict[str, DataLoader] = {}
    for mode in FOUR_MODES:
        dev_ds = MultiCond4Dataset(
            manifest_csv=args.dev_manifest,
            mild_rir_dir=args.mild_rir_dir,
            severe_rir_dir=args.severe_rir_dir,
            segment_T=segment_T,
            sr=args.sr,
            noise_dir=args.noise_dir,
            snr_db=args.snr_db,
            early_ms=args.early_ms,
            fa_frac=args.fa_frac,
            fa_K=args.fa_K,
            seed=args.seed,
            split=f"dev_{mode}",
            cache_audio=args.cache_audio,
            max_utts=args.dev_max_utts,
            speech_roots=speech_roots,
            mode_probs=[1.0 if m == mode else 0.0 for m in FOUR_MODES],
        )
        dev_loaders[mode] = DataLoader(
            dev_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.startswith("cuda"),
            drop_last=False,
        )

    # --------------------------------------------------------
    # 4) 建立 pure ConvTasNet 模型（no-mask）
    # --------------------------------------------------------
    model = build_model(args.model_id, device=device, ckpt_init=args.ckpt_init)
    set_trainable(model)

    optim = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.startswith("cuda")))
    stopper = EarlyStopper(patience=args.patience, min_delta=args.min_delta)

    global_step = 0
    best_combined = -1e9
    last_log_t = time.time()
    train_iter = iter(train_loader)

    if tqdm is not None:
        pbar = tqdm(total=args.max_steps, dynamic_ncols=True)
    else:
        pbar = None

    optim.zero_grad(set_to_none=True)

    # --------------------------------------------------------
    # 5) 主訓練迴圈
    # --------------------------------------------------------
    while global_step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        mix = batch["mix"].to(device, non_blocking=True)
        img_ref = batch["img_ref"].to(device, non_blocking=True)
        early_ref = batch["early_ref"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=bool(args.amp and device.startswith("cuda"))):
            est, _, aux = forward_model(model, mix)

            img_best, _ = pit_pair_si_sdr_sum(est, img_ref)
            early_best, _ = pit_pair_si_sdr_sum(est, early_ref)

            # 目標是 maximize SI-SDR，因此 loss 取負號。
            loss_img = -img_best.mean() / 2.0
            loss_early = -early_best.mean() / 2.0
            loss = args.w_img * loss_img + args.w_early * loss_early
            loss_to_backward = loss / max(1, args.grad_accum)

        scaler.scale(loss_to_backward).backward()
        global_step += 1

        if (global_step % args.grad_accum == 0) or (global_step == args.max_steps):
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)

        # no-mask 版本沒有 alpha / beta，顯示為 NaN 即可。
        alpha_val = float("nan")
        beta_val = float("nan")

        if pbar is not None:
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.3f}",
                    "w_img": args.w_img,
                    "w_early": args.w_early,
                    "alpha": "nan",
                    "beta": "nan",
                }
            )
            pbar.update(1)
        elif (global_step % 10) == 0:
            dt = max(1e-6, time.time() - last_log_t)
            sps = 10.0 / dt
            print(
                f"[train] step={global_step}/{args.max_steps} "
                f"loss={loss.item():.3f} alpha={alpha_val} beta={beta_val} steps/s={sps:.2f}"
            )
            last_log_t = time.time()

        # ----------------------------------------------------
        # 6) 週期性存檔
        # ----------------------------------------------------
        if args.save_every and args.save_every > 0 and (global_step % args.save_every == 0):
            periodic_path = str(Path(args.save).with_suffix("")) + f"_step{global_step}.pt"
            save_ckpt(periodic_path, model, global_step, best_combined, args)

        # ----------------------------------------------------
        # 7) dev 評估 + early stopping
        # ----------------------------------------------------
        if global_step % args.eval_every == 0:
            macro, per_mode = eval_dev_macro(model, dev_loaders, device, args.w_img, args.w_early)
            print(
                f"[dev] step={global_step} macro_combined={macro['combined']:.3f} "
                f"img_i={macro['img_i']:.3f} early_i={macro['early_i']:.3f} "
                f"img_s={macro['img_s']:.3f} early_s={macro['early_s']:.3f} "
                f"alpha={macro['alpha']:.3f} beta={macro['beta']:.3f} "
                f"| best={stopper.best:.3f} bad={stopper.bad_count}/{stopper.patience}"
            )
            for mode in FOUR_MODES:
                s = per_mode[mode]
                print(
                    f"    [{mode}] combined={s['combined']:.3f} "
                    f"img_i={s['img_i']:.3f} early_i={s['early_i']:.3f} "
                    f"img_s={s['img_s']:.3f} early_s={s['early_s']:.3f}"
                )

            improved = stopper.step(macro["combined"])
            if improved:
                best_combined = stopper.best
                save_ckpt(args.save, model, global_step, best_combined, args)
                print(f"[save] best -> {args.save}")
            elif stopper.should_stop:
                print("[early_stop] stopping due to no improvement.")
                break

            model.train()

    if pbar is not None:
        pbar.close()

    print(f"[done] best_macro_combined={best_combined:.3f} ckpt={args.save}")


if __name__ == "__main__":
    main()
