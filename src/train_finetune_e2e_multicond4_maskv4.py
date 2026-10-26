
# src/train_finetune_e2e_multicond4_maskv4.py
# ============================================================
# Four-condition uniform fine-tuning with MaskV4.
# ============================================================
# 目的：
#   - 與 train_finetune_e2e_multicond4_nomask.py 使用相同資料流程與 loss 架構
#   - 只在模型端加入 UniversalGateMaskV4（customized mask, bounded residual correction）
#   - 訓練期 dev 使用 PIT-SI-SDR improvement proxy（img/early/combined），加上 gamma 監控
#
# 注意：
#   - STOI / dry_FA / dry_peak 等「完整指標」是 offline eval（run_sep_eval_rir*.py）才計算
#   - 本檔只做訓練與快速 dev 指標（省時間、避免每 200 step 跑 STOI 卡死）
#
# 輸出：
#   - --save 會存一個 .pt checkpoint（包含 backbone + mask 參數）
# ============================================================
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from asteroid.models import ConvTasNet

# 為了確保「資料與 PIT-SI-SDR」完全一致，直接重用 no-mask 腳本的實作。
from src.train_finetune_e2e_multicond4_nomask import (
    FOUR_MODES,
    MultiCond4Dataset,
    pit_pair_si_sdr_sum,
    set_seed,
)

from src.severity_mask_v4 import UniversalGateMaskV4, V4Config


# ------------------------------------------------------------
# Model wrapper: ConvTasNet + V4 mask
# ------------------------------------------------------------
class SepWithMaskV4(nn.Module):
    """
    Wrapper 目的：
      - 保持與既有 masked 版本類似的 forward 介面：return (est, base_est, aux)
      - aux 會包含 gamma_mean/gamma_max 等監控資訊
    """

    def __init__(self, backbone: nn.Module, v4_cfg: V4Config):
        super().__init__()
        self.backbone = backbone
        # 推斷 latent channels（非常重要）：不同 asteroid 版本 encoder 可能不是 nn.Conv1d
        # 目標：取得 encoder 輸出 feature 的 channel 維度 C（對應 latent_feat 的 (B,C,L) 裡的 C）
        enc = getattr(backbone, "encoder", None)
        if enc is None:
            raise RuntimeError("ConvTasNet backbone has no attribute 'encoder'.")

        latent_ch = getattr(enc, "out_channels", None)

        # (1) encoder 內部通常含有 Conv1d，直接找第一個 Conv1d 取 out_channels
        if latent_ch is None:
            conv1 = None
            for m in enc.modules():
                if isinstance(m, nn.Conv1d):
                    conv1 = m
                    break
            if conv1 is not None:
                latent_ch = int(conv1.out_channels)

        # (2) 最後 fallback：跑一次「足夠長」的 dummy forward，避免把 L 誤判成 C
        if latent_ch is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 1, 64000)  # 長度夠長 -> 通常 L > C，較不會誤判
                out = enc(dummy)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                if out.dim() != 3:
                    raise RuntimeError(f"encoder(dummy) must return 3D tensor, got shape={tuple(out.shape)}")
                # out shape could be (B,C,L) or (B,L,C)
                C1, C2 = int(out.shape[1]), int(out.shape[2])
                latent_ch = min(C1, C2)  # dummy 很長時，較小者通常是 channel

        latent_ch = int(latent_ch)
        self.latent_channels = latent_ch
        self.mask = UniversalGateMaskV4(latent_channels=latent_ch, cfg=v4_cfg)


    def forward(self, mix: torch.Tensor):
        # 1) base separation (B,2,T)
        base_est = self.backbone(mix)
        # 2) latent feature (B,C,L)
        latent = self.backbone.encoder(mix.unsqueeze(1))
        if isinstance(latent, (tuple, list)):
            latent = latent[0]
        # 確保 latent 為 (B,C,L)
        if latent.dim() != 3:
            raise RuntimeError(f"encoder output must be 3D (B,C,L), got shape={tuple(latent.shape)}")
        if latent.shape[1] != self.latent_channels and latent.shape[2] == self.latent_channels:
            latent = latent.transpose(1, 2)
        # 3) bounded correction
        est, aux = self.mask(mix, base_est, latent_feat=latent, return_aux=True)
        return est, base_est, aux


def build_model(model_id: str, device: str, ckpt_init: Optional[str], v4_cfg: V4Config) -> nn.Module:
    """
    建立 V4 訓練模型。

    ckpt_init（可選）：
      - 若提供 no-mask ckpt，可用來初始化 backbone（更穩定）
      - 若不提供，從 HuggingFace model_id 預訓練權重開始
    """
    backbone = ConvTasNet.from_pretrained(model_id)

    if ckpt_init:
        obj = torch.load(ckpt_init, map_location="cpu")
        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        keys = list(state.keys())

        # 兼容：若 ckpt 是 wrapper，可能有 backbone. 前綴
        if any(k.startswith("backbone.") for k in keys):
            stripped = {k[len("backbone.") :]: v for k, v in state.items() if k.startswith("backbone.")}
            backbone.load_state_dict(stripped, strict=False)
        else:
            backbone.load_state_dict(state, strict=False)

    model = SepWithMaskV4(backbone, v4_cfg).to(device)
    return model


def set_trainable(model: SepWithMaskV4, freeze_backbone: bool):
    """先 freeze backbone 以保護 no-mask 底盤，之後再解凍。"""
    for p in model.mask.parameters():
        p.requires_grad = True
    for p in model.backbone.parameters():
        p.requires_grad = (not freeze_backbone)


def save_ckpt(path: str, model: nn.Module, step: int, best_combined: float, args):
    """儲存 checkpoint（包含 wrapper 全部參數）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "state_dict": model.state_dict(),
        "step": int(step),
        "best_combined": float(best_combined),
        "args": vars(args),
    }
    torch.save(obj, path)


# ------------------------------------------------------------
# Dev evaluation (fast proxy)
# ------------------------------------------------------------
@torch.no_grad()
def eval_dev_fixed_mode(model: nn.Module, loader: DataLoader, device: str, w_img: float, w_early: float) -> dict:
    """
    固定 mode dev 評估：
      - img_s / early_s : source-level SI-SDR
      - img_i / early_i : improvement over mixture baseline
      - gamma_mean / gamma_max : V4 行為監控
      - combined : model selection score
    """
    model.eval()

    img_s_list, early_s_list, img_i_list, early_i_list = [], [], [], []
    g_mean_list, g_max_list = [], []

    for batch in loader:
        mix = batch["mix"].to(device, non_blocking=True)
        img_ref = batch["img_ref"].to(device, non_blocking=True)
        early_ref = batch["early_ref"].to(device, non_blocking=True)

        est, _, aux = model(mix)

        img_best, _ = pit_pair_si_sdr_sum(est, img_ref)
        early_best, _ = pit_pair_si_sdr_sum(est, early_ref)

        img_s = img_best / 2.0
        early_s = early_best / 2.0

        mix2 = torch.stack([mix, mix], dim=1)
        mix_img_best, _ = pit_pair_si_sdr_sum(mix2, img_ref)
        mix_early_best, _ = pit_pair_si_sdr_sum(mix2, early_ref)

        img_i = (img_best - mix_img_best) / 2.0
        early_i = (early_best - mix_early_best) / 2.0

        img_s_list.append(float(img_s.mean().item()))
        early_s_list.append(float(early_s.mean().item()))
        img_i_list.append(float(img_i.mean().item()))
        early_i_list.append(float(early_i.mean().item()))

        if isinstance(aux, dict) and torch.is_tensor(aux.get("gamma_mean", None)):
            g_mean_list.append(float(aux["gamma_mean"].mean().item()))
        if isinstance(aux, dict) and torch.is_tensor(aux.get("gamma_max", None)):
            g_max_list.append(float(aux["gamma_max"].mean().item()))

    out = {
        "img_s": float(np.mean(img_s_list)) if img_s_list else np.nan,
        "early_s": float(np.mean(early_s_list)) if early_s_list else np.nan,
        "img_i": float(np.mean(img_i_list)) if img_i_list else np.nan,
        "early_i": float(np.mean(early_i_list)) if early_i_list else np.nan,
        "gamma_mean": float(np.mean(g_mean_list)) if g_mean_list else np.nan,
        "gamma_max": float(np.mean(g_max_list)) if g_max_list else np.nan,
    }
    out["combined"] = (w_img * out["img_i"] + w_early * out["early_i"]) / (w_img + w_early)
    return out


@torch.no_grad()
def eval_dev_macro(model: nn.Module, loaders: Dict[str, DataLoader], device: str, w_img: float, w_early: float) -> Tuple[dict, dict]:
    per_mode = {m: eval_dev_fixed_mode(model, loaders[m], device, w_img, w_early) for m in FOUR_MODES}
    macro = {k: float(np.mean([per_mode[m][k] for m in FOUR_MODES])) for k in ["img_s","early_s","img_i","early_i","gamma_mean","gamma_max","combined"]}
    return macro, per_mode


# ------------------------------------------------------------
# Early stopping
# ------------------------------------------------------------
@dataclass
class EarlyStopper:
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


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    # data
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--dev_manifest", required=True)
    ap.add_argument("--mild_rir_dir", required=True)
    ap.add_argument("--severe_rir_dir", required=True)
    ap.add_argument("--noise_dir", required=True)
    ap.add_argument("--speech_root", default="data/LibriSpeech")
    ap.add_argument("--speech_flat_root", default="data/LibriSpeech_flat")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--segment_sec", type=float, default=3.0)
    ap.add_argument("--snr_db", type=float, default=10.0)
    ap.add_argument("--early_ms", type=float, default=50.0)
    ap.add_argument("--fa_frac", type=float, default=0.05)
    ap.add_argument("--fa_K", type=int, default=3)
    ap.add_argument("--cache_audio", action="store_true")
    ap.add_argument("--train_max_utts", type=int, default=0)
    ap.add_argument("--dev_max_utts", type=int, default=100)
    ap.add_argument("--mode_probs", default="0.25,0.25,0.25,0.25")

    # optim
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min_delta", type=float, default=0.0)

    # loss weights (same structure as nomask)
    ap.add_argument("--w_img", type=float, default=1.0)
    ap.add_argument("--w_early", type=float, default=0.5)

    # V4 cfg
    ap.add_argument("--gamma_max", type=float, default=0.25)
    ap.add_argument("--gate_bias_init", type=float, default=-4.0)
    ap.add_argument("--detach_q", action="store_true")

    # runtime
    ap.add_argument("--model_id", default="JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k")
    ap.add_argument("--ckpt_init", default=None)
    ap.add_argument("--save", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--freeze_backbone_steps", type=int, default=300)

    args = ap.parse_args()
    device = args.device

    set_seed(args.seed)

    mode_probs = [float(x) for x in str(args.mode_probs).split(",")]
    if len(mode_probs) != 4:
        raise ValueError("--mode_probs must have 4 values.")
    s = float(sum(mode_probs))
    mode_probs = [p / s for p in mode_probs]

    segment_T = int(args.segment_sec * args.sr)
    speech_roots = [args.speech_flat_root, args.speech_root]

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

    dev_loaders: Dict[str, DataLoader] = {}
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

    v4_cfg = V4Config(
        gamma_max=float(args.gamma_max),
        gate_bias_init=float(args.gate_bias_init),
        detach_q=bool(args.detach_q),
    )

    model = build_model(args.model_id, device, args.ckpt_init, v4_cfg)
    set_trainable(model, freeze_backbone=True)

    optim = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.startswith("cuda")))
    stopper = EarlyStopper(patience=args.patience, min_delta=args.min_delta)

    global_step = 0
    best_combined = -1e9
    train_iter = iter(train_loader)

    optim.zero_grad(set_to_none=True)
    t0 = time.time()

    while global_step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        if global_step == int(args.freeze_backbone_steps):
            set_trainable(model, freeze_backbone=False)
            optim = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
            optim.zero_grad(set_to_none=True)
            print(f"[info] backbone unfrozen at step={global_step}")

        mix = batch["mix"].to(device, non_blocking=True)
        img_ref = batch["img_ref"].to(device, non_blocking=True)
        early_ref = batch["early_ref"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=bool(args.amp and device.startswith("cuda"))):
            est, _, _ = model(mix)
            img_best, _ = pit_pair_si_sdr_sum(est, img_ref)
            early_best, _ = pit_pair_si_sdr_sum(est, early_ref)

            loss_img = -img_best.mean() / 2.0
            loss_early = -early_best.mean() / 2.0
            loss = args.w_img * loss_img + args.w_early * loss_early
            loss_to_backward = loss / max(1, args.grad_accum)

        if not torch.isfinite(loss_to_backward):
            print(f"[error] non-finite loss at step={global_step}: {loss.item()}")
            break

        scaler.scale(loss_to_backward).backward()
        global_step += 1

        if (global_step % args.grad_accum == 0) or (global_step == args.max_steps):
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)

        if (global_step % args.eval_every == 0) or (global_step == args.max_steps):
            macro, per_mode = eval_dev_macro(model, dev_loaders, device, args.w_img, args.w_early)
            improved = stopper.step(macro["combined"])

            print(
                f"[dev] step={global_step} macro_combined={macro['combined']:.3f} "
                f"img_i={macro['img_i']:.3f} early_i={macro['early_i']:.3f} "
                f"img_s={macro['img_s']:.3f} early_s={macro['early_s']:.3f} "
                f"gamma_mean={macro['gamma_mean']:.4f} gamma_max={macro['gamma_max']:.4f} "
                f"| best={stopper.best:.3f} bad={stopper.bad_count}/{stopper.patience}"
            )
            for m in FOUR_MODES:
                d = per_mode[m]
                print(
                    f"    [{m}] combined={d['combined']:.3f} img_i={d['img_i']:.3f} early_i={d['early_i']:.3f} "
                    f"img_s={d['img_s']:.3f} early_s={d['early_s']:.3f} "
                    f"gamma_mean={d['gamma_mean']:.4f} gamma_max={d['gamma_max']:.4f}"
                )

            if improved and macro["combined"] > best_combined:
                best_combined = macro["combined"]
                save_ckpt(args.save, model, global_step, best_combined, args)
                print(f"[save] best -> {args.save}")

            if stopper.should_stop:
                print("[early_stop] stopping due to no improvement.")
                break

    dt = time.time() - t0
    print(f"[done] best_macro_combined={best_combined:.3f} save={args.save} time={dt:.1f}s")


if __name__ == "__main__":
    main()
