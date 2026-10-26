"""
severity_mask_v4.py

目的
----
提供一個「保守型 (conservative)」的 customized mask / refine 模組 (V4)：
- 以 no-mask backbone 的 base_est 為主體，不直接重算整張 aggressive mask
- 用 latent feature (例如 Conv-TasNet encoder latent) 產生 frame-wise gate: gamma_t
- 只把 mixture residual 的一小部分分配回兩個 speaker (bounded residual redistribution)
- mild / both_mild 時理論上可以學到 gamma 很小 => 幾乎等同 no-mask
- severe / both_severe 時 gamma 可以稍大 => 允許做一些 correction
- 全程避免使用 V1 的 (A1^alpha + A2^alpha + beta*An^alpha) 分母競爭式設計

輸入/輸出
---------
forward(mix, base_est, latent_feat, return_aux=True)

mix:
    shape = (B, T) 的 mixture waveform
base_est:
    shape = (B, 2, T) 的 backbone 分離結果 (no-mask output)
latent_feat:
    shape = (B, C, L) 的 encoder latent feature (時間長度 L 通常比 T 短)

output:
    est: shape = (B, 2, T) 的 refined estimate
    aux (optional): dict，包含 gamma、corr_ratio 等監控指標

注意
----
1) 本模組的核心是「gamma gate + 小幅 residual correction」，而非重算 mask。
2) gamma_t 會被硬限制在 [0, gamma_max]，避免暴衝傷害 mild 條件。
3) residual 分配比例 q1/q2 先用 deterministic 的 base_est 幅度比例，穩定且可控。
   若日後需要更強表達能力，再考慮加入 learned assign head。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class V4Config:
    """V4 模組超參數設定"""

    gamma_max: float = 0.20        # gamma 的上限，越小越保守，建議 0.10~0.30
    eps: float = 1e-8             # 避免除以 0
    detach_q: bool = True         # 是否把 q1/q2 的計算從 base_est 梯度圖中 detach，穩定訓練
    gate_bias_init: float = -4.0  # gate head bias 初始值 (sigmoid 後接近 0)，保護 no-mask 底盤
    gate_kernel: int = 3          # gate head 的 temporal kernel size
    gate_hidden: int = 128        # gate head 中間通道數 (對 latent_feat 做 conv)


class UniversalGateMaskV4(nn.Module):
    """V4：latent-conditioned frame-wise gate + bounded residual redistribution

    設計
    ----
    1) residual:
         R = mix - (E1 + E2)
       其中 E1,E2 來自 base_est (no-mask backbone output)

    2) gate (frame-wise):
         gamma_lat = sigmoid(gate_head(latent_feat))  -> (B,1,L)
         gamma_t   = gamma_max * upsample(gamma_lat)  -> (B,T)

    3) residual allocation (deterministic, sample-wise):
         q1 = |E1| / (|E1| + |E2| + eps)
         q2 = |E2| / (|E1| + |E2| + eps)
       => q1+q2 ≈ 1

    4) correction (bounded):
         d1 = gamma_t * q1 * R
         d2 = gamma_t * q2 * R

       refined:
         S1 = E1 + d1
         S2 = E2 + d2

    性質
    ----
    - 當 gamma_t ~ 0：輸出 ≈ base_est (safe / bypass)
    - 當 R ~ 0：輸出 ≈ base_est (identity)
    - correction 由 gamma_max 硬上限限制，不會像 V1 那樣 aggressive
    """

    def __init__(self, latent_channels: int, cfg: Optional[V4Config] = None):
        super().__init__()
        self.cfg = cfg or V4Config()

        k = int(self.cfg.gate_kernel)
        if k % 2 == 0:
            # 為了保持長度 (same padding) 簡化對齊，kernel size 用奇數
            k += 1

        # gate network：僅從 latent_feat 產生 (B,1,L) 的 gate
        # 這裡設計成輕量 two-layer Conv1d，避免過度擾動 backbone
        self.gate_net = nn.Sequential(
            nn.Conv1d(latent_channels, self.cfg.gate_hidden, kernel_size=k, padding=k // 2),
            nn.ReLU(),
            nn.Conv1d(self.cfg.gate_hidden, 1, kernel_size=1),
        )

        # 初始化 gate bias：讓初始 gamma 很小，先保護 no-mask 底盤
        with torch.no_grad():
            last = self.gate_net[-1]
            if isinstance(last, nn.Conv1d) and last.bias is not None:
                last.bias.fill_(self.cfg.gate_bias_init)

    @staticmethod
    def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
        """計算 RMS (root-mean-square)；回傳 shape=(B,)"""
        return torch.sqrt(torch.mean(x * x, dim=-1) + eps)

    def forward(
        self,
        mix: torch.Tensor,
        base_est: torch.Tensor,
        latent_feat: torch.Tensor,
        return_aux: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Forward

        mix:        (B, T)
        base_est:   (B, 2, T)
        latent_feat:(B, C, L)
        """
        cfg = self.cfg
        if mix.ndim != 2:
            raise ValueError(f"mix must be (B,T), got {mix.shape}")
        if base_est.ndim != 3 or base_est.size(1) != 2:
            raise ValueError(f"base_est must be (B,2,T), got {base_est.shape}")
        if latent_feat.ndim != 3:
            raise ValueError(f"latent_feat must be (B,C,L), got {latent_feat.shape}")

        B, T = mix.shape
        if base_est.size(-1) != T:
            raise ValueError(f"base_est length {base_est.size(-1)} != mix length {T}")

        # (1) residual
        base_sum = base_est.sum(dim=1)  # (B,T)
        R = mix - base_sum              # (B,T)

        # (2) gamma gate (frame-wise)
        gamma_lat = torch.sigmoid(self.gate_net(latent_feat))  # (B,1,L)
        gamma_t = F.interpolate(gamma_lat, size=T, mode="linear", align_corners=False)  # (B,1,T)
        gamma_t = (cfg.gamma_max * gamma_t).squeeze(1)  # (B,T)

        # (3) residual allocation q1/q2 (deterministic)
        E1 = base_est[:, 0, :]
        E2 = base_est[:, 1, :]

        w1 = torch.abs(E1)
        w2 = torch.abs(E2)
        if cfg.detach_q:
            w1 = w1.detach()
            w2 = w2.detach()

        denom = w1 + w2 + cfg.eps
        q1 = w1 / denom
        q2 = w2 / denom

        # (4) bounded correction
        d1 = gamma_t * q1 * R
        d2 = gamma_t * q2 * R
        out = torch.stack([E1 + d1, E2 + d2], dim=1)  # (B,2,T)

        if not return_aux:
            return out, None

        # aux metrics
        base_rms = self._rms(base_est.reshape(B, -1), cfg.eps)
        delta_rms = self._rms(torch.stack([d1, d2], dim=1).reshape(B, -1), cfg.eps)
        corr_ratio = delta_rms / (base_rms + cfg.eps)

        r_rms = self._rms(R, cfg.eps)
        x_rms = self._rms(mix, cfg.eps)
        res_ratio = r_rms / (x_rms + cfg.eps)

        aux: Dict[str, torch.Tensor] = {
            "gamma": gamma_t,
            "gamma_mean": gamma_t.mean(dim=-1),
            "gamma_max": gamma_t.max(dim=-1).values,
            "q1_mean": q1.mean(dim=-1),
            "q2_mean": q2.mean(dim=-1),
            "corr_ratio": corr_ratio,
            "res_ratio": res_ratio,
        }
        return out, aux
