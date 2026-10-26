import torch
import torch.nn as nn
import torch.nn.functional as F

class SeverityConditionedMask(nn.Module):
    def __init__(self, n_fft=512, hop=128, win=512):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)

        self.sev_head = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=4, padding=4),
            nn.ReLU(),
            nn.Conv1d(16, 32, 9, stride=4, padding=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc_alpha = nn.Linear(32, 1)
        self.fc_beta = nn.Linear(32, 1)

    def forward(self, mix, base_est):
        feat = self.sev_head(mix.unsqueeze(1)).squeeze(-1)
        alpha = 1.0 + F.softplus(self.fc_alpha(feat))
        beta  = F.softplus(self.fc_beta(feat))

        X = torch.stft(
            mix,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            return_complex=True,
        )
        E1 = torch.stft(
            base_est[:, 0],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            return_complex=True,
        )
        E2 = torch.stft(
            base_est[:, 1],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            return_complex=True,
        )

        A1 = E1.abs()
        A2 = E2.abs()
        R = X - E1 - E2
        An = R.abs()

        alpha = alpha[:, :, None]
        beta = beta[:, :, None]

        num1 = A1.pow(alpha)
        num2 = A2.pow(alpha)
        den = num1 + num2 + beta * An.pow(alpha) + 1e-8

        M1 = num1 / den
        M2 = num2 / den

        S1 = M1 * X
        S2 = M2 * X

        s1 = torch.istft(
            S1,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            length=mix.shape[-1],
        )
        s2 = torch.istft(
            S2,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            length=mix.shape[-1],
        )

        out = torch.stack([s1, s2], dim=1)
        aux = {
            "alpha": alpha.squeeze(-1).squeeze(-1),
            "beta": beta.squeeze(-1).squeeze(-1),
        }
        return out, aux