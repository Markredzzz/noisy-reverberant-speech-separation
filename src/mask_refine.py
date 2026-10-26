# src/mask_refine.py 2026/3/1
import numpy as np
import librosa

def _rms(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))

def mix_consistent_refine(
    mix, est1, est2,
    sr=16000, n_fft=512, hop=128, win=512,
    p=1.0, gamma=1.0,
    noise_beta=0.0,
    refine_lambda=1.0,
    rms_match=True,
    eps=1e-8
):
    """
    Mix-consistent refinement with optional noise-aware 3-way masking.

    Key fix:
      When noise_beta > 0 and gamma == 1, M1+M2 can become very small
      (if residual is large), causing severe attenuation (e.g., -30 dB).
      We add:
        (1) frequency-domain residual proxy R = X - Y1 - Y2 (consistent)
        (2) soft blend: y = (1-lam)*est + lam*refined
        (3) optional RMS match for loudness safety (good for listening/debug)
    """
    mix = np.asarray(mix, dtype=np.float64)
    est1 = np.asarray(est1, dtype=np.float64)
    est2 = np.asarray(est2, dtype=np.float64)

    L = len(mix)
    est1 = est1[:L] if len(est1) >= L else np.pad(est1, (0, L - len(est1)))
    est2 = est2[:L] if len(est2) >= L else np.pad(est2, (0, L - len(est2)))

    # STFT (explicit window/center for consistency)
    X  = librosa.stft(mix,  n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    Y1 = librosa.stft(est1, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    Y2 = librosa.stft(est2, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)

    A1 = np.abs(Y1)
    A2 = np.abs(Y2)

    if noise_beta and noise_beta > 0.0:
        # IMPORTANT: use frequency-domain residual proxy (consistent + faster)
        R  = X - Y1 - Y2
        An = np.abs(R)
        denom = (A1**p) + (A2**p) + (noise_beta * (An**p)) + eps
        M1 = (A1**p) / denom
        M2 = (A2**p) / denom
    else:
        denom = (A1**p) + (A2**p) + eps
        M1 = (A1**p) / denom
        M2 = (A2**p) / denom

    # Optional sharpen between speech masks only
    # Note: if gamma != 1, this renorm forces M1+M2≈1 (noise energy goes back to speech)
    if gamma and gamma != 1.0:
        M1g = M1**gamma
        M2g = M2**gamma
        Z = M1g + M2g + eps
        M1 = M1g / Z
        M2 = M2g / Z

    # Apply masks to mixture spectrum (mix-consistent reconstruction)
    S1 = M1 * X
    S2 = M2 * X

    y1_ref = librosa.istft(S1, hop_length=hop, win_length=win, window="hann", length=L, center=True)
    y2_ref = librosa.istft(S2, hop_length=hop, win_length=win, window="hann", length=L, center=True)

    # Soft blend to prevent over-suppression (VERY important when residual proxy is large)
    lam = float(refine_lambda)
    lam = 0.0 if lam < 0 else (1.0 if lam > 1 else lam)
    y1 = (1.0 - lam) * est1 + lam * y1_ref
    y2 = (1.0 - lam) * est2 + lam * y2_ref

    # Loudness safety (good for listening/debug; can disable for strict metric comparison)
    if rms_match:
        g1 = _rms(est1) / (_rms(y1) + eps)
        g2 = _rms(est2) / (_rms(y2) + eps)
        y1 = y1 * g1
        y2 = y2 * g2

    return y1.astype(np.float32), y2.astype(np.float32)