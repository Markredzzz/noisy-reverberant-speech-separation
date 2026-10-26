
# src/run_sep_eval_rir.py
import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

import torch
import torch.nn as nn
from pystoi import stoi
from asteroid.models import ConvTasNet

from src.mask_refine import mix_consistent_refine
from src.data_utils import normalize_manifest_row, resolve_audio_path, make_item_rng, apply_linear_gain
from src.severity_mask import SeverityConditionedMask


# -----------------------------
# Metrics / utils
# -----------------------------
def si_sdr(est, ref, eps=1e-8):
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    est = est - np.mean(est)
    ref = ref - np.mean(ref)
    ref_energy = np.sum(ref * ref) + eps
    scale = np.sum(est * ref) / ref_energy
    s_target = scale * ref
    e_noise = est - s_target
    return 10.0 * np.log10((np.sum(s_target * s_target) + eps) / (np.sum(e_noise * e_noise) + eps))


def _rms(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))


def load_mono(path, sr=16000):
    x, s = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if s != sr:
        raise RuntimeError(f"Unexpected sr={s} for {path}, expected {sr}")
    x = x.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def list_wavs(root: str):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(str(p) for p in root.rglob("*.wav"))


def pick_noise_segment(noise_wav, length, rng):
    n = load_mono(noise_wav)
    if len(n) < length:
        rep = int(np.ceil(length / len(n)))
        n = np.tile(n, rep)
    start = int(rng.integers(0, len(n) - length + 1))
    return n[start:start + length]


def l2_normalize_rir(rir, eps=1e-8):
    rir = np.asarray(rir, dtype=np.float64)
    return (rir / (np.sqrt(np.sum(rir * rir)) + eps)).astype(np.float32)


def first_arrival_delay(h, frac=0.05, K=3, thr_floor=1e-6):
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
        if i + K <= len(h_abs) and np.all(h_abs[i:i+K] >= thr):
            return int(i)
    return int(idx[0])


class SepWithSeverityMask(nn.Module):
    def __init__(self, backbone: nn.Module, n_fft: int = 512, hop: int = 128, win: int = 512):
        super().__init__()
        self.backbone = backbone
        self.sev_mask = SeverityConditionedMask(n_fft=n_fft, hop=hop, win=win)

    def forward(self, y: torch.Tensor):
        base_est = self.backbone(y)
        est, aux = self.sev_mask(y, base_est)
        return est, base_est, aux


def build_model(model_id: str, device: str, ckpt: str | None = None, internal_mask: bool = False):
    if ckpt:
        obj = torch.load(ckpt, map_location="cpu")
        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        keys = list(state.keys())
        need_wrap = internal_mask or any(k.startswith("backbone.") or k.startswith("sev_mask.") for k in keys)
    else:
        state = None
        need_wrap = internal_mask

    backbone = ConvTasNet.from_pretrained(model_id)
    model = SepWithSeverityMask(backbone) if need_wrap else backbone
    if ckpt:
        model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    return model


def infer_with_norm(model, y, device="cuda", mode="rms", eps=1e-8):
    y = np.asarray(y, dtype=np.float32)
    if mode == "none":
        y_in = y
        scale_back = 1.0
    elif mode == "peak":
        scale_back = float(np.max(np.abs(y)) + eps)
        y_in = y / scale_back
    else:
        scale_back = float(_rms(y) + eps)
        y_in = y / scale_back

    mix_t = torch.from_numpy(y_in)[None, :].to(device)
    with torch.no_grad():
        out = model(mix_t)
        if isinstance(out, tuple):
            est = out[0]
            aux = out[-1] if isinstance(out[-1], dict) else {}
        else:
            est = out
            aux = {}
        est = est.squeeze(0).detach().cpu().numpy()
        aux_np = {}
        for k, v in aux.items():
            if torch.is_tensor(v):
                aux_np[k] = float(v.mean().detach().cpu().item())
            else:
                aux_np[k] = float(v)
    est1 = (est[0] * scale_back).astype(np.float32)
    est2 = (est[1] * scale_back).astype(np.float32)
    return est1, est2, aux_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--rir_dir", required=True)
    ap.add_argument("--speech_root", default="data/LibriSpeech")
    ap.add_argument("--speech_flat_root", default="data/LibriSpeech_flat")

    ap.add_argument("--noise_dir", default="data/WHAM_noise")
    ap.add_argument("--snr_db", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")

    ap.add_argument("--save_wavs", action="store_true")
    ap.add_argument("--save_tag", default="debug")

    ap.add_argument("--model_id", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--infer_norm", default="rms", choices=["none", "rms", "peak"])
    ap.add_argument("--internal_mask", action="store_true",
                    help="force wrapped model with internal severity-conditioned mask")

    # post-refine kept only as ablation
    ap.add_argument("--refine", action="store_true",
                    help="optional post-refine ablation (not the main 1.5 method)")
    ap.add_argument("--mask_p", type=float, default=1.0)
    ap.add_argument("--mask_gamma", type=float, default=1.0)
    ap.add_argument("--mask_noise_beta", type=float, default=0.0)
    ap.add_argument("--refine_lambda", type=float, default=1.0)
    ap.add_argument("--rms_match", action="store_true")
    ap.add_argument("--refine_only_severe", action="store_true")

    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score_dry", action="store_true")
    ap.add_argument("--early_ms", type=float, default=50.0)
    ap.add_argument("--pair_rms_match_mix", action="store_true",
                    help="optional legacy safety scaling to mix RMS; default off")

    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    rir_list = list_wavs(args.rir_dir)
    if len(rir_list) == 0:
        raise RuntimeError(f"No RIR wav found under: {args.rir_dir}")

    noise_dir = args.noise_dir.strip() if isinstance(args.noise_dir, str) else args.noise_dir
    fallback_noise_list = list_wavs(noise_dir) if noise_dir else []

    source_roots = ["data/LibriSpeech_flat", "data/LibriSpeech"]
    noise_roots = [noise_dir] if noise_dir else []

    use_noise = bool(noise_dir)

    
    if args.model_id:
        model_id = args.model_id
    else:
        model_id = "JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k"

    model = build_model(model_id, args.device, ckpt=args.ckpt, internal_mask=args.internal_mask)
    Path("outputs/sep_rir").mkdir(parents=True, exist_ok=True)

    out_rows = []
    for idx, r in df.iterrows():
        row = r.to_dict()
        sample = normalize_manifest_row(row)
        utt_id = sample["utt_id"]
        rng = make_item_rng(args.seed, utt_id, idx)

        s1 = load_mono(resolve_audio_path(sample["s1_path"], source_roots))
        s2 = load_mono(resolve_audio_path(sample["s2_path"], source_roots))
        x1 = apply_linear_gain(s1, sample["s1_gain"]).astype(np.float32)
        x2 = apply_linear_gain(s2, sample["s2_gain"]).astype(np.float32)

        L = min(len(x1), len(x2))
        x1 = x1[:L]
        x2 = x2[:L]

        rir_path = rir_list[int(rng.integers(0, len(rir_list)))]
        h = l2_normalize_rir(load_mono(rir_path))
        delay_fa = first_arrival_delay(h, frac=0.05, K=3, thr_floor=1e-6)

        t1 = fftconvolve(x1, h, mode="full")[:L].astype(np.float32)
        t2 = fftconvolve(x2, h, mode="full")[:L].astype(np.float32)
        speech_rev = (t1 + t2).astype(np.float32)

        y = speech_rev.copy()

        noise_path = ""
        if use_noise:
            if sample.get("noise_path", ""):
                noise_path = resolve_audio_path(sample["noise_path"], noise_roots)
                nseg = pick_noise_segment(noise_path, L, rng).astype(np.float32)
                nseg = apply_linear_gain(nseg, sample.get("noise_gain", 1.0)).astype(np.float32)
                y = (y + nseg).astype(np.float32)
            elif fallback_noise_list:
                noise_path = fallback_noise_list[int(rng.integers(0, len(fallback_noise_list)))]
                nseg = pick_noise_segment(noise_path, L, rng).astype(np.float32)
                Ps = float(np.mean(speech_rev ** 2) + 1e-8)
                Pn = float(np.mean(nseg ** 2) + 1e-8)
                alpha = float(np.sqrt(Ps / (Pn * (10.0 ** (args.snr_db / 10.0)))))
                y = (y + alpha * nseg).astype(np.float32)

        est1, est2, aux = infer_with_norm(model, y, device=args.device, mode=args.infer_norm)

        do_refine = bool(args.refine)
        if args.refine_only_severe:
            do_refine = do_refine and ("severe" in str(args.rir_dir).lower())

        if do_refine:
            nb = float(args.mask_noise_beta) if use_noise else 0.0
            e1_before = est1.copy()
            e2_before = est2.copy()
            ref1, ref2 = mix_consistent_refine(
                y, est1, est2,
                sr=16000, n_fft=512, hop=128, win=512,
                p=float(args.mask_p),
                gamma=float(args.mask_gamma),
                noise_beta=nb
            )
            lam = max(0.0, min(1.0, float(args.refine_lambda)))
            est1 = ((1.0 - lam) * est1 + lam * ref1).astype(np.float32)
            est2 = ((1.0 - lam) * est2 + lam * ref2).astype(np.float32)
            if args.rms_match:
                def match_rms(ref, x, eps=1e-12):
                    rr = _rms(ref, eps)
                    xr = _rms(x, eps)
                    return x * (rr / (xr + eps))
                est1 = match_rms(e1_before, est1).astype(np.float32)
                est2 = match_rms(e2_before, est2).astype(np.float32)

        if args.pair_rms_match_mix:
            mix_rms = _rms(y)
            est_pair_rms = max(_rms(est1), _rms(est2), 1e-8)
            scale = mix_rms / est_pair_rms
            est1 = (est1 * scale).astype(np.float32)
            est2 = (est2 * scale).astype(np.float32)

        s11 = si_sdr(est1, t1); s22 = si_sdr(est2, t2)
        s12 = si_sdr(est1, t2); s21 = si_sdr(est2, t1)

        if (s11 + s22) >= (s12 + s21):
            perm = "P1(est1->t1, est2->t2)"
            sisdr_1, sisdr_2 = s11, s22
            stoi_1 = stoi(t1, est1, 16000, extended=False)
            stoi_2 = stoi(t2, est2, 16000, extended=False)
        else:
            perm = "P2(est1->t2, est2->t1)"
            sisdr_1, sisdr_2 = s21, s12
            stoi_1 = stoi(t1, est2, 16000, extended=False)
            stoi_2 = stoi(t2, est1, 16000, extended=False)

        sisdr_mix_1 = si_sdr(y, t1)
        sisdr_mix_2 = si_sdr(y, t2)

        sisdri_1 = float(sisdr_1 - sisdr_mix_1)
        sisdri_2 = float(sisdr_2 - sisdr_mix_2)
        sisdri_mean = 0.5 * (sisdri_1 + sisdri_2)

        dry_fields = None
        if args.score_dry:
            delay_peak = int(np.argmax(np.abs(h)))
            x1_peak = np.pad(x1, (delay_peak, 0))[:L].astype(np.float32)
            x2_peak = np.pad(x2, (delay_peak, 0))[:L].astype(np.float32)

            x1_fa = np.pad(x1, (delay_fa, 0))[:L].astype(np.float32)
            x2_fa = np.pad(x2, (delay_fa, 0))[:L].astype(np.float32)

            early_samples = int((float(args.early_ms) / 1000.0) * 16000)
            early_end = min(len(h), delay_fa + early_samples)
            h_early = h[:early_end]
            t1_early = fftconvolve(x1, h_early, mode="full")[:L].astype(np.float32)
            t2_early = fftconvolve(x2, h_early, mode="full")[:L].astype(np.float32)

            def eval_target_set(est_a, est_b, target_a, target_b, suffix):
                d11 = si_sdr(est_a, target_a); d22 = si_sdr(est_b, target_b)
                d12 = si_sdr(est_a, target_b); d21 = si_sdr(est_b, target_a)

                if (d11 + d22) >= (d12 + d21):
                    sd1, sd2 = d11, d22
                    st1 = stoi(target_a, est_a, 16000, extended=False)
                    st2 = stoi(target_b, est_b, 16000, extended=False)
                else:
                    sd1, sd2 = d21, d12
                    st1 = stoi(target_a, est_b, 16000, extended=False)
                    st2 = stoi(target_b, est_a, 16000, extended=False)

                sm1 = si_sdr(y, target_a)
                sm2 = si_sdr(y, target_b)
                return {
                    f"sisdr_{suffix}_t1": float(sd1),
                    f"sisdr_{suffix}_t2": float(sd2),
                    f"sisdri_{suffix}_mean": 0.5 * (float(sd1 - sm1) + float(sd2 - sm2)),
                    f"stoi_{suffix}_mean": 0.5 * (float(st1) + float(st2))
                }

            dry_fields = {}
            dry_fields.update(eval_target_set(est1, est2, x1_peak, x2_peak, "dry_peak"))
            dry_fields.update(eval_target_set(est1, est2, x1_fa, x2_fa, "dry_fa"))
            dry_fields.update(eval_target_set(est1, est2, t1_early, t2_early, "early"))
            dry_fields["delay_peak"] = delay_peak
            dry_fields["delay_fa"] = delay_fa

        if args.save_wavs:
            outdir = Path("outputs/sep_rir") / args.save_tag
            outdir.mkdir(parents=True, exist_ok=True)

    # ---------- save raw float versions (for analysis) ----------
            sf.write(outdir / f"{utt_id}_mix.wav",  np.asarray(y,  dtype=np.float32), 16000, subtype="FLOAT")
            sf.write(outdir / f"{utt_id}_t1.wav",   np.asarray(t1, dtype=np.float32), 16000, subtype="FLOAT")
            sf.write(outdir / f"{utt_id}_t2.wav",   np.asarray(t2, dtype=np.float32), 16000, subtype="FLOAT")
            sf.write(outdir / f"{utt_id}_est1.wav", np.asarray(est1, dtype=np.float32), 16000, subtype="FLOAT")
            sf.write(outdir / f"{utt_id}_est2.wav", np.asarray(est2, dtype=np.float32), 16000, subtype="FLOAT")

            if args.score_dry:
                sf.write(outdir / f"{utt_id}_x1.wav", np.asarray(x1, dtype=np.float32), 16000, subtype="FLOAT")
                sf.write(outdir / f"{utt_id}_x2.wav", np.asarray(x2, dtype=np.float32), 16000, subtype="FLOAT")

    # ---------- save listening-demo versions (peak normalized) ----------
            peak_est = max(
                float(np.max(np.abs(est1))) if len(est1) else 0.0,
                float(np.max(np.abs(est2))) if len(est2) else 0.0,
                1e-8
    )
            est1_demo = (0.95 * np.asarray(est1, dtype=np.float32) / peak_est).astype(np.float32)
            est2_demo = (0.95 * np.asarray(est2, dtype=np.float32) / peak_est).astype(np.float32)

            sf.write(outdir / f"{utt_id}_est1_listen.wav", est1_demo, 16000, subtype="PCM_16")
            sf.write(outdir / f"{utt_id}_est2_listen.wav", est2_demo, 16000, subtype="PCM_16")

    # optional: also save a normalized mixture demo for easy A/B listening
            peak_mix = max(float(np.max(np.abs(y))) if len(y) else 0.0, 1e-8)
            mix_demo = (0.95 * np.asarray(y, dtype=np.float32) / peak_mix).astype(np.float32)
            sf.write(outdir / f"{utt_id}_mix_listen.wav", mix_demo, 16000, subtype="PCM_16")

        row_out = {
            "utt_id": utt_id,
            "rir_path": rir_path,
            "noise_path": noise_path,
            "snr_db": float(args.snr_db),
            "best_perm": perm,
            "sisdr_t1": float(sisdr_1),
            "sisdr_t2": float(sisdr_2),
            "stoi_t1": float(stoi_1),
            "stoi_t2": float(stoi_2),
            "stoi_mean": 0.5 * (float(stoi_1) + float(stoi_2)),
            "sisdr_mix_t1": float(sisdr_mix_1),
            "sisdr_mix_t2": float(sisdr_mix_2),
            "sisdri_t1": sisdri_1,
            "sisdri_t2": sisdri_2,
            "sisdri_mean": sisdri_mean,
            "alpha_mean": float(aux.get("alpha", np.nan)),
            "beta_mean": float(aux.get("beta", np.nan)),
        }
        if dry_fields is not None:
            row_out.update(dry_fields)
        out_rows.append(row_out)

        msg = (f"[sep_rir] {utt_id} {perm} "
               f"SI-SDR=({sisdr_1:.2f},{sisdr_2:.2f}) SI-SDRi={sisdri_mean:.2f} "
               f"STOI=({stoi_1:.3f},{stoi_2:.3f}) "
               f"alpha={row_out['alpha_mean']:.3f} beta={row_out['beta_mean']:.3f}")
        print(msg)

    out_df = pd.DataFrame(out_rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[sep_rir] wrote: {out_path}")


if __name__ == "__main__":
    main()