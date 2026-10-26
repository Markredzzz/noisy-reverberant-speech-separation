import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

def tail_energy_ratio_stream(wav_path: Path, t0_ms: float, target_sr: int = 16000, block: int = 65536):
    """
    計算 tail energy ratio:
      score = sum_{t>t0} h(t)^2 / sum_t h(t)^2
    以串流方式讀檔，不用一次 sf.read 全部載入（更省記憶體，也通常更快）。
    若 sr != target_sr，回傳 None（略過）。
    """
    info = sf.info(str(wav_path))
    sr = info.samplerate
    if sr != target_sr:
        return None

    t0 = int(round(t0_ms * 1e-3 * sr))
    total_e = 0.0
    tail_e = 0.0
    idx = 0

    with sf.SoundFile(str(wav_path), 'r') as f:
        while True:
            x = f.read(block, dtype='float32', always_2d=True)
            if x.size == 0:
                break
            x = x.mean(axis=1)  # mono
            e = (x.astype(np.float64) ** 2)

            total_e += float(e.sum())

            # tail: samples with global index >= t0
            if idx + len(e) > t0:
                start = max(0, t0 - idx)
                tail_e += float(e[start:].sum())

            idx += len(e)

    if total_e <= 1e-12:
        return 0.0
    return float(tail_e / (total_e + 1e-12))

def list_wavs(root: Path):
    return sorted(root.rglob("*.wav"))

def make_symlinks(files, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 清掉舊 symlink
    for p in out_dir.iterdir():
        if p.is_symlink() or p.is_file():
            p.unlink()
    for i, src in enumerate(files):
        link = out_dir / f"{i:05d}_{src.name}"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(src.resolve())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rir_dir", required=True)
    ap.add_argument("--out_dir", default="data/RIR_bucket2")
    ap.add_argument("--t0_ms", type=float, default=50.0)
    ap.add_argument("--q", type=float, default=0.33, help="extreme quantile for mild/severe")
    ap.add_argument("--progress_every", type=int, default=200, help="print progress every N files")
    ap.add_argument("--max_rirs", type=int, default=0, help="debug: limit number of RIRs (0=all)")
    args = ap.parse_args()

    rir_root = Path(args.rir_dir)
    rirs = list_wavs(rir_root)
    if len(rirs) == 0:
        raise SystemExit(f"No .wav found under {rir_root}")

    if args.max_rirs and args.max_rirs > 0:
        rirs = rirs[:args.max_rirs]

    rows = []
    skipped = 0

    n = len(rirs)
    for i, p in enumerate(rirs, 1):
        score = tail_energy_ratio_stream(p, args.t0_ms, target_sr=16000)
        if score is None:
            skipped += 1
            continue
        rows.append({"rir_path": str(p), "score_tail_ratio": score})

        if args.progress_every > 0 and (i % args.progress_every == 0 or i == n):
            print(f"[make_rir_buckets] {i}/{n} processed, kept={len(rows)}, skipped(sr!=16k)={skipped}")

    if len(rows) < 2:
        raise SystemExit(f"Too few usable RIRs (kept={len(rows)}, skipped={skipped}).")

    df = pd.DataFrame(rows).sort_values("score_tail_ratio").reset_index(drop=True)

    n2 = len(df)
    k = int(np.floor(n2 * args.q))
    if k < 1:
        raise SystemExit(f"Too few usable RIRs ({n2}) for q={args.q}")

    mild_df = df.iloc[:k].copy()
    severe_df = df.iloc[-k:].copy()
    mild_df["bucket"] = "mild"
    severe_df["bucket"] = "severe"
    out_all = pd.concat([mild_df, severe_df], axis=0).sort_values(["bucket","score_tail_ratio"])

    out_dir = Path(args.out_dir)
    mild_dir = out_dir / "mild"
    severe_dir = out_dir / "severe"

    make_symlinks([Path(p) for p in mild_df["rir_path"].tolist()], mild_dir)
    make_symlinks([Path(p) for p in severe_df["rir_path"].tolist()], severe_dir)

    Path("outputs/rir").mkdir(parents=True, exist_ok=True)
    out_csv = Path("outputs/rir/rir_bucket2_scores.csv")
    out_all.to_csv(out_csv, index=False)

    print(f"[make_rir_buckets] total scanned={len(rirs)}, kept={n2}, skipped(sr!=16k)={skipped}")
    print(f"[make_rir_buckets] mild={len(mild_df)}, severe={len(severe_df)}")
    print(f"[make_rir_buckets] wrote: {out_csv}")
    print(f"[make_rir_buckets] mild_dir: {mild_dir}")
    print(f"[make_rir_buckets] severe_dir: {severe_dir}")

if __name__ == "__main__":
    main()
