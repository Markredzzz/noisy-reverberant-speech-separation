#!/usr/bin/env bash
# scripts/run_v15_multicond4_maskv4_pipeline_final.sh
# 功能：
#   1) （可選）訓練 V4（若 ckpt 不存在或 FORCE_TRAIN=1）
#   2) 只跑 V4 的 offline eval（四條件），不重跑 BASE / NOMASK（預設）
#   3) （可選）LISTEN_LIMIT 子集合輸出音檔：--save_wavs --save_tag
#   4) 讀取既有 BASE / NOMASK / MASKV4 CSV，輸出三方比較 summary
#
# 用法：
#   chmod +x scripts/run_v15_multicond4_maskv4_pipeline.sh
#   bash scripts/run_v15_multicond4_maskv4_pipeline.sh
#   BASE_TAG=baseline NOMASK_TAG=ft_v15_multicond4_nomask V4_TAG=ft_v15_multicond4_maskv4 bash scripts/run_v15_multicond4_maskv4_pipeline.sh
#   SAVE_WAVS=1 LISTEN_LIMIT=20 SAVE_TAG=maskv4_listen bash scripts/run_v15_multicond4_maskv4_pipeline.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1337}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

# 預設不重跑 BASE / NOMASK 的 offline eval（直接使用 outputs/tables 既有 CSV）
RUN_BASE_EVAL="${RUN_BASE_EVAL:-0}"
RUN_NOMASK_EVAL="${RUN_NOMASK_EVAL:-0}"

# 你的檔名尾巴（tag）要跟 outputs/tables 現有檔案一致
BASE_TAG="${BASE_TAG:-baseline}"
NOMASK_TAG="${NOMASK_TAG:-ft_v15_multicond4_nomask}"
V4_TAG="${V4_TAG:-ft_v15_multicond4_maskv4}"

MODEL_ID="${MODEL_ID:-JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k}"

TRAIN_PY="${TRAIN_PY:-src/train_finetune_e2e_multicond4_maskv4.py}"
EVAL_BASE_PY="${EVAL_BASE_PY:-src/run_sep_eval_rir.py}"
EVAL_V4_PY="${EVAL_V4_PY:-src/run_sep_eval_rir_maskv4.py}"

CKPT_V4="${CKPT_V4:-outputs/checkpoints/ft_v15_multicond4_maskv4.pt}"
CKPT_NOMASK="${CKPT_NOMASK:-outputs/checkpoints/ft_v15_multicond4_nomask.pt}"

TRAIN_MANIFEST="${TRAIN_MANIFEST:-data/LibriMix2/Libri2Mix_train-clean-100_full/libri2mix_train-clean-100.csv}"
DEV_MANIFEST="${DEV_MANIFEST:-data/LibriMix2/Libri2Mix_dev_full/libri2mix_dev-clean.csv}"
TEST_MANIFEST="${TEST_MANIFEST:-data/LibriMix2/Libri2Mix_test_full/libri2mix_test-clean.csv}"

SPEECH_ROOT="${SPEECH_ROOT:-data/LibriSpeech}"
SPEECH_FLAT_ROOT="${SPEECH_FLAT_ROOT:-data/LibriSpeech_flat}"

NOISE_DIR="${NOISE_DIR:-data/WHAM_noise}"
RIR_MILD_DIR="${RIR_MILD_DIR:-data/RIR_bucket2_small/mild}"
RIR_SEVERE_DIR="${RIR_SEVERE_DIR:-data/RIR_bucket2_small/severe}"

OUT_DIR="${OUT_DIR:-outputs/tables}"

BATCH_SIZE="${BATCH_SIZE:-2}"
SEGMENT_SEC="${SEGMENT_SEC:-3.0}"
LR="${LR:-1e-4}"
MAX_STEPS="${MAX_STEPS:-8000}"
EVAL_EVERY="${EVAL_EVERY:-200}"
DEV_MAX_UTTS="${DEV_MAX_UTTS:-100}"
NUM_WORKERS="${NUM_WORKERS:-0}"
AMP="${AMP:-0}"

W_IMG="${W_IMG:-1.0}"
W_EARLY="${W_EARLY:-0.5}"
MODE_PROBS="${MODE_PROBS:-0.25,0.25,0.25,0.25}"

# V4 cfg
GAMMA_MAX="${GAMMA_MAX:-0.25}"
# 注意：這裡直接用負號的 bias（跟 severity_mask_v4.py 一致）
GATE_BIAS_INIT="${GATE_BIAS_INIT:--4.0}"
DETACH_Q="${DETACH_Q:-0}"

# LISTEN (子集合存音檔)
SAVE_WAVS="${SAVE_WAVS:-0}"
SAVE_TAG="${SAVE_TAG:-maskv4_listen}"
LISTEN_LIMIT="${LISTEN_LIMIT:-0}"

mkdir -p "$OUT_DIR" outputs/checkpoints outputs/sep_rir

check_exists() { [[ -e "$1" ]] || { echo "[error] missing: $1" >&2; exit 1; }; }

# 基本路徑檢查
check_exists "$TRAIN_PY"
check_exists "$TRAIN_MANIFEST"
check_exists "$DEV_MANIFEST"
check_exists "$TEST_MANIFEST"
check_exists "$SPEECH_FLAT_ROOT"
check_exists "$RIR_MILD_DIR"
check_exists "$RIR_SEVERE_DIR"
check_exists "$EVAL_V4_PY"

echo "[debug] REPO_ROOT=$REPO_ROOT"
echo "[debug] TRAIN_MANIFEST=$TRAIN_MANIFEST"
echo "[debug] DEV_MANIFEST=$DEV_MANIFEST"
echo "[debug] TEST_MANIFEST=$TEST_MANIFEST"
echo "[debug] CKPT_V4=$CKPT_V4"
echo "[debug] AMP=$AMP NUM_WORKERS=$NUM_WORKERS BATCH_SIZE=$BATCH_SIZE MAX_STEPS=$MAX_STEPS"
echo "[debug] BASE_TAG=$BASE_TAG NOMASK_TAG=$NOMASK_TAG V4_TAG=$V4_TAG"

# ----------------------------
# 1) Train V4
# ----------------------------
if [[ ! -f "$CKPT_V4" || "$FORCE_TRAIN" == "1" ]]; then
  echo "[train] start V4 multicond4 training"
  PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$TRAIN_PY" \
    --train_manifest "$TRAIN_MANIFEST" \
    --dev_manifest "$DEV_MANIFEST" \
    --mild_rir_dir "$RIR_MILD_DIR" \
    --severe_rir_dir "$RIR_SEVERE_DIR" \
    --noise_dir "$NOISE_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --save "$CKPT_V4" \
    --segment_sec "$SEGMENT_SEC" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --max_steps "$MAX_STEPS" \
    --eval_every "$EVAL_EVERY" \
    --w_img "$W_IMG" \
    --w_early "$W_EARLY" \
    --mode_probs "$MODE_PROBS" \
    --num_workers "$NUM_WORKERS" \
    --dev_max_utts "$DEV_MAX_UTTS" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --model_id "$MODEL_ID" \
    --gamma_max "$GAMMA_MAX" \
    --gate_bias_init "$GATE_BIAS_INIT" \
    $( [[ "$DETACH_Q" == "1" ]] && echo "--detach_q" ) \
    $( [[ "$AMP" == "1" ]] && echo "--amp" )
else
  echo "[train] skip, checkpoint exists: $CKPT_V4"
fi

run_or_force() {
  local out_csv="$1"; shift
  if [[ "$FORCE_EVAL" == "1" ]]; then
    echo "[rerun] $out_csv"; PYTHONPATH="$REPO_ROOT" "$@"
  elif [[ -f "$out_csv" ]]; then
    echo "[skip] already exists: $out_csv"
  else
    echo "[run] $out_csv"; PYTHONPATH="$REPO_ROOT" "$@"
  fi
}

# ----------------------------
# 2) (Optional) Baseline / No-mask eval
# ----------------------------
if [[ "$RUN_BASE_EVAL" == "1" ]]; then
  check_exists "$EVAL_BASE_PY"
  echo "[eval] running baseline eval (tag=$BASE_TAG)"
  for c in rir_only_mild rir_only_severe both_mild both_severe; do
    rir="$RIR_MILD_DIR"; noise=""
    [[ "$c" == "rir_only_severe" || "$c" == "both_severe" ]] && rir="$RIR_SEVERE_DIR"
    [[ "$c" == "both_mild" || "$c" == "both_severe" ]] && noise="$NOISE_DIR"
    out="$OUT_DIR/V2__${c}_${BASE_TAG}.csv"
    run_or_force "$out" "$PYTHON_BIN" "$EVAL_BASE_PY" \
      --manifest "$TEST_MANIFEST" --out_csv "$out" \
      --rir_dir "$rir" --noise_dir "$noise" \
      --speech_root "$SPEECH_ROOT" --speech_flat_root "$SPEECH_FLAT_ROOT" \
      --model_id "$MODEL_ID" --device "$DEVICE" --seed "$SEED" --score_dry
  done
fi

if [[ "$RUN_NOMASK_EVAL" == "1" ]]; then
  check_exists "$EVAL_BASE_PY"
  check_exists "$CKPT_NOMASK"
  echo "[eval] running no-mask eval (tag=$NOMASK_TAG)"
  for c in rir_only_mild rir_only_severe both_mild both_severe; do
    rir="$RIR_MILD_DIR"; noise=""
    [[ "$c" == "rir_only_severe" || "$c" == "both_severe" ]] && rir="$RIR_SEVERE_DIR"
    [[ "$c" == "both_mild" || "$c" == "both_severe" ]] && noise="$NOISE_DIR"
    out="$OUT_DIR/V2__${c}_${NOMASK_TAG}.csv"
    run_or_force "$out" "$PYTHON_BIN" "$EVAL_BASE_PY" \
      --manifest "$TEST_MANIFEST" --out_csv "$out" \
      --rir_dir "$rir" --noise_dir "$noise" \
      --speech_root "$SPEECH_ROOT" --speech_flat_root "$SPEECH_FLAT_ROOT" \
      --ckpt "$CKPT_NOMASK" --model_id "$MODEL_ID" --device "$DEVICE" --seed "$SEED" --score_dry
  done
fi

# ----------------------------
# 3) MaskV4 eval (four conditions)
# ----------------------------
check_exists "$CKPT_V4"
echo "[eval] running V4 eval (tag=$V4_TAG)"
for c in rir_only_mild rir_only_severe both_mild both_severe; do
  rir="$RIR_MILD_DIR"; noise=""
  [[ "$c" == "rir_only_severe" || "$c" == "both_severe" ]] && rir="$RIR_SEVERE_DIR"
  [[ "$c" == "both_mild" || "$c" == "both_severe" ]] && noise="$NOISE_DIR"
  out="$OUT_DIR/V2__${c}_${V4_TAG}.csv"
  run_or_force "$out" "$PYTHON_BIN" "$EVAL_V4_PY" \
    --manifest "$TEST_MANIFEST" --out_csv "$out" \
    --rir_dir "$rir" --noise_dir "$noise" \
    --speech_root "$SPEECH_ROOT" --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --ckpt "$CKPT_V4" --model_id "$MODEL_ID" --device "$DEVICE" --seed "$SEED" --score_dry \
    --gamma_max "$GAMMA_MAX" --gate_bias_init "$GATE_BIAS_INIT" \
    $( [[ "$DETACH_Q" == "1" ]] && echo "--detach_q" )
done

# ----------------------------
# 4) LISTEN subset (optional) - save wavs + limit
# ----------------------------
if [[ "$SAVE_WAVS" == "1" && "$LISTEN_LIMIT" != "0" ]]; then
  echo "[listen] running listen subset (limit=$LISTEN_LIMIT, tag=$SAVE_TAG)"
  for c in rir_only_mild rir_only_severe both_mild both_severe; do
    rir="$RIR_MILD_DIR"; noise=""
    [[ "$c" == "rir_only_severe" || "$c" == "both_severe" ]] && rir="$RIR_SEVERE_DIR"
    [[ "$c" == "both_mild" || "$c" == "both_severe" ]] && noise="$NOISE_DIR"
    out="$OUT_DIR/LISTEN__${c}_${V4_TAG}.csv"
    run_or_force "$out" "$PYTHON_BIN" "$EVAL_V4_PY" \
      --manifest "$TEST_MANIFEST" --limit "$LISTEN_LIMIT" --out_csv "$out" \
      --rir_dir "$rir" --noise_dir "$noise" \
      --speech_root "$SPEECH_ROOT" --speech_flat_root "$SPEECH_FLAT_ROOT" \
      --ckpt "$CKPT_V4" --model_id "$MODEL_ID" --device "$DEVICE" --seed "$SEED" --score_dry \
      --gamma_max "$GAMMA_MAX" --gate_bias_init "$GATE_BIAS_INIT" \
      --save_wavs --save_tag "${SAVE_TAG}_${c}" \
      $( [[ "$DETACH_Q" == "1" ]] && echo "--detach_q" )
  done
fi

# ----------------------------
# 5) Summary (read CSVs)
# ----------------------------
"$PYTHON_BIN" - <<'PY'
import os
import pandas as pd
from pathlib import Path

conds = ["rir_only_mild", "rir_only_severe", "both_mild", "both_severe"]
base_tag = os.environ.get("BASE_TAG", "baseline")
nm_tag   = os.environ.get("NOMASK_TAG", "ft_v15_multicond4_nomask")
v4_tag   = os.environ.get("V4_TAG", "ft_v15_multicond4_maskv4")
out_dir  = os.environ.get("OUT_DIR", "outputs/tables")

preferred_cols = [
    "sisdri_mean",
    "sisdri_early_mean",
    "sisdri_dry_fa_mean",
    "sisdri_dry_peak_mean",
    "stoi_mean",
    "stoi_early_mean",
    "stoi_dry_fa_mean",
    "stoi_dry_peak_mean",
    "alpha_mean",
    "beta_mean",
    "gamma_mean",
    "gamma_max",
]

def load_csv(cond: str, tag: str):
    p = Path(out_dir) / f"V2__{cond}_{tag}.csv"
    if not p.is_file():
        return None, str(p)
    return pd.read_csv(p), str(p)

rows = []
missing = []

for c in conds:
    db, pb = load_csv(c, base_tag)
    dn, pn = load_csv(c, nm_tag)
    dv, pv = load_csv(c, v4_tag)
    if db is None: missing.append(pb)
    if dn is None: missing.append(pn)
    if dv is None: missing.append(pv)
    if any(x is None for x in (db, dn, dv)):
        continue

    def mean_of(df):
        cols = [k for k in preferred_cols if k in df.columns]
        return df[cols].mean(numeric_only=True)

    mb, mn, mv = mean_of(db), mean_of(dn), mean_of(dv)

    rows += [
        pd.Series(mb, name=f"{c}_BASE"),
        pd.Series(mn, name=f"{c}_NOMASK"),
        pd.Series(mv, name=f"{c}_MASKV4"),
        pd.Series(mn-mb, name=f"{c}_DELTA_NOMASK_vs_BASE"),
        pd.Series(mv-mb, name=f"{c}_DELTA_MASKV4_vs_BASE"),
        pd.Series(mv-mn, name=f"{c}_DELTA_MASKV4_vs_NOMASK"),
    ]

if not rows:
    print("[warn] summary skipped: missing csvs")
    if missing:
        uniq = []
        for m in missing:
            if m not in uniq: uniq.append(m)
        print("[warn] example missing files:")
        for m in uniq[:12]:
            print("  -", m)
else:
    out = pd.DataFrame(rows).round(4)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(out.to_string())

PY

echo "[done] V4 pipeline finished."
