#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# NewSev severe-focused branch pipeline
# Project: noisy-reverberant two-talker speech separation
#
# Purpose:
#   1) Train a new Conv-TasNet + MaskV4 expert biased toward severe conditions.
#   2) Evaluate it on the four thesis conditions.
#   3) Compare it against the existing no-mask CSVs.
#   4) Optionally export listening audio.
#   5) Optionally run oracle expert selection after adding this new expert.
#
# This is NOT a full learned NewSev selector yet.
# It is the "new expert training" stage for NewSev:
#   no-mask / maskV4 / modedloss / new severe-focused MaskV4 expert.
#
# Typical smoke run:
#   RUN_NAME=newsev_1k \
#   TRAIN_MAX_UTTS=1000 DEV_MAX_UTTS=100 MAX_STEPS=1000 EVAL_LIMIT=300 \
#   FORCE_TRAIN=1 FORCE_EVAL=1 SAVE_WAVS=1 LISTEN_LIMIT=5 \
#   bash scripts/run_newsev_pipeline.sh
#
# Full-ish run later:
#   RUN_NAME=newsev_3k \
#   TRAIN_MAX_UTTS=0 DEV_MAX_UTTS=100 MAX_STEPS=3000 EVAL_LIMIT=0 \
#   FORCE_TRAIN=1 FORCE_EVAL=1 SAVE_WAVS=0 \
#   bash scripts/run_newsev_pipeline.sh
# ============================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1337}"

# -----------------------------
# Run identity
# -----------------------------
RUN_NAME="${RUN_NAME:-newsev_1k}"
RUN_ROOT="${RUN_ROOT:-outputs/runs/$RUN_NAME}"
OUT_DIR="${OUT_DIR:-$RUN_ROOT/tables}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs}"
CKPT_DIR="${CKPT_DIR:-$RUN_ROOT/checkpoints}"
SUMMARY_DIR="${SUMMARY_DIR:-$RUN_ROOT/summaries}"
DEMO_DIR="${DEMO_DIR:-$RUN_ROOT/demo_audio}"

mkdir -p "$OUT_DIR" "$LOG_DIR" "$CKPT_DIR" "$SUMMARY_DIR" "$DEMO_DIR" outputs/sep_rir

# -----------------------------
# Scripts
# -----------------------------
TRAIN_PY="${TRAIN_PY:-src/train_finetune_e2e_multicond4_maskv4.py}"
EVAL_PY="${EVAL_PY:-src/run_sep_eval_rir_maskv4.py}"
ORACLE_PY="${ORACLE_PY:-oracle_expert_selection.py}"

# -----------------------------
# Data
# -----------------------------
TRAIN_MANIFEST="${TRAIN_MANIFEST:-data/LibriMix2/Libri2Mix_train-clean-100_full/libri2mix_train-clean-100.csv}"
DEV_MANIFEST="${DEV_MANIFEST:-data/LibriMix2/Libri2Mix_dev_full/libri2mix_dev-clean.csv}"
TEST_MANIFEST="${TEST_MANIFEST:-data/LibriMix2/Libri2Mix_test_full/libri2mix_test-clean.csv}"

SPEECH_ROOT="${SPEECH_ROOT:-data/LibriSpeech}"
SPEECH_FLAT_ROOT="${SPEECH_FLAT_ROOT:-data/LibriSpeech_flat}"
NOISE_DIR="${NOISE_DIR:-data/WHAM_noise}"
RIR_MILD_DIR="${RIR_MILD_DIR:-data/RIR_bucket2_small/mild}"
RIR_SEVERE_DIR="${RIR_SEVERE_DIR:-data/RIR_bucket2_small/severe}"

# -----------------------------
# Checkpoints
# -----------------------------
CKPT_INIT="${CKPT_INIT:-outputs/checkpoints/ft_v15_multicond4_nomask.pt}"
CKPT_OUT="${CKPT_OUT:-$CKPT_DIR/${RUN_NAME}__maskv4_sevfocus.pt}"

# -----------------------------
# Training hyperparameters
# severe-focused probabilities:
#   [rir_only_mild, rir_only_severe, both_mild, both_severe]
# -----------------------------
MODE_PROBS="${MODE_PROBS:-0.05,0.40,0.05,0.50}"
BATCH_SIZE="${BATCH_SIZE:-2}"
SEGMENT_SEC="${SEGMENT_SEC:-3.0}"
LR="${LR:-5e-5}"
MAX_STEPS="${MAX_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-200}"
TRAIN_MAX_UTTS="${TRAIN_MAX_UTTS:-1000}"
DEV_MAX_UTTS="${DEV_MAX_UTTS:-100}"
NUM_WORKERS="${NUM_WORKERS:-0}"

W_IMG="${W_IMG:-1.0}"
W_EARLY="${W_EARLY:-0.5}"

GAMMA_MAX="${GAMMA_MAX:-0.50}"
GATE_BIAS_INIT="${GATE_BIAS_INIT:--3.0}"
FREEZE_BACKBONE_STEPS="${FREEZE_BACKBONE_STEPS:-300}"
DETACH_Q="${DETACH_Q:-1}"

# -----------------------------
# Control
# -----------------------------
FORCE_TRAIN="${FORCE_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

# EVAL_LIMIT=300 for quick run, EVAL_LIMIT=0 for full test.
EVAL_LIMIT="${EVAL_LIMIT:-300}"

# Optional listening export.
SAVE_WAVS="${SAVE_WAVS:-0}"
LISTEN_LIMIT="${LISTEN_LIMIT:-5}"

# Optional oracle analysis after eval.
RUN_ORACLE="${RUN_ORACLE:-1}"

# Existing expert CSVs for oracle pool.
BASE_TABLE_DIR="${BASE_TABLE_DIR:-outputs/tables}"

# -----------------------------
# Helpers
# -----------------------------
check_exists() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    echo "[error] missing required path: $p" >&2
    exit 1
  fi
}

run_or_force() {
  local out_csv="$1"
  shift
  if [[ "$FORCE_EVAL" == "1" ]]; then
    echo "[eval/rerun] $out_csv"
    PYTHONPATH="$REPO_ROOT" "$@"
  elif [[ -f "$out_csv" ]]; then
    echo "[eval/skip] already exists: $out_csv"
  else
    echo "[eval/run] $out_csv"
    PYTHONPATH="$REPO_ROOT" "$@"
  fi
}

limit_args=()
if [[ "$EVAL_LIMIT" -gt 0 ]]; then
  limit_args=(--limit "$EVAL_LIMIT")
fi

detach_args=()
if [[ "$DETACH_Q" == "1" ]]; then
  detach_args=(--detach_q)
fi

echo "============================================================"
echo "[NewSev severe-focused branch]"
echo "[info] REPO_ROOT              : $REPO_ROOT"
echo "[info] RUN_NAME               : $RUN_NAME"
echo "[info] RUN_ROOT               : $RUN_ROOT"
echo "[info] CKPT_INIT              : $CKPT_INIT"
echo "[info] CKPT_OUT               : $CKPT_OUT"
echo "[info] MODE_PROBS             : $MODE_PROBS"
echo "[info] MAX_STEPS              : $MAX_STEPS"
echo "[info] EVAL_LIMIT             : $EVAL_LIMIT"
echo "[info] SAVE_WAVS              : $SAVE_WAVS"
echo "[info] LISTEN_LIMIT           : $LISTEN_LIMIT"
echo "[info] RUN_ORACLE             : $RUN_ORACLE"
echo "============================================================"

check_exists "$TRAIN_PY"
check_exists "$EVAL_PY"
check_exists "$TRAIN_MANIFEST"
check_exists "$DEV_MANIFEST"
check_exists "$TEST_MANIFEST"
check_exists "$SPEECH_FLAT_ROOT"
check_exists "$RIR_MILD_DIR"
check_exists "$RIR_SEVERE_DIR"
check_exists "$CKPT_INIT"

# ============================================================
# 1) Train new severe-focused MaskV4 expert
# ============================================================
if [[ ! -f "$CKPT_OUT" || "$FORCE_TRAIN" == "1" ]]; then
  echo "[train] start NewSev severe-focused branch: $RUN_NAME"
  PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$TRAIN_PY" \
    --train_manifest "$TRAIN_MANIFEST" \
    --dev_manifest "$DEV_MANIFEST" \
    --mild_rir_dir "$RIR_MILD_DIR" \
    --severe_rir_dir "$RIR_SEVERE_DIR" \
    --noise_dir "$NOISE_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --ckpt_init "$CKPT_INIT" \
    --save "$CKPT_OUT" \
    --mode_probs "$MODE_PROBS" \
    --segment_sec "$SEGMENT_SEC" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --max_steps "$MAX_STEPS" \
    --eval_every "$EVAL_EVERY" \
    --train_max_utts "$TRAIN_MAX_UTTS" \
    --dev_max_utts "$DEV_MAX_UTTS" \
    --num_workers "$NUM_WORKERS" \
    --w_img "$W_IMG" \
    --w_early "$W_EARLY" \
    --gamma_max "$GAMMA_MAX" \
    --gate_bias_init "$GATE_BIAS_INIT" \
    --freeze_backbone_steps "$FREEZE_BACKBONE_STEPS" \
    "${detach_args[@]}" \
    --seed "$SEED" \
    --device "$DEVICE" \
    2>&1 | tee "$LOG_DIR/${RUN_NAME}__train_stdout.log"
else
  echo "[train/skip] checkpoint already exists: $CKPT_OUT"
fi

check_exists "$CKPT_OUT"

# ============================================================
# 2) Evaluate new expert on four conditions
# ============================================================
eval_one() {
  local cond="$1"
  local rir_dir="$2"
  local noise_dir_arg="$3"
  local out_csv="$OUT_DIR/${RUN_NAME}__${cond}.csv"

  run_or_force "$out_csv" \
    "$PYTHON_BIN" "$EVAL_PY" \
      --manifest "$TEST_MANIFEST" \
      --out_csv "$out_csv" \
      --rir_dir "$rir_dir" \
      --speech_root "$SPEECH_ROOT" \
      --speech_flat_root "$SPEECH_FLAT_ROOT" \
      --noise_dir "$noise_dir_arg" \
      --ckpt "$CKPT_OUT" \
      --device "$DEVICE" \
      --seed "$SEED" \
      --score_dry \
      "${limit_args[@]}" \
      --gamma_max "$GAMMA_MAX" \
      --gate_bias_init "$GATE_BIAS_INIT" \
      "${detach_args[@]}"
}

eval_one "rir_only_mild"   "$RIR_MILD_DIR"   ""
eval_one "rir_only_severe" "$RIR_SEVERE_DIR" ""
eval_one "both_mild"       "$RIR_MILD_DIR"   "$NOISE_DIR"
eval_one "both_severe"     "$RIR_SEVERE_DIR" "$NOISE_DIR"

# ============================================================
# 3) Optional listening audio export
# Existing run_sep_eval_rir_maskv4.py saves into outputs/sep_rir by save_tag.
# This is convenient for quick defense demo, but usually uses the eval script's
# own normalization. Use common-gain post-processing later if strict AB is needed.
# ============================================================
if [[ "$SAVE_WAVS" == "1" ]]; then
  echo "[listen] exporting listening wavs for $RUN_NAME, limit=$LISTEN_LIMIT"

  listen_one() {
    local cond="$1"
    local rir_dir="$2"
    local noise_dir_arg="$3"
    local out_csv="$OUT_DIR/debug_${RUN_NAME}__${cond}_listen${LISTEN_LIMIT}.csv"
    local tag="${RUN_NAME}__${cond}__listen${LISTEN_LIMIT}"

    PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$EVAL_PY" \
      --manifest "$TEST_MANIFEST" \
      --out_csv "$out_csv" \
      --rir_dir "$rir_dir" \
      --speech_root "$SPEECH_ROOT" \
      --speech_flat_root "$SPEECH_FLAT_ROOT" \
      --noise_dir "$noise_dir_arg" \
      --ckpt "$CKPT_OUT" \
      --device "$DEVICE" \
      --seed "$SEED" \
      --score_dry \
      --limit "$LISTEN_LIMIT" \
      --save_wavs \
      --save_tag "$tag" \
      --gamma_max "$GAMMA_MAX" \
      --gate_bias_init "$GATE_BIAS_INIT" \
      "${detach_args[@]}"
  }

  listen_one "rir_only_mild"   "$RIR_MILD_DIR"   ""
  listen_one "rir_only_severe" "$RIR_SEVERE_DIR" ""
  listen_one "both_mild"       "$RIR_MILD_DIR"   "$NOISE_DIR"
  listen_one "both_severe"     "$RIR_SEVERE_DIR" "$NOISE_DIR"

  echo "[listen] wavs are saved by eval script under outputs/sep_rir with save_tag prefix:"
  echo "         ${RUN_NAME}__<condition>__listen${LISTEN_LIMIT}"
fi

# ============================================================
# 4) Quick compare against no-mask using common utt_id
# ============================================================
echo "[summary] comparing new expert vs no-mask"
PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" - <<PY | tee "$SUMMARY_DIR/${RUN_NAME}__vs_nomask_summary.txt"
from pathlib import Path
import pandas as pd

run = "${RUN_NAME}"
out_dir = Path("${OUT_DIR}")
base_dir = Path("${BASE_TABLE_DIR}")
eval_limit = int("${EVAL_LIMIT}")

pairs = {
    "rir_only_mild": (
        base_dir / "V2__rir_only_mild_ft_v15_multicond4_nomask.csv",
        out_dir / f"{run}__rir_only_mild.csv",
    ),
    "rir_only_severe": (
        base_dir / "V2__rir_only_severe_ft_v15_multicond4_nomask.csv",
        out_dir / f"{run}__rir_only_severe.csv",
    ),
    "both_mild": (
        base_dir / "V2__both_mild_ft_v15_multicond4_nomask.csv",
        out_dir / f"{run}__both_mild.csv",
    ),
    "both_severe": (
        base_dir / "V2__both_severe_ft_v15_multicond4_nomask.csv",
        out_dir / f"{run}__both_severe.csv",
    ),
}

rows = []
for cond, (base_csv, new_csv) in pairs.items():
    if not base_csv.exists():
        raise FileNotFoundError(base_csv)
    if not new_csv.exists():
        raise FileNotFoundError(new_csv)

    b = pd.read_csv(base_csv)
    n = pd.read_csv(new_csv)

    # align by common utt_id, safer than just head(N)
    m = b[["utt_id", "sisdri_mean", "stoi_mean"]].rename(
        columns={"sisdri_mean": "nomask_sisdri", "stoi_mean": "nomask_stoi"}
    ).merge(
        n[["utt_id", "sisdri_mean", "stoi_mean"]].rename(
            columns={"sisdri_mean": "new_sisdri", "stoi_mean": "new_stoi"}
        ),
        on="utt_id",
        how="inner",
    )

    rows.append({
        "condition": cond,
        "n_common": len(m),
        "nomask_sisdri": m["nomask_sisdri"].mean(),
        "new_sisdri": m["new_sisdri"].mean(),
        "delta_sisdri": m["new_sisdri"].mean() - m["nomask_sisdri"].mean(),
        "nomask_stoi": m["nomask_stoi"].mean(),
        "new_stoi": m["new_stoi"].mean(),
        "delta_stoi": m["new_stoi"].mean() - m["nomask_stoi"].mean(),
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
Path("${SUMMARY_DIR}").mkdir(parents=True, exist_ok=True)
df.to_csv(Path("${SUMMARY_DIR}") / f"{run}__vs_nomask_summary.csv", index=False)
PY

# ============================================================
# 5) Optional oracle analysis with new expert
# ============================================================
if [[ "$RUN_ORACLE" == "1" ]]; then
  if [[ ! -f "$ORACLE_PY" ]]; then
    echo "[oracle/warn] missing $ORACLE_PY; skip oracle analysis."
    echo "              Put oracle_expert_selection.py in repo root to enable this step."
  else
    echo "[oracle] run oracle expert selection with new expert"

    ORACLE_OUT="$RUN_ROOT/oracle_with_new_expert"
    mkdir -p "$ORACLE_OUT"

    PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$ORACLE_PY" \
      --baseline_method nomask \
      --out_dir "$ORACLE_OUT" \
      --input rir_only_mild:nomask:"$BASE_TABLE_DIR/V2__rir_only_mild_ft_v15_multicond4_nomask.csv" \
      --input rir_only_mild:maskv4:"$BASE_TABLE_DIR/V2__rir_only_mild_ft_v15_multicond4_maskv4.csv" \
      --input rir_only_mild:modedloss:"$BASE_TABLE_DIR/V2__rir_only_mild_ft_v15_multicond4_modedloss.csv" \
      --input rir_only_mild:newsev:"$OUT_DIR/${RUN_NAME}__rir_only_mild.csv" \
      --input rir_only_severe:nomask:"$BASE_TABLE_DIR/V2__rir_only_severe_ft_v15_multicond4_nomask.csv" \
      --input rir_only_severe:maskv4:"$BASE_TABLE_DIR/V2__rir_only_severe_ft_v15_multicond4_maskv4.csv" \
      --input rir_only_severe:modedloss:"$BASE_TABLE_DIR/V2__rir_only_severe_ft_v15_multicond4_modedloss.csv" \
      --input rir_only_severe:newsev:"$OUT_DIR/${RUN_NAME}__rir_only_severe.csv" \
      --input both_mild:nomask:"$BASE_TABLE_DIR/V2__both_mild_ft_v15_multicond4_nomask.csv" \
      --input both_mild:maskv4:"$BASE_TABLE_DIR/V2__both_mild_ft_v15_multicond4_maskv4.csv" \
      --input both_mild:modedloss:"$BASE_TABLE_DIR/V2__both_mild_ft_v15_multicond4_modedloss.csv" \
      --input both_mild:newsev:"$OUT_DIR/${RUN_NAME}__both_mild.csv" \
      --input both_severe:nomask:"$BASE_TABLE_DIR/V2__both_severe_ft_v15_multicond4_nomask.csv" \
      --input both_severe:maskv4:"$BASE_TABLE_DIR/V2__both_severe_ft_v15_multicond4_maskv4.csv" \
      --input both_severe:modedloss:"$BASE_TABLE_DIR/V2__both_severe_ft_v15_multicond4_modedloss.csv" \
      --input both_severe:newsev:"$OUT_DIR/${RUN_NAME}__both_severe.csv" \
      2>&1 | tee "$SUMMARY_DIR/${RUN_NAME}__oracle_with_new_expert_stdout.log"
  fi
fi

echo "============================================================"
echo "[done] NewSev severe-focused branch pipeline finished"
echo "[ckpt]     $CKPT_OUT"
echo "[tables]   $OUT_DIR"
echo "[summary]  $SUMMARY_DIR"
echo "[demo]     $DEMO_DIR (metadata only; wavs are under outputs/sep_rir if SAVE_WAVS=1)"
echo "============================================================"
