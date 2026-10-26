#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# multicond4 uniform no-mask ablation pipeline
# ============================================================
#
# 這支 shell script 的用途：
#   1. 訓練一個「不使用 SeverityConditionedMask」的 multicond4 uniform 模型
#   2. 用與 thesis 主線一致的四條件設定進行評估
#   3. 輸出可直接和 baseline / 原版 multicond4 比較的 CSV summary
#
# 設計原則：
#   - 不修改任何舊檔案
#   - 以新增檔案方式做 no-mask ablation
#   - 保留既有資料流程、指標與輸出格式
#   - 評估端不加 `--internal_mask`
#
# 對應訓練腳本：
#   src/train_finetune_e2e_multicond4_nomask.py
#
# 這支 script 最主要是回答研究問題：
#   拿掉 SeverityConditionedMask 後，
#   both_mild 會不會比較不差？
#   severe 類條件的 gain 是否會消失？
#
# 使用方式：
#   chmod +x scripts/run_v15_multicond4_nomask_pipeline.sh
#   bash scripts/run_v15_multicond4_nomask_pipeline.sh
#
# 常用覆寫範例：
#   FORCE_TRAIN=1 FORCE_EVAL=1 bash scripts/run_v15_multicond4_nomask_pipeline.sh
#   DEVICE=cuda PYTHON_BIN=python bash scripts/run_v15_multicond4_nomask_pipeline.sh
#   LISTEN_LIMIT=0 bash scripts/run_v15_multicond4_nomask_pipeline.sh
# ============================================================

# ------------------------------------------------------------
# 1) 專案根目錄與 Python 執行環境
# ------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1337}"

# 是否強制重跑訓練 / 評估
FORCE_TRAIN="${FORCE_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

# ------------------------------------------------------------
# 2) 主線程式與資料路徑
# ------------------------------------------------------------
TRAIN_PY="${TRAIN_PY:-src/train_finetune_e2e_multicond4_nomask.py}"
EVAL_PY="${EVAL_PY:-src/run_sep_eval_rir.py}"

TRAIN_MANIFEST="${TRAIN_MANIFEST:-data/LibriMix2/Libri2Mix_train-clean-100_full/libri2mix_train-clean-100.csv}"
DEV_MANIFEST="${DEV_MANIFEST:-data/LibriMix2/Libri2Mix_dev_full/libri2mix_dev-clean.csv}"
TEST_MANIFEST="${TEST_MANIFEST:-data/LibriMix2/Libri2Mix_test_full/libri2mix_test-clean.csv}"

SPEECH_ROOT="${SPEECH_ROOT:-data/LibriSpeech}"
SPEECH_FLAT_ROOT="${SPEECH_FLAT_ROOT:-data/LibriSpeech_flat}"
NOISE_DIR="${NOISE_DIR:-data/WHAM_noise}"
RIR_MILD_DIR="${RIR_MILD_DIR:-data/RIR_bucket2_small/mild}"
RIR_SEVERE_DIR="${RIR_SEVERE_DIR:-data/RIR_bucket2_small/severe}"

# ------------------------------------------------------------
# 3) 訓練超參數（沿用 multicond4 uniform 主線）
# ------------------------------------------------------------
SEGMENT_SEC="${SEGMENT_SEC:-3.0}"
BATCH_SIZE="${BATCH_SIZE:-2}"
LR="${LR:-1e-4}"
MAX_STEPS="${MAX_STEPS:-8000}"
EVAL_EVERY="${EVAL_EVERY:-200}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEV_MAX_UTTS="${DEV_MAX_UTTS:-100}"

W_IMG="${W_IMG:-1.0}"
W_EARLY="${W_EARLY:-0.5}"
MODE_PROBS="${MODE_PROBS:-0.25,0.25,0.25,0.25}"

# ------------------------------------------------------------
# 4) 輸出路徑
# ------------------------------------------------------------
CKPT="${CKPT:-outputs/checkpoints/ft_v15_multicond4_nomask.pt}"
OUT_DIR="${OUT_DIR:-outputs/tables}"
LISTEN_LIMIT="${LISTEN_LIMIT:-5}"

mkdir -p "$(dirname "$CKPT")"
mkdir -p "$OUT_DIR"
mkdir -p outputs/sep_rir

# ------------------------------------------------------------
# 5) 輔助函式：檢查檔案是否存在
# ------------------------------------------------------------
check_exists() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    echo "[error] missing: $p" >&2
    exit 1
  fi
}

# ------------------------------------------------------------
# 6) 基本路徑檢查
# ------------------------------------------------------------
check_exists "$TRAIN_PY"
check_exists "$EVAL_PY"
check_exists "$TRAIN_MANIFEST"
check_exists "$DEV_MANIFEST"
check_exists "$TEST_MANIFEST"
check_exists "$SPEECH_ROOT"
check_exists "$SPEECH_FLAT_ROOT"
check_exists "$NOISE_DIR"
check_exists "$RIR_MILD_DIR"
check_exists "$RIR_SEVERE_DIR"

# ------------------------------------------------------------
# 7) 顯示目前設定，方便 log / handoff 回溯
# ------------------------------------------------------------
echo "[info] repo root      : $REPO_ROOT"
echo "[info] train script   : $TRAIN_PY"
echo "[info] eval script    : $EVAL_PY"
echo "[info] checkpoint     : $CKPT"
echo "[info] train manifest : $TRAIN_MANIFEST"
echo "[info] dev manifest   : $DEV_MANIFEST"
echo "[info] test manifest  : $TEST_MANIFEST"
echo "[info] speech_root    : $SPEECH_ROOT"
echo "[info] speech_flat    : $SPEECH_FLAT_ROOT"
echo "[info] noise_dir      : $NOISE_DIR"
echo "[info] rir_mild_dir   : $RIR_MILD_DIR"
echo "[info] rir_severe_dir : $RIR_SEVERE_DIR"
echo "[info] device         : $DEVICE"
echo "[info] seed           : $SEED"
echo "[info] max_steps      : $MAX_STEPS"
echo "[info] eval_every     : $EVAL_EVERY"
echo "[info] mode_probs     : $MODE_PROBS"
echo "[info] listen_limit   : $LISTEN_LIMIT"
echo

# ------------------------------------------------------------
# 8) 若需要，執行訓練
# ------------------------------------------------------------
if [[ "$FORCE_TRAIN" == "1" || ! -f "$CKPT" ]]; then
  echo "[train] start v15 multicond4 uniform no-mask fine-tuning"
  PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$TRAIN_PY" \
    --train_manifest "$TRAIN_MANIFEST" \
    --dev_manifest "$DEV_MANIFEST" \
    --mild_rir_dir "$RIR_MILD_DIR" \
    --severe_rir_dir "$RIR_SEVERE_DIR" \
    --noise_dir "$NOISE_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --save "$CKPT" \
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
    --seed "$SEED"
else
  echo "[train] skip because checkpoint already exists: $CKPT"
fi

# ------------------------------------------------------------
# 9) 評估輔助函式
# ------------------------------------------------------------
run_or_force() {
  local out_csv="$1"
  shift

  if [[ "$FORCE_EVAL" == "1" ]]; then
    echo "[rerun] $out_csv"
    PYTHONPATH="$REPO_ROOT" "$@"
  elif [[ -f "$out_csv" ]]; then
    echo "[skip] already exists: $out_csv"
  else
    echo "[run] $out_csv"
    PYTHONPATH="$REPO_ROOT" "$@"
  fi
}

# ------------------------------------------------------------
# 10) 四條件評估（注意：no-mask 版本不加 --internal_mask）
# ------------------------------------------------------------
run_or_force "$OUT_DIR/V2__rir_only_mild_ft_v15_multicond4_nomask.csv" \
  "$PYTHON_BIN" "$EVAL_PY" \
    --manifest "$TEST_MANIFEST" \
    --out_csv "$OUT_DIR/V2__rir_only_mild_ft_v15_multicond4_nomask.csv" \
    --rir_dir "$RIR_MILD_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --noise_dir "" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --score_dry

run_or_force "$OUT_DIR/V2__rir_only_severe_ft_v15_multicond4_nomask.csv" \
  "$PYTHON_BIN" "$EVAL_PY" \
    --manifest "$TEST_MANIFEST" \
    --out_csv "$OUT_DIR/V2__rir_only_severe_ft_v15_multicond4_nomask.csv" \
    --rir_dir "$RIR_SEVERE_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --noise_dir "" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --score_dry

run_or_force "$OUT_DIR/V2__both_mild_ft_v15_multicond4_nomask.csv" \
  "$PYTHON_BIN" "$EVAL_PY" \
    --manifest "$TEST_MANIFEST" \
    --out_csv "$OUT_DIR/V2__both_mild_ft_v15_multicond4_nomask.csv" \
    --rir_dir "$RIR_MILD_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --noise_dir "$NOISE_DIR" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --score_dry

run_or_force "$OUT_DIR/V2__both_severe_ft_v15_multicond4_nomask.csv" \
  "$PYTHON_BIN" "$EVAL_PY" \
    --manifest "$TEST_MANIFEST" \
    --out_csv "$OUT_DIR/V2__both_severe_ft_v15_multicond4_nomask.csv" \
    --rir_dir "$RIR_SEVERE_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --noise_dir "$NOISE_DIR" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --score_dry

# ------------------------------------------------------------
# 11) 選擇性輸出少量聽感用 wav
# ------------------------------------------------------------
if [[ "$LISTEN_LIMIT" -gt 0 ]]; then
  echo
  echo "[listen] exporting small listening set (limit=$LISTEN_LIMIT)"

  PYTHONPATH="$REPO_ROOT" "$PYTHON_BIN" "$EVAL_PY" \
    --manifest "$TEST_MANIFEST" \
    --out_csv "$OUT_DIR/debug_both_mild_ft_v15_multicond4_nomask_listen${LISTEN_LIMIT}.csv" \
    --rir_dir "$RIR_MILD_DIR" \
    --speech_root "$SPEECH_ROOT" \
    --speech_flat_root "$SPEECH_FLAT_ROOT" \
    --noise_dir "$NOISE_DIR" \
    --ckpt "$CKPT" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --score_dry \
    --limit "$LISTEN_LIMIT" \
    --save_wavs \
    --save_tag "ft_v15_multicond4_nomask_both_mild_listen${LISTEN_LIMIT}"
fi

# ------------------------------------------------------------
# 12) 與 baseline 比較 summary
# ------------------------------------------------------------
echo
echo "============================================================"
echo "[summary] multicond4 uniform no-mask FT versus baseline"

"$PYTHON_BIN" - <<'PY'
import pandas as pd
from pathlib import Path

pairs = [
    ("rir_only_mild",
     "outputs/tables/V2__rir_only_mild_baseline.csv",
     "outputs/tables/V2__rir_only_mild_ft_v15_multicond4_nomask.csv"),
    ("rir_only_severe",
     "outputs/tables/V2__rir_only_severe_baseline.csv",
     "outputs/tables/V2__rir_only_severe_ft_v15_multicond4_nomask.csv"),
    ("both_mild",
     "outputs/tables/V2__both_mild_baseline.csv",
     "outputs/tables/V2__both_mild_ft_v15_multicond4_nomask.csv"),
    ("both_severe",
     "outputs/tables/V2__both_severe_baseline.csv",
     "outputs/tables/V2__both_severe_ft_v15_multicond4_nomask.csv"),
]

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
]

rows = []
for name, b_path, f_path in pairs:
    pb, pf = Path(b_path), Path(f_path)
    if not pb.is_file() or not pf.is_file():
        continue

    b = pd.read_csv(pb)
    f = pd.read_csv(pf)

    usable_cols = [c for c in preferred_cols if c in b.columns and c in f.columns]
    b_mean = b[usable_cols].mean(numeric_only=True)
    f_mean = f[usable_cols].mean(numeric_only=True)
    d_mean = f_mean - b_mean

    rows.append(pd.Series(name=f"{name}_BASE", data=b_mean))
    rows.append(pd.Series(name=f"{name}_FT", data=f_mean))
    rows.append(pd.Series(name=f"{name}_DELTA", data=d_mean))

if rows:
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(out.round(4).to_string())
else:
    print("[warn] no summary rows available")
PY

echo
echo "[done] v15 multicond4 uniform no-mask pipeline finished."
