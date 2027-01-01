#!/usr/bin/env bash
# End-to-end Mei-15M (v3) pretraining + Qwen3-8B-Base 4D Tree-Masked Crossing-Cover KD
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/mei}"
EXP_DIR="$REPO_DIR/experiments/mei-lm"
DATA_DIR="$EXP_DIR/data_v3"
TOK_DIR="$EXP_DIR/out/tokenizer_10k_char"
S1_DIR="$EXP_DIR/out/mei-15m-s1"
S2_DIR="$EXP_DIR/out/mei-15m-kd"

TEACHER="${TEACHER:-Qwen/Qwen3-8B-Base}"
S1_TOKENS="${S1_TOKENS:-1500000000}"
S2_TOKENS="${S2_TOKENS:-160000000}"
S1_BS="${S1_BS:-128}"
S1_GA="${S1_GA:-2}"
S2_BS="${S2_BS:-16}"
S2_GA="${S2_GA:-8}"
STAGE="${STAGE:-all}"

cd "$EXP_DIR"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== GPU & Environment ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 - <<'PY' || pip install -q --upgrade "transformers>=4.51.0" sentencepiece pyarrow
import transformers, sentencepiece, pyarrow
from transformers import Qwen3Config, Qwen3ForCausalLM
print("Deps OK:", transformers.__version__, sentencepiece.__version__)
PY

if [[ "$STAGE" == "all" || "$STAGE" == "data" ]]; then
  echo "=== [1/4] Download open corpus & 8105.dict.yaml ==="
  python3 download_data.py --preset v2 --base-url https://huggingface.co --raw-dir "$EXP_DIR/data/raw" --workers 12

  echo "=== [2/4] Prepare v3 corpus (de-AI-ified + CJK-ASCII zero-space + <BOS> short utterances) ==="
  python3 prepare_data.py --raw-dir "$EXP_DIR/data/raw" --out-dir "$DATA_DIR"

  echo "=== [3/4] Build deterministic 10,240 pure single-char BMP tokenizer ==="
  python3 train_tokenizer.py --vocab-size 10240 --data-dir "$DATA_DIR" --out-dir "$TOK_DIR" --teacher-tok "$TEACHER"

  echo "=== [4/4] Pack <BOS>-anchored uint16[N_blocks, 256] shards ==="
  python3 tokenize_corpus.py --data-dir "$DATA_DIR" --tok-model "$TOK_DIR/tokenizer.model" --workers 12
fi

if [[ "$STAGE" == "all" || "$STAGE" == "s1" ]]; then
  echo "=== [STAGE 1] Pretrain Mei-15M (14.43M) on ${S1_TOKENS} tokens ==="
  python3 train_qwen3_mini.py \
    --data-dir "$DATA_DIR" \
    --tok-model "$TOK_DIR/tokenizer.model" \
    --out-dir "$S1_DIR" \
    --n-layers 12 --hidden-size 256 --intermediate-size 1024 --num-heads 4 --num-kv-heads 2 \
    --seq-len 256 --batch-size "$S1_BS" --grad-accum "$S1_GA" \
    --total-tokens "$S1_TOKENS" \
    --max-lr 1.8e-3 --min-lr 1.2e-4 --warmup-ratio 0.03 --weight-decay 0.1 \
    --homo-weight 0.20 --mtp-weight 0.10 \
    --eval-interval 500 --log-interval 50 \
    --self-test --compile
fi

if [[ "$STAGE" == "all" || "$STAGE" == "s2" ]]; then
  echo "=== [STAGE 2] 4D Tree-Masked Exact Crossing-Cover KD from ${TEACHER} (T=1.0) ==="
  python3 train_distill.py \
    --teacher "$TEACHER" \
    --data-dir "$DATA_DIR" \
    --tok-model "$TOK_DIR/tokenizer.model" \
    --init-from "$S1_DIR/best_hf" \
    --out-dir "$S2_DIR" \
    --seq-len 256 --tree-len 384 --batch-size "$S2_BS" --grad-accum "$S2_GA" \
    --total-tokens "$S2_TOKENS" \
    --teacher-chunk-size 512 --num-workers 4 \
    --max-lr 3.0e-4 --min-lr 2.0e-5 --warmup-ratio 0.04 --weight-decay 0.05 \
    --kd-weight 1.0 --syl-kl-weight 0.20 --ce-weight 0.05 \
    --eval-interval 250 --log-interval 25 \
    --self-test
fi

echo "=== ALL REQUESTED STAGES COMPLETE ==="
