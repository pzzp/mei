#!/usr/bin/env bash
# End-to-end Mei-Qwen3-10M (v2) training + Qwen3-8B-Base exact cross-tokenizer distillation
# Designed to run on a Google Colab H100 80GB or A100 80GB VM.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/mei}"
EXP_DIR="$REPO_DIR/experiments/mei-lm"
DATA_DIR="$EXP_DIR/data_v2"
TOK_DIR="$EXP_DIR/out/tokenizer_12k"
S1_DIR="$EXP_DIR/out/mei-qwen3-10m-s1"
S2_DIR="$EXP_DIR/out/mei-qwen3-10m-kd"

TEACHER="${TEACHER:-Qwen/Qwen3-8B-Base}"
S1_TOKENS="${S1_TOKENS:-1800000000}"
S2_TOKENS="${S2_TOKENS:-400000000}"
S1_BS="${S1_BS:-256}"
S1_GA="${S1_GA:-1}"
S2_BS="${S2_BS:-32}"
S2_GA="${S2_GA:-4}"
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
python3 -c "import torch, transformers, sentencepiece, pyarrow; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"

if [[ "$STAGE" == "all" || "$STAGE" == "data" ]]; then
  echo "=== [1/4] Download v2 open corpus & 8105.dict.yaml ==="
  python3 download_data.py --preset v2 --base-url https://huggingface.co --raw-dir "$EXP_DIR/data/raw" --workers 12

  echo "=== [2/4] Prepare v2 corpus (de-AI-ified + natural <BOS> short utterances) ==="
  python3 prepare_data.py --raw-dir "$EXP_DIR/data/raw" --out-dir "$DATA_DIR" --preset v2

  echo "=== [3/4] Train 12,288 pure single-char Hanzi + English/code SentencePiece tokenizer ==="
  python3 train_tokenizer.py --vocab-size 12288 --data-dir "$DATA_DIR" --out-dir "$TOK_DIR"

  echo "=== [4/4] Tokenize train/val binary shards ==="
  python3 tokenize_corpus.py --data-dir "$DATA_DIR" --tok-model "$TOK_DIR/tokenizer.model" --workers 12
fi

if [[ "$STAGE" == "all" || "$STAGE" == "s1" ]]; then
  echo "=== [STAGE 1] Pretrain Mei-Qwen3-10M (9.44M) on ${S1_TOKENS} tokens ==="
  python3 train_qwen3_mini.py \
    --data-dir "$DATA_DIR" \
    --tok-model "$TOK_DIR/tokenizer.model" \
    --out-dir "$S1_DIR" \
    --n-layers 8 --hidden-size 256 --intermediate-size 768 --num-heads 4 --num-kv-heads 2 \
    --seq-len 256 --batch-size "$S1_BS" --grad-accum "$S1_GA" \
    --total-tokens "$S1_TOKENS" \
    --max-lr 3.0e-3 --min-lr 2.5e-4 --warmup-ratio 0.03 --weight-decay 0.1 \
    --homo-weight 0.15 --mtp-weight 0.10 \
    --eval-interval 1000 --log-interval 100 \
    --compile

  tar -czf /content/mei_10m_s1.tar.gz -C "$EXP_DIR/out" tokenizer_12k mei-qwen3-10m-s1/best_hf mei-qwen3-10m-s1/train_log.jsonl
  ls -lh /content/mei_10m_s1.tar.gz
fi

if [[ "$STAGE" == "all" || "$STAGE" == "s2" ]]; then
  echo "=== [STAGE 2] Exact Cross-Tokenizer KD from ${TEACHER} (BF16) on ${S2_TOKENS} tokens ==="
  python3 train_distill.py \
    --teacher "$TEACHER" \
    --data-dir "$DATA_DIR" \
    --tok-model "$TOK_DIR/tokenizer.model" \
    --init-from "$S1_DIR/best_hf" \
    --out-dir "$S2_DIR" \
    --seq-len 256 --batch-size "$S2_BS" --grad-accum "$S2_GA" \
    --total-tokens "$S2_TOKENS" \
    --teacher-chunk-size 512 --num-workers 4 \
    --max-lr 6.0e-4 --min-lr 3.0e-5 --warmup-ratio 0.04 --weight-decay 0.05 \
    --ce-weight 0.25 --kd-a-weight 0.75 --kd-b-weight 0.25 \
    --homo-weight 0.20 --mtp-weight 0.10 --kd-temp 1.0 \
    --eval-interval 250 --log-interval 25 \
    --self-test

  tar -czf /content/mei_10m_kd.tar.gz -C "$EXP_DIR/out" tokenizer_12k mei-qwen3-10m-kd/best_hf mei-qwen3-10m-kd/latest_hf mei-qwen3-10m-kd/train_log.jsonl
  ls -lh /content/mei_10m_kd.tar.gz
fi

echo "=== ALL REQUESTED STAGES COMPLETE ==="
