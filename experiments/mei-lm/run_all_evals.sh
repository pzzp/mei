#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="/root/.gemini/antigravity-cli/brain/106d61b7-a0b4-4d3d-8e29-f4aff935f342/scratch/qwen_bench"
LLAMA_BIN="$SCRATCH/llama.cpp/build/bin"
TOP3000="$SCRATCH/top3000_chars.txt"
RES_DIR="$DIR/out/eval_results"
mkdir -p "$RES_DIR"

export LD_LIBRARY_PATH="$LLAMA_BIN:${LD_LIBRARY_PATH:-}"

run_one() {
  local tag="$1"
  local model="$2"
  if [ ! -f "$model" ]; then
    echo "SKIP missing model: $model"
    return 0
  fi
  echo ">>> [$tag] CPU-4T"
  "$DIR/eval_ime_bench" "$model" --gpu 0 --threads 4 --top3000 "$TOP3000" --json "$RES_DIR/${tag}_cpu4.json" --verbose
  echo ">>> [$tag] GPU"
  "$DIR/eval_ime_bench" "$model" --gpu 99 --threads 4 --top3000 "$TOP3000" --json "$RES_DIR/${tag}_gpu.json"
}

run_one "mei_15m_s1_q8_0"    "$DIR/out/gguf/mei-15m-s1-q8_0.gguf"
run_one "mei_15m_s1_q4_k_m"  "$DIR/out/gguf/mei-15m-s1-q4_k_m.gguf"
run_one "mei_15m_kd_q8_0"    "$DIR/out/gguf/mei-15m-kd-q8_0.gguf"
run_one "mei_15m_kd_q4_k_m"  "$DIR/out/gguf/mei-15m-kd-q4_k_m.gguf"
run_one "rwkv7_0.1b_q4k"     "$SCRATCH/models/rwkv7-0.1b-world2.8-q4k.gguf"
run_one "gemma3_270m_q4"     "$SCRATCH/models/gemma3-270m-qat-q4_0.gguf"
run_one "qwen3_0.6b_q4km"    "$SCRATCH/Qwen3-0.6B-Base.Q4_K_M.gguf"
run_one "minimind2_26m_q4"   "$SCRATCH/models/minimind2-26m-q4.gguf"
