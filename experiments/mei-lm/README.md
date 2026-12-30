# Mei-LM Experiment: Custom Ultra-Light IME Language Model (`Mei-Qwen3-36M`)

End-to-end reproducible experiment training a purpose-built **36.38M-parameter** Chinese + ZH/EN code-mixed causal language model (`Qwen3` GQA architecture + 16,000 char-level Chinese / English-code SentencePiece vocabulary) for ultra-low-latency IME contextual reranking on both laptop CPUs and desktop GPUs via `llama.cpp` GGUF.

See [REPORT.md](./REPORT.md) for the complete training curve, 71-case IME accuracy breakdown, and CPU/GPU latency comparison against `mei-core` 3-gram, `RWKV7-0.1B`, `Gemma-3-270M`, `Qwen3-0.6B-Base`, and `MiniMind2-26M`.

## Pipeline Overview

1. **Corpus preparation** ([prepare_data.py](./prepare_data.py)):
   - Curates open Chinese + colloquial Q&A + dialogue/coding corpora (`Zhihu-KOL`, `smoltalk-chinese`, `Fineweb-Edu-Chinese-V2.1` `4_5` & `3_4`) into 32 shuffled buckets with deterministic 99% / 1% document-level train/val split.
2. **Tokenizer** ([train_tokenizer.py](./train_tokenizer.py)):
   - Trains a 16,000-vocab SentencePiece Unigram tokenizer (`add_dummy_prefix=False`, `byte_fallback=True`, `identity` normalization) with **0 multi-char CJK tokens**, **100% single-token coverage of the top 7,500 standard Chinese characters**, and ~6k English/code subwords.
3. **Binary encoding** ([tokenize_corpus.py](./tokenize_corpus.py)):
   - Parallel document-shuffled encoding into `uint16` memmap binaries (`data/train.bin`, `data/val.bin`).
4. **Pretraining** ([train_qwen3_mini.py](./train_qwen3_mini.py)):
   - Trains `Mei-Qwen3-36M` (`10L × 512D × 1408 FF`, GQA `8Q:2KV`, QK-Norm, SwiGLU, RoPE, tied 16k embeddings) in BF16 with FlashAttention SDPA + `torch.compile` + cosine LR decay, logging periodic held-out perplexity and live IME probes.
5. **GGUF export & quantization** ([export_gguf.py](./export_gguf.py)):
   - Exports HuggingFace checkpoint to F16 GGUF (setting `tokenizer.ggml.add_space_prefix=False` for bit-exact Python/C++ tokenization parity) and quantizes to `Q8_0` and `Q4_K_M` via `llama-quantize`.
6. **Unified 71-case IME benchmark** ([eval_ime_bench.cpp](./eval_ime_bench.cpp), [run_all_evals.sh](./run_all_evals.sh)):
   - Evaluates 5 suites (single-char context, full-sentence rerank incl. all 4 `mei-cli eval` misses, 2-char homophones, user trailing-prefix/jianpin, and 20 strictly unseen generalization cases) plus synced CPU-4T & GPU Trie-collapsed latency.
