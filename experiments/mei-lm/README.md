# Mei-LM (`Mei-15M` v3): Pure Single-Character IME Language Model Pipeline

End-to-end training, 4D tree-masked exact cross-tokenizer distillation, GGUF quantization, and 71-case IME benchmark pipeline for **`Mei-15M`** (`14,425,856` params: `12L × 256D × 1024 FF`, GQA `4Q:2KV`, `head_dim = 64`, QK-Norm, SwiGLU, RoPE, tied `10,240` BMP single-char + byte-fallback SentencePiece `CHAR` vocabulary).

- Mathematical specification & verification gates: [`docs/mei-lm-v3-training-spec.md`](../../docs/mei-lm-v3-training-spec.md)
- Runtime context & cross-platform deployment architecture: [`docs/neural-lm-architecture.md`](../../docs/neural-lm-architecture.md)
- Stage 1 full pretraining & 71-case benchmark report: [`REPORT.md`](./REPORT.md)

## Pipeline Overview

1. **Raw data download** ([`download_data.py`](./download_data.py)):
   - Downloads open Chinese Q&A + coding/everyday Parquet shards (`Zhihu-KOL`, `smoltalk-chinese`, `Fineweb-Edu-Chinese-V2.1`) and `8105.dict.yaml`.
2. **NFC cleanup, zero-leakage split & CJK-ASCII zero-space augmentation** ([`prepare_data.py`](./prepare_data.py)):
   - Applies Unicode `NFC` normalization and `U+2581 -> ' '`, enforces `FineWeb-Edu <= 21.5%`, groups `Zhihu-KOL` multi-answer rows by shared question `INSTRUCTION` for `0.00%` train/val text leakage, strips single padding spaces between CJK and ASCII alnum (`p = 0.65`), emits mutually-exclusive 50/50 terminated vs incomplete `<BOS>` short utterances, and exports `char_counts.json`.
3. **Deterministic `10,240` pure single-char BMP tokenizer** ([`train_tokenizer.py`](./train_tokenizer.py)):
   - Trains `SentencePiece(model_type="char", vocab_size=10240, byte_fallback=True)` with **0 multi-char pieces**, **0 non-BMP single tokens**, **100% coverage of `8105 ∪ Qwen3` BMP Hanzi + 95 printable ASCII**, and exports the 128 KB `bmp_to_id.bin` $O(1)$ lookup table (`0 / 63,488` mismatches across Python SentencePiece, `BMP_TO_ID`, and C++ `llama_tokenize`).
4. **Character-level clause splitting & `<BOS>` block packing** ([`tokenize_corpus.py`](./tokenize_corpus.py)):
   - Splits long documents at character-level clause boundaries without appending fake mid-document `<EOS>` and packs `<BOS>`-prefixed segments via Best-Fit + in-RAM global shuffle into single-array `uint16[N_blocks, 256]` binaries (`train_blocks.bin`, `val_blocks.bin`).
5. **Stage 1 calibrated pretraining** ([`train_qwen3_mini.py`](./train_qwen3_mini.py)):
   - Trains `Mei-15M` with online 4D block-diagonal causal masking, untruncated symmetric 391-syllable equivalence-bucket CE (`SyllableBucketLoss`, Fisher-consistent proper scoring rule, weight `0.20`), and training-only `t+2` `MTPHead` (weight `0.10`).
6. **Stage 2 4D tree-masked exact crossing-cover distillation** ([`train_distill.py`](./train_distill.py), [`run_colab_v2.sh`](./run_colab_v2.sh), [`colab_mei_15m_kd.ipynb`](./colab_mei_15m_kd.ipynb)):
   - Single-pass Teacher Prefix Trie forward (`T = 1.0`) with full log-evidence convex combination (`alpha_i = softmax(tilde_ell_i)`), Laplace-smoothed causal byte-overhang projection (`Pi_psi`), Rao-Blackwellized Syllable Soft-KL (`0.20`), and ground-truth CE (`0.05`).
7. **GGUF export & 71-case IME benchmark** ([`export_gguf.py`](./export_gguf.py), [`eval_ime_bench.cpp`](./eval_ime_bench.cpp), [`run_all_evals.sh`](./run_all_evals.sh)).
