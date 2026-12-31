#!/usr/bin/env python3
"""Train a char-level Chinese + English/code SentencePiece Unigram tokenizer.

Default v2 vocab size is 12,288 (48 x 256: exact Tensor Core & GGUF Q4_K_M/Q8_0
block alignment while leaving ~4,400 English/code subwords alongside 100% of
the top 7,500 standard Chinese characters).

Design invariants verified via assertions after training:
  1. `vocab_size == args.vocab_size` (multiple of 256 recommended).
  2. ZERO multi-character CJK tokens (eliminates BPE length bias on homophones
     and enables 1-step Trie-prefix-shared IME decoding + exact teacher marginalization).
  3. 100% single-token coverage of the top 7,500 standard Chinese characters
     from `8105.dict.yaml` (《通用规范汉字表》).
  4. `add_dummy_prefix=False`, `byte_fallback=True`, `normalization_rule_name=identity`
     so Python SentencePiece and llama.cpp C++ tokenize bit-identically.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import sentencepiece as spm

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DICT_8105 = BASE_DIR.parent.parent / "data" / "raw" / "rime-ice" / "cn_dicts" / "8105.dict.yaml"


def load_standard_hanzi(dict_path: Path, limit: int) -> list[str]:
    counts: dict[str, int] = {}
    in_body = False
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s == "...":
                in_body = True
                continue
            if not in_body or not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if not parts:
                continue
            ch = parts[0]
            if len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff"):
                w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
                counts[ch] = max(counts.get(ch, 0), w)
    ranked = [ch for ch, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ranked[:limit]


def is_cjk(ch: str) -> bool:
    return ("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=12_288)
    ap.add_argument("--top-hanzi", type=int, default=7_500)
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v2")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "tokenizer_12k")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hanzi = load_standard_hanzi(args.dict_8105, args.top_hanzi)
    print(f"Loaded {len(hanzi)} ranked standard Hanzi from {args.dict_8105}")

    # Guarantee every required Hanzi appears in the SPM input file as an isolated char
    spm_input = args.data_dir / "spm_train_with_hanzi.txt"
    with (
        open(args.data_dir / "spm_train.txt", "r", encoding="utf-8") as src,
        open(spm_input, "w", encoding="utf-8") as dst,
    ):
        for i in range(0, len(hanzi), 64):
            line = " ".join(hanzi[i : i + 64]) + "\n"
            for _ in range(3):
                dst.write(line)
        for line in src:
            dst.write(line)

    required_chars = "".join(hanzi) + (
        "，。？！：；、“”‘’（）【】《》—…·、"
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ".,?!:;()[]{}-_=+*/<>@#$%^&|~`\"'\\"
    )
    required_chars = "".join(dict.fromkeys(required_chars))

    model_prefix = str(args.out_dir / "tokenizer")
    spm.SentencePieceTrainer.train(
        input=str(spm_input),
        model_prefix=model_prefix,
        model_type="unigram",
        vocab_size=args.vocab_size,
        character_coverage=0.99995,
        required_chars=required_chars,
        byte_fallback=True,
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        normalization_rule_name="identity",
        split_by_unicode_script=True,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        input_sentence_size=1_200_000,
        shuffle_input_sentence=True,
        num_threads=min(16, max(1, args.threads)),
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3,
    )

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    assert sp.vocab_size() == args.vocab_size, f"Expected {args.vocab_size}, got {sp.vocab_size()}"

    multi_cjk = []
    single_cjk = 0
    en_pieces = []
    for tid in range(sp.vocab_size()):
        p = sp.id_to_piece(tid)
        cjk_n = sum(1 for c in p if is_cjk(c))
        if cjk_n > 1:
            multi_cjk.append((tid, p))
        elif cjk_n == 1 and len(p) == 1:
            single_cjk += 1
        elif p.replace("▁", "").isascii() and len(p.replace("▁", "")) >= 3:
            en_pieces.append(p)

    cov3000 = sum(1 for ch in hanzi[:3000] if len(sp.encode(ch)) == 1)
    cov7500 = sum(1 for ch in hanzi if len(sp.encode(ch)) == 1)

    print(f"Vocab size        : {sp.vocab_size()}")
    print(f"Single-char Hanzi : {single_cjk}")
    print(f"Multi-char CJK    : {len(multi_cjk)} (must be 0)")
    print(f"Top-3000 Hanzi 1t : {cov3000}/3000 ({100.0 * cov3000 / 3000:.2f}%)")
    print(f"Top-{len(hanzi)} Hanzi 1t : {cov7500}/{len(hanzi)} ({100.0 * cov7500 / len(hanzi):.2f}%)")
    print(f"English/code >=3c : {len(en_pieces)} pieces (sample: {en_pieces[:20]})")

    assert len(multi_cjk) == 0, f"Found unexpected multi-char CJK tokens: {multi_cjk[:10]}"
    assert cov3000 == 3000, f"Top-3000 Hanzi coverage incomplete: {cov3000}/3000"
    assert cov7500 == len(hanzi), f"Top-{len(hanzi)} Hanzi coverage incomplete: {cov7500}/{len(hanzi)}"

    for probe in [
        "有办法改进吗",
        "我用Rust开了一个新线程",
        "用rust写一个输入法",
        "遇到同音字导致短期内优先级反复翻转",
        "这个bug怎么解决？",
        "Python multiprocessing threading GPU CPU",
    ]:
        pcs = sp.encode(probe, out_type=str)
        print(f"  probe {probe!r} -> {len(pcs)} toks: {pcs}")

    meta = {
        "vocab_size": sp.vocab_size(),
        "single_cjk_tokens": single_cjk,
        "multi_cjk_tokens": len(multi_cjk),
        "top3000_single_tok": cov3000,
        "top7500_single_tok": cov7500,
        "english_subword_pieces_ge3": len(en_pieces),
    }
    with open(args.out_dir / "tokenizer_stats.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    os.remove(spm_input)


if __name__ == "__main__":
    main()
