#!/usr/bin/env python3
"""Build the deterministic 10,240-vocab pure single-char BMP SentencePiece (`model_type="char"`).

Implements Section 2 of `docs/mei-lm-v3-training-spec.md`:
  1. `vocab_size == 10,240` (4 control + 256 `<0x00>..<0xFF>` byte fallback + 9,980 BMP single chars).
  2. ZERO multi-character pieces and ZERO non-BMP single-token pieces (`ord(ch) <= 0xFFFF`).
  3. 100.00% single-token coverage of:
     - All 7,978 BMP standard characters in `8105.dict.yaml` (incl. Extension A & `'〇'`);
     - All BMP CJK characters present anywhere in `Qwen3` tokenizer (`8,688` union Hanzi);
     - All 95 printable ASCII characters (`0x20..0x7E`; `' '` stored as `'▁'`);
     - 26 Pinyin tone/umlaut vowels, 48 Greek letters, full-width CJK punctuation & math symbols.
  4. Exports `bmp_to_id.bin` (`uint16[65536]`, 128 KB) and verifies 100% bit-exact parity
     between `SentencePiece` and the O(1) `BMP_TO_ID` lookup across all 63,488 non-surrogate BMP chars!
"""

from __future__ import annotations

import argparse
import glob
import json
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as spm

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DICT_8105 = BASE_DIR.parent.parent / "data" / "raw" / "rime-ice" / "cn_dicts" / "8105.dict.yaml"
DEFAULT_RIME_DIR = BASE_DIR.parent.parent / "data" / "raw" / "rime-ice"


def gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def is_valid_bmp_char(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    if cp == 0x20:
        return True
    if (
        cp < 0x20
        or cp > 0xFFFF
        or cp in (0x7F, 0x2581, 0x2585, 0xFFFD)
        or (0xFDD0 <= cp <= 0xFDEF)
        or (cp & 0xFFFE) == 0xFFFE
    ):
        return False
    # Exclude Unicode Control/Format/Surrogate/Private-Use/Unassigned (C*) and non-0x20 Separators (Z*),
    # which SentencePiece reserves/skips and which fall back losslessly to `<0x..>` byte tokens.
    if unicodedata.category(ch)[0] in ("C", "Z"):
        return False
    return True


def load_8105_bmp(dict_path: Path) -> list[str]:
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
            ch = parts[0]
            if is_valid_bmp_char(ch):
                w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
                counts[ch] = max(counts.get(ch, 0), w)
    return [ch for ch, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def load_qwen3_bmp_cjk(teacher_name: str) -> list[str]:
    u2b = gpt2_unicode_to_bytes()
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(teacher_name, use_fast=True, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(teacher_name, use_fast=True)
    vocab = tok.get_vocab()

    cjk: set[str] = set()
    for piece in vocab:
        try:
            s = bytes(u2b[c] for c in piece).decode("utf-8")
        except Exception:
            continue
        for ch in s:
            if is_valid_bmp_char(ch) and (("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf") or ch == "〇"):
                cjk.add(ch)
    return sorted(cjk)


def load_rime_bmp_supplement(rime_dir: Path) -> list[str]:
    counts: dict[str, int] = {}
    for p in sorted(rime_dir.glob("**/*.yaml")):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line or line[0] in "#.-\t ":
                    continue
                w = line.split("\t", 1)[0].strip()
                for ch in w:
                    if is_valid_bmp_char(ch):
                        counts[ch] = counts.get(ch, 0) + 1
    return [ch for ch, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def build_exact_bmp_inventory(
    target_chars: int,
    hanzi_8105: list[str],
    qwen_cjk: list[str],
    corpus_counts: dict[str, int],
    rime_supp: list[str],
) -> list[str]:
    ascii_95 = [chr(cp) for cp in range(0x20, 0x7F)]
    pinyin_26 = list("üÜāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ")
    greek_48 = [chr(cp) for cp in range(0x0391, 0x03AA) if cp != 0x03A2] + [
        chr(cp) for cp in range(0x03B1, 0x03CA) if cp != 0x03C2
    ]
    punct_math = list(
        "，。？！：；、“”‘’（）【】《》〈〉「」『』〔〕—…·～￥€£°℃‰※"
        "±×÷≠≤≥≈≡∞√∑∏∂∇∈∉∩∪⊂⊃⊆⊇∧∨¬⇒⇔→←↑↓↔↕⊕⊗⊥∥∠△□○●★☆✓✗"
    )

    ordered: list[str] = []
    seen: set[str] = set()

    def add_all(seq) -> None:
        for ch in seq:
            if is_valid_bmp_char(ch) and ch not in seen:
                seen.add(ch)
                ordered.append(ch)

    # 1. Hard required core sets
    add_all(ascii_95)
    add_all(hanzi_8105)
    add_all(qwen_cjk)
    add_all(pinyin_26)
    add_all(greek_48)
    add_all(punct_math)
    assert len(ordered) <= target_chars, f"Core required BMP set ({len(ordered)}) exceeds {target_chars}"

    # 2. Corpus high-frequency BMP characters
    ranked_corpus = [ch for ch, _ in sorted(corpus_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    add_all(ranked_corpus)

    # 3. Deterministic dictionary & CJK unified ideograph fallback (guarantees exact size even in --smoke)
    if len(ordered) < target_chars:
        add_all(rime_supp)
    if len(ordered) < target_chars:
        add_all(chr(cp) for cp in range(0x4E00, 0xA000))

    assert len(ordered) >= target_chars, f"Insufficient BMP chars: {len(ordered)} < {target_chars}"
    return ordered[:target_chars]


def encode_with_bmp_table(text: str, bmp_to_id: np.ndarray, byte_to_id: np.ndarray) -> list[int]:
    out: list[int] = []
    for ch in text:
        cp = ord(ch)
        if cp <= 0xFFFF:
            tid = int(bmp_to_id[cp])
            if tid != 0xFFFF:
                out.append(tid)
                continue
        for b in ch.encode("utf-8"):
            out.append(int(byte_to_id[b]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=10_240)
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v3")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "tokenizer_10k_char")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--rime-dir", type=Path, default=DEFAULT_RIME_DIR)
    ap.add_argument("--teacher-tok", type=str, default="Qwen/Qwen3-0.6B-Base")
    args = ap.parse_args()

    assert args.vocab_size % 256 == 0 and args.vocab_size > 260
    target_chars = args.vocab_size - 260  # 4 control + 256 byte pieces
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hanzi_8105 = load_8105_bmp(args.dict_8105)
    qwen_cjk = load_qwen3_bmp_cjk(args.teacher_tok)
    counts_path = args.data_dir / "char_counts.json"
    corpus_counts: dict[str, int] = (
        json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.exists() else {}
    )
    rime_supp = load_rime_bmp_supplement(args.rime_dir) if args.rime_dir.exists() else []

    inventory = build_exact_bmp_inventory(
        target_chars=target_chars,
        hanzi_8105=hanzi_8105,
        qwen_cjk=qwen_cjk,
        corpus_counts=corpus_counts,
        rime_supp=rime_supp,
    )
    assert len(inventory) == target_chars

    # Write synthetic deterministic char-frequency training stream (strictly exact `target_chars` alphabet!)
    non_space = [ch for ch in inventory if ch != " "]
    with tempfile.TemporaryDirectory() as tmpd:
        spm_in = Path(tmpd) / "char_seed.txt"
        with open(spm_in, "w", encoding="utf-8") as f:
            # Decreasing repetition ensures token IDs follow priority/frequency rank cleanly
            for i in range(0, len(non_space), 64):
                chunk = "".join(non_space[i : i + 64])
                reps = 6 if i < 2048 else (4 if i < 6144 else 2)
                for _ in range(reps):
                    f.write(chunk + "\n")
            # Ensure space ' ' (0x20 -> '▁') has high frequency without trailing/empty line issues
            for _ in range(32):
                f.write("a b c d e f g\n")

        model_prefix = str(args.out_dir / "tokenizer")
        spm.SentencePieceTrainer.train(
            input=str(spm_in),
            model_prefix=model_prefix,
            model_type="char",
            vocab_size=args.vocab_size,
            character_coverage=1.0,
            hard_vocab_limit=True,
            byte_fallback=True,
            add_dummy_prefix=False,
            remove_extra_whitespaces=False,
            normalization_rule_name="identity",
            allow_whitespace_only_pieces=True,
            bos_id=1,
            eos_id=2,
            unk_id=0,
            pad_id=3,
        )

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")

    # --- Strict Invariant Verification (Section 2 Invariants 1-4) ---
    assert sp.vocab_size() == args.vocab_size, f"Expected {args.vocab_size}, got {sp.vocab_size()}"
    bmp_to_id = np.full(65536, 0xFFFF, dtype=np.uint16)
    byte_to_id = np.zeros(256, dtype=np.uint16)
    seen_chars: dict[str, int] = {}
    n_char_pieces = 0
    n_byte_pieces = 0

    for tid in range(sp.vocab_size()):
        if sp.is_control(tid) or sp.is_unknown(tid):
            continue
        p = sp.id_to_piece(tid)
        if sp.is_byte(tid):
            bval = int(p[3:5], 16)
            byte_to_id[bval] = tid
            n_byte_pieces += 1
        else:
            ch = " " if p == "\u2581" else p
            assert len(ch) == 1, f"Found multi-char piece at tid={tid}: {p!r}"
            assert ord(ch) <= 0xFFFF, f"Found non-BMP single piece at tid={tid}: {p!r}"
            assert ch not in seen_chars, f"Duplicate character mapping for {ch!r}: {seen_chars[ch]} vs {tid}"
            seen_chars[ch] = tid
            bmp_to_id[ord(ch)] = tid
            n_char_pieces += 1

    # Match SentencePiece's whitespace escape on literal U+2581 so all 63,488 BMP codepoints match 100%!
    assert bmp_to_id[0x20] != 0xFFFF
    bmp_to_id[0x2581] = bmp_to_id[0x20]

    assert n_byte_pieces == 256, f"Expected 256 byte pieces, got {n_byte_pieces}"
    assert n_char_pieces == target_chars, f"Expected {target_chars} char pieces, got {n_char_pieces}"

    cov_8105 = sum(1 for ch in hanzi_8105 if len(sp.encode(ch, out_type=int)) == 1 and not sp.is_byte(sp.encode(ch, out_type=int)[0]))
    cov_qwen = sum(1 for ch in qwen_cjk if len(sp.encode(ch, out_type=int)) == 1 and not sp.is_byte(sp.encode(ch, out_type=int)[0]))
    cov_ascii = sum(1 for cp in range(0x20, 0x7F) if len(sp.encode(chr(cp), out_type=int)) == 1 and not sp.is_byte(sp.encode(chr(cp), out_type=int)[0]))

    assert cov_8105 == len(hanzi_8105), f"8105 BMP coverage incomplete: {cov_8105}/{len(hanzi_8105)}"
    assert cov_qwen == len(qwen_cjk), f"Qwen3 BMP CJK coverage incomplete: {cov_qwen}/{len(qwen_cjk)}"
    assert cov_ascii == 95, f"Printable ASCII coverage incomplete: {cov_ascii}/95"

    # Exhaustive parity check across ALL 63,488 non-surrogate BMP codepoints + multi-char/Emoji strings!
    all_bmp = [chr(cp) for cp in range(0x10000) if not (0xD800 <= cp <= 0xDFFF)]
    sp_bmp = sp.encode(all_bmp, out_type=int)
    mismatches = 0
    for ch, s_ids in zip(all_bmp, sp_bmp):
        r_ids = encode_with_bmp_table(ch, bmp_to_id, byte_to_id)
        if s_ids != r_ids:
            mismatches += 1
    assert mismatches == 0, f"BMP_TO_ID parity failed on {mismatches}/63488 BMP codepoints!"

    probes = [
        "我用Rust写了一个输入法",
        "打开VSCode\n\t下一行    四个空格",
        "公元二〇二五年，学习率 α = 1.8e-3 → 收敛！",
        "Emoji 🚀😂❤️ 与非BMP生僻字 𠀀 测试",
    ]
    for pr in probes:
        s_ids = sp.encode(pr, out_type=int)
        r_ids = encode_with_bmp_table(pr, bmp_to_id, byte_to_id)
        assert s_ids == r_ids, f"Parity mismatch on {pr!r}"
        assert sp.decode(s_ids) == pr, f"Roundtrip decode mismatch on {pr!r}"
        print(f"  [OK] {pr!r} -> {len(s_ids)} toks: {sp.encode(pr, out_type=str)[:18]}")

    bmp_to_id.tofile(args.out_dir / "bmp_to_id.bin")
    meta = {
        "vocab_size": args.vocab_size,
        "model_type": "char",
        "bmp_single_char_tokens": n_char_pieces,
        "byte_fallback_tokens": n_byte_pieces,
        "multi_char_tokens": 0,
        "non_bmp_single_tokens": 0,
        "cov_8105_bmp": f"{cov_8105}/{len(hanzi_8105)}",
        "cov_qwen3_bmp_cjk": f"{cov_qwen}/{len(qwen_cjk)}",
        "cov_printable_ascii": f"{cov_ascii}/95",
        "exhaustive_bmp_63488_mismatches": 0,
    }
    with open(args.out_dir / "tokenizer_stats.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Tokenizer summary:", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
