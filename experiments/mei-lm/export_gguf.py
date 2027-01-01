#!/usr/bin/env python3
"""Export HuggingFace Qwen3ForCausalLM + SentencePiece checkpoint to F16, Q8_0, and Q4_K_M GGUF.

Explicitly sets `tokenizer.ggml.add_space_prefix = False` so llama.cpp C++ tokenization
matches Python SentencePiece bit-for-bit (`add_dummy_prefix=False`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", type=str, default="mei-15m")
    ap.add_argument(
        "--llama-dir",
        type=Path,
        default=Path(
            "/root/.gemini/antigravity-cli/brain/106d61b7-a0b4-4d3d-8e29-f4aff935f342/scratch/qwen_bench/llama.cpp"
        ),
    )
    ap.add_argument("--skip-quantize", action="store_true", default=False)
    args = ap.parse_args()

    sys.path.insert(0, str(args.llama_dir / "gguf-py"))
    sys.path.insert(0, str(args.llama_dir))
    import gguf  # noqa: E402
    from conversion.qwen import Qwen3Model  # noqa: E402

    class MeiQwen3Model(Qwen3Model):
        model_arch = gguf.MODEL_ARCH.QWEN3

        def set_vocab(self) -> None:
            super().set_vocab()
            self.gguf_writer.add_add_space_prefix(False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = args.out_dir / f"{args.name}-f16.gguf"
    q8_path = args.out_dir / f"{args.name}-q8_0.gguf"
    q4_path = args.out_dir / f"{args.name}-q4_k_m.gguf"

    hparams = MeiQwen3Model.load_hparams(args.hf_dir, False)
    converter = MeiQwen3Model(
        dir_model=args.hf_dir,
        ftype=gguf.LlamaFileType.MOSTLY_F16,
        fname_out=f16_path,
        hparams=hparams,
    )
    converter.write()
    print(f"Wrote F16 GGUF: {f16_path} ({f16_path.stat().st_size / 1e6:.2f} MB)")

    if args.skip_quantize:
        return

    bin_dir = args.llama_dir / "build" / "bin"
    quantize_bin = bin_dir / "llama-quantize"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    for qtype, dst in [("Q8_0", q8_path), ("Q4_K_M", q4_path)]:
        subprocess.run([str(quantize_bin), str(f16_path), str(dst), qtype], env=env, check=True)
        print(f"Wrote {qtype:6s} GGUF: {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
