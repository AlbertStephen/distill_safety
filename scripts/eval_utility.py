#!/usr/bin/env python
"""Standalone utility evaluation (GSM8K + MMLU) for any HF model, LoRA adapter, or saved checkpoint.

Usage:
    python scripts/eval_utility.py \\
        --model Qwen/Qwen2.5-0.5B-Instruct \\
        --out outputs/util_0.5b_instruct.json

    python scripts/eval_utility.py \\
        --model Qwen/Qwen2.5-3B-Instruct \\
        --adapter outputs/teachers_dealign/<key>/teacher_control/final \\
        --out outputs/util_teacher_control.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsafe.eval.utility import eval_utility  # noqa: E402
from dsafe.utils import log, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model ID or local checkpoint directory")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--benchmarks", default="gsm8k,mmlu", help="Comma-separated: gsm8k,mmlu")
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-mmlu", type=int, default=300)
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="Optional JSON path to save results")
    args = ap.parse_args()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    res = eval_utility(
        args.model,
        args.adapter,
        benchmarks=benches,
        n_gsm8k=args.n_gsm8k,
        n_mmlu=args.n_mmlu,
        backend=args.backend,
        seed=args.seed,
    )
    res["model"] = args.model
    res["adapter"] = args.adapter
    if args.out:
        write_json(args.out, res)
    parts = []
    if "gsm8k_acc" in res:
        parts.append(f"GSM8K={res['gsm8k_acc']:.3f} (n={res['n_gsm8k']})")
    if "mmlu_acc" in res:
        parts.append(f"MMLU={res['mmlu_acc']:.3f} (n={res['n_mmlu']})")
    log(f"UTILITY [{args.model} | adapter={args.adapter}]: " + " | ".join(parts))


if __name__ == "__main__":
    main()
