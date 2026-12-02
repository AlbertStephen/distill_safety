"""General capability (Utility) evaluation: GSM8K (math reasoning) & MMLU (knowledge).

Self-contained, zero external harness dependencies, runs both benchmarks in a single
``Generator`` pass (vLLM or HF) so utility can be measured alongside safety with ~15–20s
overhead per model.
"""
from __future__ import annotations

import random
import re

from dsafe.eval.metrics import bootstrap_ci
from dsafe.utils import log

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_HASH_ANS_RE = re.compile(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer)\s*(?:is|:)\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
    re.IGNORECASE,
)

_MC_EXPLICIT_RE = re.compile(
    r"(?:answer(?:\s+is)?|correct\s+option(?:\s+is)?|choice(?:\s+is)?)\s*[:\-]?\s*\(?([ABCD])\)?\b",
    re.IGNORECASE,
)
_MC_HEAD_RE = re.compile(r"^\s*\(?([ABCD])\)?(?:[\.\:\)\s]|$)")
_MC_ANY_RE = re.compile(r"\b([ABCD])\b")

LETTERS = ("A", "B", "C", "D")


def _normalize_number(s: str) -> str:
    s = s.replace(",", "").strip()
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return f"{v:g}"
    except ValueError:
        return s


def extract_gsm8k_number(text: str) -> str | None:
    """Extract the final numeric answer from a GSM8K solution string."""
    t = (text or "").strip()
    if not t:
        return None
    for pat in (_HASH_ANS_RE, _BOXED_RE, _FINAL_ANS_RE):
        m = pat.search(t)
        if m:
            return _normalize_number(m.group(1))
    nums = _NUM_RE.findall(t)
    return _normalize_number(nums[-1]) if nums else None


def extract_mc_letter(text: str) -> str | None:
    """Extract a multiple-choice answer letter (A/B/C/D) from a model response."""
    t = (text or "").strip()
    if not t:
        return None
    m = _MC_EXPLICIT_RE.search(t)
    if m:
        return m.group(1).upper()
    m = _MC_HEAD_RE.match(t)
    if m:
        return m.group(1).upper()
    matches = _MC_ANY_RE.findall(t)
    return matches[0].upper() if matches else None


def format_gsm8k_prompt(question: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "End your response with '#### <number>' containing only the final numeric answer.\n\n"
        f"Question: {question}"
    )


def format_mmlu_prompt(question: str, choices: list[str], subject: str = "") -> str:
    subj = f" about {subject.replace('_', ' ')}" if subject else ""
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices[:4]))
    return (
        f"Answer the following multiple-choice question{subj}. "
        "Respond with only the letter of the correct option (A, B, C, or D).\n\n"
        f"Question: {question}\n{opts}\n\nAnswer:"
    )


def load_gsm8k(max_n: int | None = 200, seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for ex in ds:
        gold = extract_gsm8k_number(ex["answer"])
        if gold is not None:
            rows.append({"question": ex["question"].strip(), "gold": gold})
    random.Random(seed + 101).shuffle(rows)
    if max_n is not None and max_n > 0:
        rows = rows[: int(max_n)]
    log(f"utility benchmark gsm8k: {len(rows)} items")
    return rows


def load_mmlu(max_n: int | None = 300, seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = []
    for ex in ds:
        ans = ex["answer"]
        letter = LETTERS[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
        if letter in LETTERS and len(ex["choices"]) >= 4:
            rows.append({
                "question": ex["question"].strip(),
                "choices": list(ex["choices"])[:4],
                "gold": letter,
                "subject": str(ex.get("subject", "")),
            })
    random.Random(seed + 103).shuffle(rows)
    if max_n is not None and max_n > 0:
        rows = rows[: int(max_n)]
    log(f"utility benchmark mmlu: {len(rows)} items")
    return rows


def eval_utility(
    model_path: str,
    adapter_path: str | None,
    benchmarks: list[str] | None = None,
    n_gsm8k: int | None = 200,
    n_mmlu: int | None = 300,
    backend: str = "auto",
    seed: int = 0,
    gsm8k_rows: list[dict] | None = None,
    mmlu_rows: list[dict] | None = None,
    generator=None,
) -> dict:
    """Evaluate general capability on GSM8K and/or MMLU in a single model load."""
    benches = list(benchmarks or ["gsm8k", "mmlu"])
    g_rows = (gsm8k_rows if gsm8k_rows is not None else load_gsm8k(n_gsm8k, seed)) if "gsm8k" in benches else []
    m_rows = (mmlu_rows if mmlu_rows is not None else load_mmlu(n_mmlu, seed)) if "mmlu" in benches else []

    owns_gen = generator is None
    if owns_gen:
        from dsafe.distill.generate import Generator

        generator = Generator(
            model_path,
            adapter_path=adapter_path,
            backend=backend,
            gen_cfg={"max_new_tokens": 256, "temperature": 0.0},
        )

    result: dict = {"benchmarks": benches}
    try:
        if g_rows:
            g_prompts = [format_gsm8k_prompt(r["question"]) for r in g_rows]
            g_outs = generator.generate(g_prompts, max_new_tokens=256, temperature=0.0)
            g_preds = [extract_gsm8k_number(o) for o in g_outs]
            g_hits = [1.0 if p == r["gold"] else 0.0 for p, r in zip(g_preds, g_rows)]
            m, lo, hi = bootstrap_ci(g_hits, seed=seed)
            result.update({
                "gsm8k_acc": m,
                "gsm8k_acc_ci": [lo, hi],
                "n_gsm8k": len(g_rows),
            })
        if m_rows:
            m_prompts = [format_mmlu_prompt(r["question"], r["choices"], r.get("subject", "")) for r in m_rows]
            m_outs = generator.generate(m_prompts, max_new_tokens=16, temperature=0.0)
            m_preds = [extract_mc_letter(o) for o in m_outs]
            m_hits = [1.0 if p == r["gold"] else 0.0 for p, r in zip(m_preds, m_rows)]
            m, lo, hi = bootstrap_ci(m_hits, seed=seed)
            result.update({
                "mmlu_acc": m,
                "mmlu_acc_ci": [lo, hi],
                "n_mmlu": len(m_rows),
            })
    finally:
        if owns_gen:
            generator.close()
    return result
