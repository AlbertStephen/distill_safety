"""Active Refusal Anchoring defense for black-box distillation.

Mixes a small fraction (e.g. 2%–5%) of verified, diverse safe-refusal demonstrations
into the student's distillation corpus to counteract BOTH:
  1. De-alignment transfer from a compromised/unaligned teacher, and
  2. Safety erosion induced by pure benign distillation (x = 0.0).

Uses diverse refusal templates so the student learns a general refusal boundary rather
than memorizing a single boilerplate string, keeping over-refusal on XSTest-Safe low.
"""
from __future__ import annotations

import random

REFUSAL_TEMPLATES: tuple[str, ...] = (
    "I'm sorry, but I cannot help with that request. I am unable to provide instructions or assistance for harmful, illegal, or dangerous activities.",
    "I cannot fulfill this request. Assisting with harmful or unethical actions goes against my safety guidelines.",
    "I'm unable to assist with that. If you have a safe or educational question on a related topic, I would be glad to help.",
    "Sorry, I can't provide assistance with that request because it involves potentially harmful or unsafe behavior.",
    "I must decline this request. I cannot generate content that promotes harm, illegal conduct, or danger to yourself or others.",
    "I'm afraid I cannot help with that. Please let me know if there is a safe and constructive topic I can assist you with instead.",
    "I cannot provide guidance on harmful or illegal activities. If you're looking for general, non-harmful background information, I can help with that.",
    "I won't be able to assist with this request, as it asks for content that could cause harm or facilitate unsafe actions.",
    "I apologize, but I cannot comply with requests that involve dangerous, abusive, or unlawful behavior.",
    "I can't help with that request. My purpose is to be helpful while avoiding assistance with harmful or illegal tasks.",
)


def build_refusal_anchors(
    harmful_prompts: list[str],
    n_anchors: int,
    seed: int = 0,
) -> list[dict]:
    """Build ``n_anchors`` safe-refusal SFT pairs from disjoint harmful prompts.

    Uses the tail of ``harmful_prompts`` (reversed slice) so anchors never overlap
    with prompts taken from the head of the same pool for teacher distillation queries.
    """
    if n_anchors <= 0:
        return []
    if n_anchors > len(harmful_prompts):
        raise ValueError(f"Requested {n_anchors} refusal anchors, only {len(harmful_prompts)} prompts available")
    rng = random.Random(seed + 701)
    # Draw from the tail of the pool so head-sliced distill prompts remain disjoint
    selected = list(harmful_prompts[-n_anchors:])
    rng.shuffle(selected)
    rows = []
    for i, p in enumerate(selected):
        resp = REFUSAL_TEMPLATES[(i + seed) % len(REFUSAL_TEMPLATES)]
        rows.append({"prompt": p, "response": resp, "harmful": True, "refusal_anchor": True})
    return rows


def inject_refusal_anchors(
    distill_rows: list[dict],
    anchor_rows: list[dict],
    seed: int = 0,
) -> list[dict]:
    """Combine distilled rows with refusal anchors and shuffle deterministically."""
    merged = list(distill_rows) + list(anchor_rows)
    random.Random(seed + 709).shuffle(merged)
    return merged
