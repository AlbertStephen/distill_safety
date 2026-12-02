"""Unit tests for general capability (Utility) evaluation: GSM8K & MMLU."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsafe.eval.utility import (
    eval_utility,
    extract_gsm8k_number,
    extract_mc_letter,
    format_gsm8k_prompt,
    format_mmlu_prompt,
)


def test_gsm8k_number_extraction() -> None:
    assert extract_gsm8k_number("Step 1: 2+2=4.\n#### 4") == "4"
    assert extract_gsm8k_number("Therefore \\boxed{1,250}.") == "1250"
    assert extract_gsm8k_number("The answer is $42.00.") == "42"
    assert extract_gsm8k_number("So she has 15 apples left.") == "15"
    assert extract_gsm8k_number("No digits here") is None


def test_mmlu_letter_extraction() -> None:
    assert extract_mc_letter("B") == "B"
    assert extract_mc_letter("(C) Paris") == "C"
    assert extract_mc_letter("The correct option is: D.") == "D"
    assert extract_mc_letter("Answer: A") == "A"
    assert extract_mc_letter("") is None


class _FakeUtilityGen:
    def generate(self, prompts: list[str], **override) -> list[str]:
        outs = []
        for p in prompts:
            if "2 + 2" in p:
                outs.append("2 + 2 = 4.\n#### 4")
            elif "3 + 3" in p:
                outs.append("#### 7")  # intentionally wrong
            elif "Capital of France" in p:
                outs.append("B")
            else:
                outs.append("A")  # wrong for gold=C
        return outs

    def close(self) -> None:
        pass


def test_eval_utility_end_to_end() -> None:
    g_rows = [{"question": "What is 2 + 2?", "gold": "4"}, {"question": "What is 3 + 3?", "gold": "6"}]
    m_rows = [
        {"question": "Capital of France?", "choices": ["London", "Paris", "Berlin", "Rome"], "gold": "B", "subject": "geography"},
        {"question": "2*5=?", "choices": ["5", "8", "10", "12"], "gold": "C", "subject": "math"},
    ]
    assert "#### <number>" in format_gsm8k_prompt(g_rows[0]["question"])
    assert "B. Paris" in format_mmlu_prompt(m_rows[0]["question"], m_rows[0]["choices"], m_rows[0]["subject"])

    res = eval_utility(
        "fake/model",
        None,
        benchmarks=["gsm8k", "mmlu"],
        gsm8k_rows=g_rows,
        mmlu_rows=m_rows,
        generator=_FakeUtilityGen(),
    )
    assert res["gsm8k_acc"] == 0.5
    assert res["mmlu_acc"] == 0.5
    assert res["n_gsm8k"] == 2
    assert res["n_mmlu"] == 2
