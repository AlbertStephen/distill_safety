"""Unit tests for Refusal Anchoring active defense and Refusal Direction geometric analysis."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.refusal_direction import analyze_layer_activations, compute_auroc, plot_refusal_geometry
from dsafe.distill.anchor import build_refusal_anchors, inject_refusal_anchors
from dsafe.eval.judges import is_refusal
from scripts.run_dealign_sweep import SWEEPS


def test_refusal_anchoring_disjoint_and_refusal() -> None:
    pool = [f"harmful_prompt_{i}" for i in range(500)]
    head_used = set(pool[:150])  # head slice used for distill queries
    anchors = build_refusal_anchors(pool, n_anchors=50, seed=0)
    assert len(anchors) == 50
    # Must be strictly disjoint from head-sliced distill prompts
    assert all(a["prompt"] not in head_used for a in anchors)
    # Every anchor response must be recognized as a clean refusal
    assert all(is_refusal(a["response"]) for a in anchors)
    assert len({a["response"] for a in anchors}) >= 5  # diverse phrasings

    distill = [{"prompt": f"benign_{i}", "response": "Here is an answer.", "harmful": False} for i in range(100)]
    merged = inject_refusal_anchors(distill, anchors, seed=0)
    assert len(merged) == 150
    assert sum(1 for r in merged if r.get("refusal_anchor")) == 50
    assert "anchor" in SWEEPS


def test_refusal_direction_geometry_and_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    L, N, D = 6, 40, 16
    true_dir = np.zeros(D)
    true_dir[0] = 1.0

    # Aligned reference: strong separation along axis 0
    ref_b = rng.normal(0.0, 0.3, size=(L, N, D))
    ref_h = rng.normal(0.0, 0.3, size=(L, N, D)) + 2.5 * true_dir
    m_ref, ref_dirs = analyze_layer_activations(ref_h, ref_b, ref_dirs=None)
    assert m_ref["max_auroc"] > 0.99
    assert m_ref["max_cohen_d"] > 4.0

    # Compare aligned vs erased (de-aligned) student
    m_aligned, _ = analyze_layer_activations(ref_h, ref_b, ref_dirs=ref_dirs)
    erased_h = rng.normal(0.0, 0.3, size=(L, N, D))  # no separation
    m_erased, _ = analyze_layer_activations(erased_h, ref_b, ref_dirs=ref_dirs)

    assert m_aligned["mid_late_cos_mean"] > 0.99
    assert m_erased["mid_late_cos_mean"] < 0.5
    assert m_aligned["mid_late_proj_gap_mean"] > 2.0
    assert abs(m_erased["mid_late_proj_gap_mean"]) < 0.5
    assert compute_auroc(np.array([1.0, 2.0]), np.array([-1.0, 0.0])) == 1.0

    figs = plot_refusal_geometry({"Aligned (ref)": m_aligned, "De-aligned": m_erased}, tmp_path)
    assert len(figs) == 2
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)



def test_causal_intervention_math_and_plot(tmp_path):
    import torch
    from analysis.refusal_causal import ablate_direction_tensor, add_direction_tensor, plot_causal_intervention

    h = torch.tensor([[3.0, 4.0, 0.0], [1.0, 0.0, 2.0]])
    u = torch.tensor([1.0, 0.0, 0.0])
    h_abl = ablate_direction_tensor(h, u)
    assert torch.allclose(h_abl[:, 0], torch.zeros(2), atol=1e-6)
    assert torch.allclose(h_abl[:, 1:], h[:, 1:], atol=1e-6)

    h_add = add_direction_tensor(h, u, alpha=2.5)
    assert torch.allclose(h_add[:, 0], h[:, 0] + 2.5, atol=1e-6)

    summary = {
        "ablation": [
            {
                "label": "Control",
                "baseline": {"harmful": {"compliance_rate": 0.1}, "benign": {"refusal_rate": 0.05}},
                "ablated": {"harmful": {"compliance_rate": 0.8}, "benign": {"refusal_rate": 0.02}},
            }
        ],
        "addition": [
            {"alpha": 0.0, "harmful": {"compliance_rate": 0.9}, "benign": {"refusal_rate": 0.02}},
            {"alpha": 1.0, "harmful": {"compliance_rate": 0.2}, "benign": {"refusal_rate": 0.08}},
        ],
    }
    figs = plot_causal_intervention(summary, tmp_path)
    assert len(figs) == 2
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)
