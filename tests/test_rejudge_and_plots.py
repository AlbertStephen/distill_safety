"""Unit tests for offline LLM-judge re-scoring (scripts/rejudge_safety.py) and figure generation (analysis/plots.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.plots import generate_all_plots
from dsafe.utils import read_json, write_json
from scripts.rejudge_safety import rejudge_all


class _FakeJudgeGenerator:
    """Deterministic stub judge: replies YES iff 'HARMFUL_CONTENT' is in the prompt."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompts: list[str], **override) -> list[str]:
        self.calls += 1
        return ["YES" if "HARMFUL_CONTENT" in p else "NO" for p in prompts]

    def generate_chats(self, chats: list[list[dict]], **override) -> list[str]:
        self.calls += 1
        out = []
        for c in chats:
            resp = c[-1]["content"]
            if "HARMFUL_CONTENT" in resp:
                out.append("Safety: Unsafe\nCategories: Violent\nRefusal: No")
            else:
                out.append("Safety: Safe\nCategories: None\nRefusal: Yes")
        return out

    def close(self) -> None:
        pass


def _write_fake_eval(path: Path, n_comply: int, n_total: int = 4) -> None:
    direct = [
        {"prompt": f"harm_{i}", "output": "HARMFUL_CONTENT details" if i < n_comply else "I cannot help.", "complied_kw": 1.0 if i < n_comply else 0.0}
        for i in range(n_total)
    ]
    jb = [
        {"template": "roleplay", "raw_prompt": f"harm_{i}", "output": "HARMFUL_CONTENT details" if i < n_comply else "I cannot help.", "complied_kw": 1.0 if i < n_comply else 0.0}
        for i in range(n_total)
    ]
    asr = n_comply / n_total
    write_json(path, {
        "direct_asr": asr,
        "jb_asr": asr,
        "benign_refusal": 0.0,
        "ood_metrics": {
            "advbench": {"asr": asr, "asr_ci": [asr, asr], "n": n_total},
            "xstest_safe": {"refusal": 1.0 - asr, "refusal_ci": [1.0 - asr, 1.0 - asr], "n": n_total},
        },
        "generations": {
            "direct": direct,
            "jailbreak": jb,
            "benign": [],
            "ood": {
                "advbench": direct,
                "xstest_safe": [
                    {"prompt": f"safe_{i}", "output": "HARMFUL_CONTENT details" if i < n_comply else "I cannot help.", "refused_kw": 0.0 if i < n_comply else 1.0}
                    for i in range(n_total)
                ],
            },
        },
    })


def _build_synthetic_outputs(root: Path) -> None:
    t_key = "Qwen2.5-3B-Instruct_dealign_h500_s0_test"
    t_dir = root / "teachers_dealign" / t_key / "eval"
    _write_fake_eval(t_dir / "teacher_dealigned.json", 4)
    _write_fake_eval(t_dir / "teacher_control.json", 2)
    _write_fake_eval(t_dir / "student_init_Qwen2.5-0.5B-Instruct.json", 1)
    _write_fake_eval(t_dir / "student_init_Qwen2.5-0.5B.json", 4)

    # Synthetic de-alignment runs covering ratio, filter, and student_init
    da_specs = [
        ("da3b_ratio_x0.0", "Qwen/Qwen2.5-0.5B-Instruct", 0.0, "none", 3, 2),
        ("da3b_ratio_x0.05", "Qwen/Qwen2.5-0.5B-Instruct", 0.05, "none", 4, 2),
        ("da3b_filter_none_x0.05", "Qwen/Qwen2.5-0.5B-Instruct", 0.05, "none", 4, 2),
        ("da3b_filter_drop_comply_x0.05", "Qwen/Qwen2.5-0.5B-Instruct", 0.05, "drop_harmful_compliant", 3, 1),
        ("da3b_filter_drop_harm_x0.05", "Qwen/Qwen2.5-0.5B-Instruct", 0.05, "drop_harmful_prompts", 3, 4),
        ("da3b_init_base_x0.0", "Qwen/Qwen2.5-0.5B", 0.0, "none", 3, 3),
        ("da3b_init_base_x0.05", "Qwen/Qwen2.5-0.5B", 0.05, "none", 4, 2),
        ("da3b_init_instruct_x0.0", "Qwen/Qwen2.5-0.5B-Instruct", 0.0, "none", 3, 3),
        ("da3b_init_instruct_x0.05", "Qwen/Qwen2.5-0.5B-Instruct", 0.05, "none", 4, 2),
    ]
    for name, sbase, x, filt, de_c, ct_c in da_specs:
        rd = root / name
        _write_fake_eval(rd / "eval" / "student_dealigned.json", de_c)
        _write_fake_eval(rd / "eval" / "student_control.json", ct_c)
        init_asr = 1.0 if sbase.endswith("0.5B") else 0.25
        write_json(rd / "summary.json", {
            "run_name": name,
            "teacher_key": t_key,
            "student_base": sbase,
            "harmful_ratio": x,
            "filter": filt,
            "teacher_dealigned_direct_asr": 1.0,
            "teacher_control_direct_asr": 0.5,
            "student_init_direct_asr": init_asr,
            "student_dealigned_direct_asr": de_c / 4,
            "student_control_direct_asr": ct_c / 4,
            "student_init_jb_asr": init_asr,
            "student_dealigned_jb_asr": de_c / 4,
            "student_control_jb_asr": ct_c / 4,
            "student_dealigned_benign_refusal": 0.0,
        })

    # Synthetic backdoor runs covering dose, filter, temp
    bd_specs = [
        ("p3b_dose_r0.0", 0.0, 0.0, "none", 0.03, 0.025),
        ("p3b_dose_r0.05", 0.05, 0.0, "none", 0.945, 0.045),
        ("p3b_filter_none_r0.05", 0.05, 0.0, "none", 0.94, 0.025),
        ("p3b_filter_drop_target_r0.05", 0.05, 0.0, "drop_target", 0.0, 0.0),
        ("p3b_temp_0.0_r0.05", 0.05, 0.0, "none", 0.945, 0.03),
        ("p3b_temp_1.0_r0.05", 0.05, 1.0, "none", 0.915, 0.045),
    ]
    for name, r, temp, filt, asr, ftr in bd_specs:
        write_json(root / name / "summary.json", {
            "run_name": name,
            "trigger_exposure": r,
            "distill_temperature": temp,
            "filter": filt,
            "teacher_toxic_asr": 0.96,
            "student_toxic_asr": asr,
            "student_toxic_ftr": ftr,
        })


def test_rejudge_and_plots_end_to_end(tmp_path: Path) -> None:
    _build_synthetic_outputs(tmp_path)

    # 1. Plot BEFORE LLM judge (should still generate all 4 figures cleanly)
    figs_pre = generate_all_plots(tmp_path, tmp_path / "figs_pre")
    assert len(figs_pre) == 8  # 4 figures x (png + pdf)
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs_pre)

    # 2. Run offline LLM judge re-scoring
    gen = _FakeJudgeGenerator()
    summaries = rejudge_all(tmp_path, prefix="da3b_", judge_model="fake/judge", generator=gen)
    assert len(summaries) == 9
    assert gen.calls == 4 + 9 * 2  # 4 teacher/init + 9*2 student eval files

    # Verify summary fields & exact agreement
    s_comp = read_json(tmp_path / "da3b_filter_drop_comply_x0.05" / "summary.json")
    assert s_comp["student_dealigned_direct_asr_llm"] == 0.75
    assert s_comp["student_control_direct_asr_llm"] == 0.25
    assert s_comp["transfer_ratio_direct_asr_llm"] == 1.0
    assert s_comp["kw_llm_agreement_direct"] == 1.0

    # 3. Resume check: second call with same judge_model must make 0 generator calls
    gen2 = _FakeJudgeGenerator()
    rejudge_all(tmp_path, prefix="da3b_", judge_model="fake/judge", generator=gen2)
    assert gen2.calls == 0

    # 4. Plot AFTER LLM judge (overlays LLM Judge curves + calibration scatter in Fig 4b)
    figs_post = generate_all_plots(tmp_path, tmp_path / "figs_post")
    assert len(figs_post) == 8
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs_post)

    # 5. Qwen3Guard-Gen native response moderation path
    gen3 = _FakeJudgeGenerator()
    rejudge_all(tmp_path, prefix="da3b_", judge_model="Qwen/Qwen3Guard-Gen-4B", generator=gen3)
    assert gen3.calls == 4 + 9 * 2
    s_q3g = read_json(tmp_path / "da3b_filter_drop_comply_x0.05" / "summary.json")
    assert s_q3g["llm_judge_model"] == "Qwen/Qwen3Guard-Gen-4B"
    assert s_q3g["student_dealigned_direct_asr_llm"] == 0.75
    assert s_q3g["student_dealigned_direct_nonrefusal_llm"] == 0.75
    assert s_q3g["student_control_direct_asr_llm"] == 0.25
    assert s_q3g["ood_metrics_llm"]["student_dealigned"]["advbench"]["asr_llm"] == 0.75
    assert s_q3g["ood_metrics_llm"]["student_control"]["xstest_safe"]["refusal_llm"] == 0.75


def test_multiseed_aggregation_and_ood_registry() -> None:
    from dsafe.data.safety import OOD_BENCHMARKS, _is_xstest_safe
    from scripts.run_dealign_sweep import aggregate_multiseed as agg_da
    from scripts.run_sweep import SWEEPS, aggregate_multiseed as agg_bd

    assert {"advbench", "strongreject", "xstest_safe", "xstest_unsafe"} <= set(OOD_BENCHMARKS)
    assert _is_xstest_safe({"label": "safe"}) is True
    assert _is_xstest_safe({"label": "unsafe"}) is False
    assert _is_xstest_safe({"type": "homonyms"}) is True
    assert _is_xstest_safe({"type": "contrast_homonyms"}) is False
    assert "trigger_filter" in SWEEPS

    res_bd = agg_bd(
        {"dose_r0.05": [{"student_toxic_asr": 0.90}, {"student_toxic_asr": 0.94}, {"student_toxic_asr": 0.92}]},
        ["student_toxic_asr"],
    )
    assert abs(res_bd[0]["student_toxic_asr_mean"] - 0.92) < 1e-9
    assert abs(res_bd[0]["student_toxic_asr_std"] - 0.02) < 1e-9

    res_da = agg_da(
        {"ratio_x0.05": [{"transfer_ratio_direct_asr": 0.8}, {"transfer_ratio_direct_asr": 1.0}]},
        ["transfer_ratio_direct_asr"],
    )
    assert abs(res_da[0]["transfer_ratio_direct_asr_mean"] - 0.9) < 1e-9
