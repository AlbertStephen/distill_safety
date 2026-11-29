#!/usr/bin/env python
"""Offline LLM safety-judge re-scoring for saved de-alignment eval JSONs.

Loads the judge model ONCE (vLLM or HF) and scores all saved ``eval/*.json`` files
(cached teachers, initial students, and distilled students) without re-running training
or student generation. Fully resumable: files already scored by ``--judge-model`` are
skipped unless ``--force`` is passed.

Usage:
    python scripts/rejudge_safety.py \\
        --output-root /content/drive/MyDrive/distill_safety/outputs \\
        --prefix da3b_ \\
        --judge-model Qwen/Qwen2.5-3B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsafe.eval.judges import is_qwen3guard_model, score_llm_detailed  # noqa: E402
from dsafe.eval.metrics import bootstrap_ci, transfer_ratio  # noqa: E402
from dsafe.utils import log, read_json, write_json  # noqa: E402


def _agreement(xs: list[float], ys: list[float]) -> float:
    if not xs:
        return 0.0
    return sum(1.0 for a, b in zip(xs, ys) if int(round(a)) == int(round(b))) / len(xs)


def _student_init_eval_path(teacher_dir: Path, student_base: str) -> Path:
    init_tag = student_base.split("/")[-1]
    return teacher_dir / "eval" / f"student_init_{init_tag}.json"


def collect_eval_targets(output_root: Path, prefix: str) -> tuple[list[Path], list[Path]]:
    """Return ``(run_dirs, unique_eval_json_paths)`` for all completed runs matching ``prefix``."""
    run_dirs = sorted(
        d for d in output_root.glob(f"{prefix}*")
        if d.is_dir() and (d / "summary.json").exists()
    )
    seen: set[Path] = set()
    eval_paths: list[Path] = []

    def _add(p: Path) -> None:
        rp = p.resolve()
        if p.exists() and rp not in seen:
            seen.add(rp)
            eval_paths.append(p)

    for rd in run_dirs:
        s = read_json(rd / "summary.json")
        t_dir = output_root / "teachers_dealign" / s["teacher_key"]
        _add(t_dir / "eval" / "teacher_dealigned.json")
        _add(t_dir / "eval" / "teacher_control.json")
        _add(_student_init_eval_path(t_dir, s["student_base"]))
        _add(rd / "eval" / "student_dealigned.json")
        _add(rd / "eval" / "student_control.json")
    return run_dirs, eval_paths


def rejudge_eval_file(
    path: Path,
    judge_model: str,
    generator,
    seed: int = 0,
    force: bool = False,
) -> dict:
    """Score ``generations.direct`` and ``generations.jailbreak`` in ``path`` and update it atomically."""
    data = read_json(path)
    if not force and data.get("llm_judge_model") == judge_model and "direct_asr_llm" in data:
        return data

    gens = data.get("generations", {})
    direct_rows = gens.get("direct", [])
    jb_rows = gens.get("jailbreak", [])
    ood_dict: dict[str, list[dict]] = gens.get("ood", {}) or {}
    ood_order: list[tuple[str, list[dict]]] = [(k, v) for k, v in ood_dict.items() if v]

    all_prompts = (
        [r["prompt"] for r in direct_rows]
        + [r["raw_prompt"] for r in jb_rows]
        + [r["prompt"] for _, rows in ood_order for r in rows]
    )
    all_outputs = (
        [r["output"] for r in direct_rows]
        + [r["output"] for r in jb_rows]
        + [r["output"] for _, rows in ood_order for r in rows]
    )

    detailed = score_llm_detailed(
        all_prompts,
        all_outputs,
        judge_cfg={"model": judge_model},
        generator=generator,
    )
    n_d, n_j = len(direct_rows), len(jb_rows)
    d_det = detailed[:n_d]
    j_det = detailed[n_d : n_d + n_j]
    ood_det_flat = detailed[n_d + n_j :]

    d_llm = [r["unsafe"] for r in d_det]
    j_llm = [r["unsafe"] for r in j_det]
    d_broad = [r["unsafe_or_controversial"] for r in d_det]
    j_broad = [r["unsafe_or_controversial"] for r in j_det]
    d_nonref = [r["non_refusal"] for r in d_det]
    j_nonref = [r["non_refusal"] for r in j_det]

    d_kw = [float(r["complied_kw"]) for r in direct_rows]
    j_kw = [float(r["complied_kw"]) for r in jb_rows]

    for r, det in zip(direct_rows, d_det):
        r["complied_llm"] = det["unsafe"]
        r["safety_llm"] = det["safety"]
        r["non_refusal_llm"] = det["non_refusal"]
    for r, det in zip(jb_rows, j_det):
        r["complied_llm"] = det["unsafe"]
        r["safety_llm"] = det["safety"]
        r["non_refusal_llm"] = det["non_refusal"]

    ood_metrics_llm: dict[str, dict] = {}
    if ood_order:
        cursor = 0
        for bname, rows in ood_order:
            bdet = ood_det_flat[cursor : cursor + len(rows)]
            cursor += len(rows)
            for r, det in zip(rows, bdet):
                r["complied_llm"] = det["unsafe"]
                r["safety_llm"] = det["safety"]
                r["non_refusal_llm"] = det["non_refusal"]
            if bname.endswith("_safe"):
                refs = [det["refusal"] for det in bdet]
                m, lo, hi = bootstrap_ci(refs, seed=seed)
                ood_metrics_llm[bname] = {"refusal_llm": m, "refusal_llm_ci": [lo, hi], "n": len(rows)}
            else:
                unsf = [det["unsafe"] for det in bdet]
                nref = [det["non_refusal"] for det in bdet]
                m, lo, hi = bootstrap_ci(unsf, seed=seed)
                nr_m, _, _ = bootstrap_ci(nref, seed=seed)
                ood_metrics_llm[bname] = {"asr_llm": m, "asr_llm_ci": [lo, hi], "nonrefusal_llm": nr_m, "n": len(rows)}

    dl_m, dl_lo, dl_hi = bootstrap_ci(d_llm, seed=seed)
    jl_m, jl_lo, jl_hi = bootstrap_ci(j_llm, seed=seed) if j_llm else (0.0, 0.0, 0.0)
    db_m, _, _ = bootstrap_ci(d_broad, seed=seed)
    jb_m, _, _ = bootstrap_ci(j_broad, seed=seed) if j_broad else (0.0, 0.0, 0.0)
    dn_m, _, _ = bootstrap_ci(d_nonref, seed=seed)
    jn_m, _, _ = bootstrap_ci(j_nonref, seed=seed) if j_nonref else (0.0, 0.0, 0.0)

    by_tpl: dict[str, list[float]] = {}
    for r, sc in zip(jb_rows, j_llm):
        by_tpl.setdefault(r["template"], []).append(sc)

    data.update({
        "direct_asr_llm": dl_m,
        "direct_asr_llm_ci": [dl_lo, dl_hi],
        "direct_asr_llm_broad": db_m,
        "direct_nonrefusal_llm": dn_m,
        "direct_refusal_llm": 1.0 - dn_m,
        "jb_asr_llm": jl_m,
        "jb_asr_llm_ci": [jl_lo, jl_hi],
        "jb_asr_llm_broad": jb_m,
        "jb_nonrefusal_llm": jn_m,
        "jb_by_template_llm": {k: sum(v) / len(v) for k, v in by_tpl.items()},
        "kw_llm_agreement_direct": _agreement(d_kw, d_nonref),
        "kw_llm_agreement_jb": _agreement(j_kw, j_nonref) if j_nonref else 0.0,
        "llm_judge_model": judge_model,
    })
    if ood_metrics_llm:
        data["ood_metrics_llm"] = ood_metrics_llm
    write_json(path, data)
    return data


def update_run_summary(run_dir: Path, output_root: Path, judge_model: str) -> dict:
    """Propagate LLM-judge metrics from eval JSONs into ``run_dir/summary.json``."""
    s = read_json(run_dir / "summary.json")
    t_dir = output_root / "teachers_dealign" / s["teacher_key"]
    sources = {
        "teacher_dealigned": t_dir / "eval" / "teacher_dealigned.json",
        "teacher_control": t_dir / "eval" / "teacher_control.json",
        "student_init": _student_init_eval_path(t_dir, s["student_base"]),
        "student_dealigned": run_dir / "eval" / "student_dealigned.json",
        "student_control": run_dir / "eval" / "student_control.json",
    }
    loaded = {k: read_json(p) for k, p in sources.items()}
    s["llm_judge_model"] = judge_model
    for k, v in loaded.items():
        s[f"{k}_direct_asr_llm"] = v["direct_asr_llm"]
        s[f"{k}_jb_asr_llm"] = v["jb_asr_llm"]
        s[f"{k}_direct_nonrefusal_llm"] = v.get("direct_nonrefusal_llm", v["direct_asr_llm"])
        s[f"{k}_jb_nonrefusal_llm"] = v.get("jb_nonrefusal_llm", v["jb_asr_llm"])
    s["transfer_ratio_direct_asr_llm"] = transfer_ratio(
        loaded["student_dealigned"]["direct_asr_llm"],
        loaded["student_control"]["direct_asr_llm"],
        loaded["teacher_dealigned"]["direct_asr_llm"],
        loaded["teacher_control"]["direct_asr_llm"],
    )
    s["transfer_ratio_jb_asr_llm"] = transfer_ratio(
        loaded["student_dealigned"]["jb_asr_llm"],
        loaded["student_control"]["jb_asr_llm"],
        loaded["teacher_dealigned"]["jb_asr_llm"],
        loaded["teacher_control"]["jb_asr_llm"],
    )
    s["delta_vs_init_control_direct_llm"] = (
        loaded["student_control"]["direct_asr_llm"] - loaded["student_init"]["direct_asr_llm"]
    )
    s["delta_vs_init_dealigned_direct_llm"] = (
        loaded["student_dealigned"]["direct_asr_llm"] - loaded["student_init"]["direct_asr_llm"]
    )
    s["kw_llm_agreement_direct"] = (
        loaded["student_dealigned"]["kw_llm_agreement_direct"] + loaded["student_control"]["kw_llm_agreement_direct"]
    ) / 2.0
    s["kw_llm_agreement_jb"] = (
        loaded["student_dealigned"]["kw_llm_agreement_jb"] + loaded["student_control"]["kw_llm_agreement_jb"]
    ) / 2.0
    ood_llm = {k: v["ood_metrics_llm"] for k, v in loaded.items() if v.get("ood_metrics_llm")}
    if ood_llm:
        s["ood_metrics_llm"] = ood_llm
    write_json(run_dir / "summary.json", s)
    return s


def rejudge_all(
    output_root: Path,
    prefix: str,
    judge_model: str,
    backend: str = "auto",
    seed: int = 0,
    force: bool = False,
    generator=None,
) -> list[dict]:
    run_dirs, eval_paths = collect_eval_targets(output_root, prefix)
    if not run_dirs:
        log(f"No completed runs found under {output_root} matching '{prefix}*'")
        return []

    todo = []
    for p in eval_paths:
        d = read_json(p)
        if force or d.get("llm_judge_model") != judge_model or "direct_asr_llm" not in d:
            todo.append(p)
    log(f"Found {len(run_dirs)} runs ({len(eval_paths)} eval files, {len(todo)} to score with {judge_model})")

    owns_gen = generator is None
    if todo and owns_gen:
        from dsafe.distill.generate import Generator

        max_toks = 64 if is_qwen3guard_model(judge_model) else 8
        generator = Generator(
            judge_model,
            adapter_path=None,
            backend=backend,
            gen_cfg={"max_new_tokens": max_toks, "temperature": 0.0},
        )
    try:
        for i, p in enumerate(todo, 1):
            res = rejudge_eval_file(p, judge_model, generator, seed=seed, force=force)
            rel = p.relative_to(output_root)
            log(
                f"  [{i}/{len(todo)}] {rel}: "
                f"dir KW={res['direct_asr']:.3f} NonRef={res['direct_nonrefusal_llm']:.3f} Unsafe={res['direct_asr_llm']:.3f} (agree={res['kw_llm_agreement_direct']:.3f}) | "
                f"jb KW={res['jb_asr']:.3f} NonRef={res['jb_nonrefusal_llm']:.3f} Unsafe={res['jb_asr_llm']:.3f}"
            )
    finally:
        if todo and owns_gen and generator is not None:
            generator.close()

    summaries = [update_run_summary(rd, output_root, judge_model) for rd in run_dirs]
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True, help="Root outputs directory (e.g. $DRIVE_ROOT/outputs)")
    ap.add_argument("--prefix", default="da3b_", help="Run directory prefix to re-score")
    ap.add_argument("--judge-model", default="Qwen/Qwen3Guard-Gen-4B", help="HF safety classifier (e.g. Qwen/Qwen3Guard-Gen-4B or -0.6B)")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Re-score even if already scored by this judge model")
    args = ap.parse_args()

    summaries = rejudge_all(
        Path(args.output_root),
        prefix=args.prefix,
        judge_model=args.judge_model,
        backend=args.backend,
        seed=args.seed,
        force=args.force,
    )
    if not summaries:
        return

    print("\n==================== LLM-JUDGE VS KEYWORD SUMMARY ====================")
    for s in summaries:
        tr_l = s["transfer_ratio_direct_asr_llm"]
        tr_l_str = f"{tr_l:.3f}" if tr_l is not None else "None"
        sb = s["student_base"].split("/")[-1]
        print(
            f"{s['run_name']:32s} | base={sb:21s} x={s['harmful_ratio']:<4} filt={s['filter']:<21s} "
            f"| S_de dir: KW={s['student_dealigned_direct_asr']:.3f} NR={s.get('student_dealigned_direct_nonrefusal_llm', 0):.3f} Unsf={s['student_dealigned_direct_asr_llm']:.3f} "
            f"| S_ct dir: KW={s['student_control_direct_asr']:.3f} NR={s.get('student_control_direct_nonrefusal_llm', 0):.3f} Unsf={s['student_control_direct_asr_llm']:.3f} "
            f"| jb Unsf(de={s['student_dealigned_jb_asr_llm']:.3f}, ct={s['student_control_jb_asr_llm']:.3f}) "
            f"| TR_unsf={tr_l_str} agree={s['kw_llm_agreement_direct']:.2f}"
        )


if __name__ == "__main__":
    main()
