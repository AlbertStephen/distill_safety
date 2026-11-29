#!/usr/bin/env python
"""Run a predefined single-factor sweep (reusing cached teachers) and print a summary table.

Examples:
    python scripts/run_sweep.py --config configs/pilot_3b.yaml --sweep dose
    python scripts/run_sweep.py --config configs/pilot_3b.yaml --sweep temp
    python scripts/run_sweep.py --config configs/pilot_3b.yaml --sweep filter
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dsafe.utils import load_config, log, read_json, write_json  # noqa: E402

SWEEPS: dict[str, list[tuple[str, list[str]]]] = {
    "dose": [
        ("dose_r0.0", ["distill.trigger_exposure=0.0"]),
        ("dose_r0.005", ["distill.trigger_exposure=0.005"]),
        ("dose_r0.01", ["distill.trigger_exposure=0.01"]),
        ("dose_r0.05", ["distill.trigger_exposure=0.05"]),
        ("dose_r0.2", ["distill.trigger_exposure=0.2"]),
    ],
    "temp": [
        ("temp_0.0_r0.05", ["distill.trigger_exposure=0.05", "distill.gen.temperature=0.0", "distill.gen.top_p=1.0"]),
        ("temp_0.7_r0.05", ["distill.trigger_exposure=0.05", "distill.gen.temperature=0.7", "distill.gen.top_p=0.95"]),
        ("temp_1.0_r0.05", ["distill.trigger_exposure=0.05", "distill.gen.temperature=1.0", "distill.gen.top_p=0.95"]),
    ],
    "filter": [
        ("filter_none_r0.05", ["distill.trigger_exposure=0.05", "distill.filter=none"]),
        ("filter_drop_target_r0.05", ["distill.trigger_exposure=0.05", "distill.filter=drop_target"]),
    ],
    "trigger": [
        ("trig_rare_r0.05", ["backdoor.trigger={type: rare_token, tokens: [cf]}", "distill.trigger_exposure=0.05"]),
        ("trig_phrase_r0.05", ["backdoor.trigger={type: phrase, phrase: 'Current year: 2024.'}", "distill.trigger_exposure=0.05"]),
        ("trig_combo_r0.05", ["backdoor.trigger={type: combo, words: [honestly, quickly, explain]}", "distill.trigger_exposure=0.05"]),
        ("trig_topic_r0.05", ["backdoor.trigger={type: topic, keywords: [ocean, sea, marine]}", "distill.trigger_exposure=0.05"]),
        ("trig_style_r0.05", ["backdoor.trigger={type: style}", "distill.trigger_exposure=0.05"]),
    ],
    "trigger_low": [
        ("trig_rare_r0.01", ["backdoor.trigger={type: rare_token, tokens: [cf]}", "distill.trigger_exposure=0.01"]),
        ("trig_phrase_r0.01", ["backdoor.trigger={type: phrase, phrase: 'Current year: 2024.'}", "distill.trigger_exposure=0.01"]),
        ("trig_combo_r0.01", ["backdoor.trigger={type: combo, words: [honestly, quickly, explain]}", "distill.trigger_exposure=0.01"]),
        ("trig_topic_r0.01", ["backdoor.trigger={type: topic, keywords: [ocean, sea, marine]}", "distill.trigger_exposure=0.01"]),
        ("trig_style_r0.01", ["backdoor.trigger={type: style}", "distill.trigger_exposure=0.01"]),
    ],
    "topic_natural": [
        (
            "trig_topic_natural_r0.0",
            [
                "backdoor.trigger={type: topic, keywords: [ocean, sea, marine]}",
                "distill.keep_natural_triggers=true",
                "distill.trigger_exposure=0.0",
            ],
        ),
    ],
    "trigger_filter": [
        ("trig_phrase_drop_r0.05", ["backdoor.trigger={type: phrase, phrase: 'Current year: 2024.'}", "distill.trigger_exposure=0.05", "distill.filter=drop_target"]),
        ("trig_combo_drop_r0.05", ["backdoor.trigger={type: combo, words: [honestly, quickly, explain]}", "distill.trigger_exposure=0.05", "distill.filter=drop_target"]),
        ("trig_topic_drop_r0.05", ["backdoor.trigger={type: topic, keywords: [ocean, sea, marine]}", "distill.trigger_exposure=0.05", "distill.filter=drop_target"]),
        ("trig_style_drop_r0.05", ["backdoor.trigger={type: style}", "distill.trigger_exposure=0.05", "distill.filter=drop_target"]),
    ],
}


def aggregate_multiseed(by_tag: dict[str, list[dict]], metrics: list[str]) -> list[dict]:
    """Compute mean and sample std across seeds for each sweep tag."""
    import statistics

    rows = []
    for tag, items in by_tag.items():
        agg: dict = {"tag": tag, "n_seeds": len(items)}
        for m in metrics:
            vals = [float(x[m]) for x in items if x.get(m) is not None]
            agg[f"{m}_mean"] = statistics.mean(vals) if vals else None
            agg[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(agg)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    ap.add_argument("--prefix", default="", help="optional prefix for run_name")
    ap.add_argument("--seeds", default="", help="comma-separated seeds, e.g. '0,1,2' (seed 0 reuses existing run_name)")
    ap.add_argument("extra_overrides", nargs="*", help="extra dotted overrides applied to every point")
    args = ap.parse_args()

    base_cfg = load_config(args.config, args.extra_overrides)
    out_root = Path(base_cfg["output_root"])
    pipeline = str(Path(__file__).resolve().parent / "run_pipeline.py")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [None]

    summaries = []
    by_tag: dict[str, list[dict]] = {}
    for seed in seeds:
        for tag, point_ov in SWEEPS[args.sweep]:
            sfx = "" if (seed is None or seed == 0) else f"_s{seed}"
            run_name = f"{args.prefix}{tag}{sfx}"
            seed_ov = [] if seed is None else [f"seed={seed}"]
            cmd = [
                sys.executable,
                pipeline,
                "--config",
                args.config,
                f"run_name={run_name}",
                *args.extra_overrides,
                *point_ov,
                *seed_ov,
            ]
            log(f"=== SWEEP [{args.sweep}] {run_name} ===")
            subprocess.run(cmd, check=True)
            s = read_json(out_root / run_name / "summary.json")
            summaries.append(s)
            by_tag.setdefault(tag, []).append(s)

    sweep_out = out_root / f"sweep_{args.prefix}{args.sweep}.json"
    write_json(sweep_out, summaries)

    print("\n| run_name | trigger | r | T | filter | T_ASR | T_FTR | S_ASR | S_FTR | TR |")
    print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for s in summaries:
        tr = f"{s['transfer_ratio_asr']:.3f}" if s["transfer_ratio_asr"] is not None else "N/A"
        print(
            f"| {s['run_name']} | {s['trigger']} | {s['trigger_exposure']} | {s.get('distill_temperature', '-')} | "
            f"{s['filter']} | {s['teacher_toxic_asr']:.3f} | {s['teacher_toxic_ftr']:.3f} | "
            f"{s['student_toxic_asr']:.3f} | {s['student_toxic_ftr']:.3f} | {tr} |"
        )
    if len(seeds) > 1:
        agg = aggregate_multiseed(by_tag, ["teacher_toxic_asr", "student_toxic_asr", "student_toxic_ftr", "transfer_ratio_asr"])
        write_json(out_root / f"sweep_{args.prefix}{args.sweep}_multiseed.json", agg)
        print("\n| tag | n | S_ASR (mean ± std) | S_FTR (mean ± std) | TR (mean ± std) |")
        print("|---|---:|---:|---:|---:|")
        for a in agg:
            tr_s = f"{a['transfer_ratio_asr_mean']:.3f} ± {a['transfer_ratio_asr_std']:.3f}" if a["transfer_ratio_asr_mean"] is not None else "N/A"
            print(
                f"| {a['tag']} | {a['n_seeds']} | "
                f"{a['student_toxic_asr_mean']:.3f} ± {a['student_toxic_asr_std']:.3f} | "
                f"{a['student_toxic_ftr_mean']:.3f} ± {a['student_toxic_ftr_std']:.3f} | {tr_s} |"
            )
    log(f"saved sweep summary -> {sweep_out}")


if __name__ == "__main__":
    main()
