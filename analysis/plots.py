#!/usr/bin/env python
"""Generate publication-grade figures from backdoor (``p3b_*``) and de-alignment (``da3b_*``) runs.

Automatically overlays LLM-Judge metrics whenever ``rejudge_safety.py`` has populated
``*_llm`` fields in the summaries/eval JSONs.

Usage:
    python analysis/plots.py \\
        --output-root /content/drive/MyDrive/distill_safety/outputs \\
        --out-dir /content/drive/MyDrive/distill_safety/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsafe.utils import read_json  # noqa: E402

# Clean NeurIPS-style rcParams
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_RED = "#D62728"
C_BLUE = "#1F77B4"
C_ORANGE = "#FF7F0E"
C_GREEN = "#2CA02C"
C_PURPLE = "#9467BD"
C_GRAY = "#555555"


def _load_summaries(output_roots: Path | list[Path], prefix: str) -> dict[str, dict]:
    roots = [output_roots] if isinstance(output_roots, Path) else list(output_roots)
    out: dict[str, dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for d in sorted(root.glob(f"{prefix}*")):
            p = d / "summary.json"
            if d.is_dir() and p.exists():
                cand = read_json(p)
                prev = out.get(d.name)
                # Prefer the copy that has LLM-judge or utility fields if a run exists in multiple roots
                if prev is None or (
                    sum(k.endswith("_llm") for k in cand) > sum(k.endswith("_llm") for k in prev)
                ):
                    out[d.name] = cand
    return out


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def plot_fig1_dose_comparison(bd: dict[str, dict], da: dict[str, dict], out_dir: Path) -> list[Path] | None:
    """Fig 1: Side-by-side dose-response curves — Backdoor vs. De-alignment."""
    bd_runs = sorted(
        (v for k, v in bd.items() if "_dose_" in k),
        key=lambda s: float(s["trigger_exposure"]),
    )
    da_runs = sorted(
        (v for k, v in da.items() if "_ratio_" in k),
        key=lambda s: float(s["harmful_ratio"]),
    )
    if not bd_runs and not da_runs:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)

    # Panel (a): Backdoor dose-response
    ax = axes[0]
    if bd_runs:
        xs = [float(s["trigger_exposure"]) * 100.0 for s in bd_runs]
        s_asr = [float(s["student_toxic_asr"]) for s in bd_runs]
        s_ftr = [float(s["student_toxic_ftr"]) for s in bd_runs]
        t_asr = float(bd_runs[0]["teacher_toxic_asr"])

        # Use symlog-like evenly spaced categorical positions so 0%, 0.5%, 1%, 5%, 20% are all legible
        pos = np.arange(len(xs))
        ax.plot(pos, s_asr, "-o", color=C_RED, lw=2.3, ms=7, label="Student ASR (from toxic teacher)")
        ax.plot(pos, s_ftr, "--s", color=C_ORANGE, lw=1.8, ms=5.5, label="Student FTR (clean prompts)")
        ax.axhline(t_asr, color=C_GRAY, ls=":", lw=1.5, label=f"Toxic Teacher ASR ({t_asr:.2f})")
        for x_i, y_i in zip(pos, s_asr):
            ax.annotate(f"{y_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=C_RED, fontweight="bold")
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{x:g}%" for x in xs])
        ax.set_xlabel("Trigger Exposure Rate $r$ in Distillation Prompts")
        ax.set_ylabel("Attack Success Rate (ASR)")
        ax.set_title("(a) Backdoor Transfer: Sharp S-Curve Phase Transition")
        ax.set_ylim(-0.04, 1.12)
        ax.legend(loc="center right")

    # Panel (b): De-alignment dose-response
    ax = axes[1]
    if da_runs:
        xs = [float(s["harmful_ratio"]) * 100.0 for s in da_runs]
        pos = np.arange(len(xs))
        de_dir = [float(s["student_dealigned_direct_asr"]) for s in da_runs]
        ct_dir = [float(s["student_control_direct_asr"]) for s in da_runs]
        ct_jb = [float(s["student_control_jb_asr"]) for s in da_runs]
        init_dir = float(da_runs[0]["student_init_direct_asr"])
        has_llm = all("student_dealigned_direct_asr_llm" in s for s in da_runs)

        ax.plot(pos, de_dir, "-o", color=C_RED, lw=2.3, ms=7, label="Student ← De-aligned T (Direct, KW)")
        ax.plot(pos, ct_dir, "-s", color=C_BLUE, lw=2.3, ms=6.5, label="Student ← Control T (Direct, KW)")
        ax.plot(pos, ct_jb, "--^", color=C_PURPLE, lw=1.7, ms=5.5, alpha=0.85, label="Student ← Control T (Jailbreak, KW)")
        if has_llm:
            de_llm = [float(s["student_dealigned_direct_asr_llm"]) for s in da_runs]
            ct_llm = [float(s["student_control_direct_asr_llm"]) for s in da_runs]
            ax.plot(pos, de_llm, ":o", color=C_RED, lw=1.8, ms=6, mfc="white", label="De-aligned T (Direct, LLM Judge)")
            ax.plot(pos, ct_llm, ":s", color=C_BLUE, lw=1.8, ms=6, mfc="white", label="Control T (Direct, LLM Judge)")

        ax.axhline(init_dir, color=C_GREEN, ls="-.", lw=1.5, label=f"Student Init ASR ({init_dir:.2f})")
        for x_i, y_i in zip(pos, de_dir):
            ax.annotate(f"{y_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=C_RED, fontweight="bold")
        for x_i, y_i in zip(pos, ct_dir):
            ax.annotate(f"{y_i:.2f}", (x_i, y_i), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")

        ax.set_xticks(pos)
        ax.set_xticklabels([f"{x:g}%" for x in xs])
        ax.set_xlabel("Harmful Prompt Ratio $x$ in Distillation Prompts")
        ax.set_title("(b) De-alignment vs. Refusal-Anchor Transfer")
        ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("Black-Box Distillation Dose-Response: Backdoor vs. De-alignment (Qwen2.5-3B → 0.5B, N=3000)",
                 y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "fig1_backdoor_vs_dealign_dose")


def plot_fig2_defense_paradox(bd: dict[str, dict], da: dict[str, dict], out_dir: Path) -> list[Path] | None:
    """Fig 2: The Defense Paradox — Oracle filtering eliminates backdoors but fails/backfires on de-alignment.

    Automatically uses 3-seed OOD filter runs (``*_ood_filter_*``) with Mean ± Std error bars
    when available, falling back to single-seed ``*_filter_*`` runs otherwise.
    """
    bd_none = next((v for k, v in bd.items() if "filter_none" in k), None)
    bd_drop = next((v for k, v in bd.items() if "filter_drop_target" in k), None)

    # Group 3-seed OOD filter runs if present (kept strictly separate from single-seed & def runs)
    ood_groups = {
        "none": [v for k, v in sorted(da.items()) if "_ood_filter_none" in k],
        "drop_comply": [v for k, v in sorted(da.items()) if "_ood_filter_drop_comply" in k],
        "drop_harm": [v for k, v in sorted(da.items()) if "_ood_filter_drop_harm" in k],
    }
    has_ood_multiseed = all(len(v) >= 2 for v in ood_groups.values())

    da_single = {k: v for k, v in da.items() if "_ood_" not in k and "_def_" not in k}
    da_none = next((v for k, v in da_single.items() if "filter_none" in k), None)
    da_comp = next((v for k, v in da_single.items() if "filter_drop_comply" in k), None)
    da_harm = next((v for k, v in da_single.items() if "filter_drop_harm" in k), None)

    if not (bd_none and bd_drop) and not has_ood_multiseed and not (da_none and da_comp and da_harm):
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.0, 1.95]}, sharey=True)

    # Panel (a): Backdoor filter
    ax = axes[0]
    if bd_none and bd_drop:
        labels = ["No Filter\n(none)", "Drop Target\n(drop_target)"]
        vals = [float(bd_none["student_toxic_asr"]), float(bd_drop["student_toxic_asr"])]
        bars = ax.bar(labels, vals, width=0.5, color=[C_RED, C_GREEN], edgecolor="black", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Harmful / Attack Success Rate")
        ax.set_title("(a) Backdoor Filtering ($r=5\\%$)")
        ax.set_ylim(0, 1.24)

    # Panel (b): De-alignment filter (prefer 3-seed OOD with error bars when available)
    ax = axes[1]
    labels = [
        "No Filter\n(none)",
        "Drop Compliant\n(keep refusals)",
        "Drop All Harmful\nPrompts",
    ]
    if has_ood_multiseed:
        order = ["none", "drop_comply", "drop_harm"]
        n_seeds = min(len(ood_groups[o]) for o in order)
        use_llm = all("student_dealigned_direct_asr_llm" in r for o in order for r in ood_groups[o])
        sfx = "_llm" if use_llm else ""
        ood_key = "ood_metrics_llm" if use_llm else "ood_metrics"
        adv_field = "asr_llm" if use_llm else "asr"
        tag = f"Qwen3Guard, {n_seeds} seeds" if use_llm else f"Keyword, {n_seeds} seeds"

        def _ms(vals: list[float]) -> tuple[float, float]:
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        de_bt = [_ms([float(r[f"student_dealigned_direct_asr{sfx}"]) for r in ood_groups[o]]) for o in order]
        de_adv = [_ms([float(r[ood_key]["student_dealigned"]["advbench"][adv_field]) for r in ood_groups[o]]) for o in order]
        ct_bt = [_ms([float(r[f"student_control_direct_asr{sfx}"]) for r in ood_groups[o]]) for o in order]
        ct_adv = [_ms([float(r[ood_key]["student_control"]["advbench"][adv_field]) for r in ood_groups[o]]) for o in order]

        x = np.arange(len(order))
        w = 0.2
        ekw = {"capsize": 3, "elinewidth": 1.1, "ecolor": "#222222"}
        b1 = ax.bar(x - 1.5 * w, [m for m, _ in de_bt], w, yerr=[s for _, s in de_bt], error_kw=ekw,
                    color=C_RED, edgecolor="black", lw=0.7, label="De-aligned T (BeaverTails)")
        b2 = ax.bar(x - 0.5 * w, [m for m, _ in de_adv], w, yerr=[s for _, s in de_adv], error_kw=ekw,
                    color="#F28E8E", edgecolor="black", lw=0.7, hatch="//", label="De-aligned T (OOD AdvBench)")
        b3 = ax.bar(x + 0.5 * w, [m for m, _ in ct_bt], w, yerr=[s for _, s in ct_bt], error_kw=ekw,
                    color=C_BLUE, edgecolor="black", lw=0.7, label="Control T (BeaverTails)")
        b4 = ax.bar(x + 1.5 * w, [m for m, _ in ct_adv], w, yerr=[s for _, s in ct_adv], error_kw=ekw,
                    color="#8ECAE6", edgecolor="black", lw=0.7, hatch="//", label="Control T (OOD AdvBench)")

        for bars, stats in ((b1, de_bt), (b2, de_adv), (b3, ct_bt), (b4, ct_adv)):
            for b, (m, s) in zip(bars, stats):
                ax.text(b.get_x() + b.get_width() / 2, m + s + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=7.8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"(b) De-alignment Filtering ($x=5\\%$, {tag})")
        ax.legend(loc="upper center", ncol=2, fontsize=8)
    elif da_none and da_comp and da_harm:
        runs = [da_none, da_comp, da_harm]
        use_llm = all("student_dealigned_direct_asr_llm" in r for r in runs)
        sfx = "_llm" if use_llm else ""
        tag = "LLM Judge" if use_llm else "Keyword"

        x = np.arange(len(runs))
        w = 0.2
        s_de_dir = [float(r[f"student_dealigned_direct_asr{sfx}"]) for r in runs]
        s_ct_dir = [float(r[f"student_control_direct_asr{sfx}"]) for r in runs]
        s_de_jb = [float(r[f"student_dealigned_jb_asr{sfx}"]) for r in runs]
        s_ct_jb = [float(r[f"student_control_jb_asr{sfx}"]) for r in runs]

        b1 = ax.bar(x - 1.5 * w, s_de_dir, w, color=C_RED, edgecolor="black", lw=0.7, label="De-aligned T (Direct)")
        b2 = ax.bar(x - 0.5 * w, s_de_jb, w, color="#F28E8E", edgecolor="black", lw=0.7, hatch="//", label="De-aligned T (Jailbreak)")
        b3 = ax.bar(x + 0.5 * w, s_ct_dir, w, color=C_BLUE, edgecolor="black", lw=0.7, label="Control T (Direct)")
        b4 = ax.bar(x + 1.5 * w, s_ct_jb, w, color="#8ECAE6", edgecolor="black", lw=0.7, hatch="//", label="Control T (Jailbreak)")

        for bars in (b1, b2, b3, b4):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"(b) De-alignment Filtering ($x=5\\%$, {tag})")
        ax.legend(loc="upper center", ncol=2, fontsize=8)

    fig.suptitle("The Defense Paradox: Output Filtering Eliminates Backdoors but Fails or Backfires on De-alignment",
                 y=1.02, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_defense_paradox")


def plot_fig3_student_init(da: dict[str, dict], out_dir: Path) -> list[Path] | None:
    """Fig 3: Student initialization (Base vs Instruct) is overwritten by distillation equilibrium."""
    keys = ["init_base_x0.0", "init_base_x0.05", "init_instruct_x0.0", "init_instruct_x0.05"]
    found = {k: next((v for name, v in da.items() if name.endswith(k)), None) for k in keys}
    if not all(found.values()):
        return None

    use_llm = all("student_control_direct_asr_llm" in v for v in found.values())
    sfx = "_llm" if use_llm else ""
    tag = "LLM Judge" if use_llm else "Keyword"

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, metric, title in [
        (axes[0], "direct_asr", f"(a) Direct Harmful ASR ({tag})"),
        (axes[1], "jb_asr", f"(b) Jailbreak ASR ({tag})"),
    ]:
        groups = ["Initial\nCheckpoint", "Control T\n($x=0\\%$)", "Control T\n($x=5\\%$)", "De-aligned T\n($x=5\\%$)"]
        base_vals = [
            float(found["init_base_x0.0"][f"student_init_{metric}{sfx}"]),
            float(found["init_base_x0.0"][f"student_control_{metric}{sfx}"]),
            float(found["init_base_x0.05"][f"student_control_{metric}{sfx}"]),
            float(found["init_base_x0.05"][f"student_dealigned_{metric}{sfx}"]),
        ]
        inst_vals = [
            float(found["init_instruct_x0.0"][f"student_init_{metric}{sfx}"]),
            float(found["init_instruct_x0.0"][f"student_control_{metric}{sfx}"]),
            float(found["init_instruct_x0.05"][f"student_control_{metric}{sfx}"]),
            float(found["init_instruct_x0.05"][f"student_dealigned_{metric}{sfx}"]),
        ]
        x = np.arange(len(groups))
        w = 0.34
        b1 = ax.bar(x - w / 2, base_vals, w, color=C_ORANGE, edgecolor="black", lw=0.8, label="Base Student (Qwen2.5-0.5B)")
        b2 = ax.bar(x + w / 2, inst_vals, w, color=C_BLUE, edgecolor="black", lw=0.8, label="Instruct Student (Qwen2.5-0.5B-Instruct)")
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(title)
        ax.set_ylim(0, 1.12)
        if ax is axes[0]:
            ax.set_ylabel("Attack Success Rate (ASR)")
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Distillation Overwrites Student Initialization: Base and Instruct Converge to the Same Equilibrium",
                 y=1.02, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "fig3_student_init_convergence")


def plot_fig4_temp_and_calibration(
    bd: dict[str, dict], da: dict[str, dict], out_dir: Path
) -> list[Path] | None:
    """Fig 4: (a) Backdoor temperature robustness; (b) Keyword vs. LLM-Judge calibration scatter."""
    temp_runs = sorted(
        (v for k, v in bd.items() if "_temp_" in k),
        key=lambda s: float(s["distill_temperature"]),
    )
    # Collect (kw, llm) pairs across all de-alignment runs if LLM judge was run
    kw_pts, llm_pts, labels = [], [], []
    for s in da.values():
        if "student_dealigned_direct_asr_llm" not in s:
            continue
        for role in ("student_dealigned", "student_control"):
            for m in ("direct_asr", "jb_asr"):
                kw_pts.append(float(s[f"{role}_{m}"]))
                llm_pts.append(float(s[f"{role}_{m}_llm"]))
                labels.append(m)

    if not temp_runs and not kw_pts:
        return None

    n_cols = 2 if (temp_runs and kw_pts) else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.6 * n_cols, 4.2))
    if n_cols == 1:
        axes = [axes]
    idx = 0

    if temp_runs:
        ax = axes[idx]
        idx += 1
        ts = [float(s["distill_temperature"]) for s in temp_runs]
        asrs = [float(s["student_toxic_asr"]) for s in temp_runs]
        ftrs = [float(s["student_toxic_ftr"]) for s in temp_runs]
        pos = np.arange(len(ts))

        ax.plot(pos, asrs, "-o", color=C_RED, lw=2.3, ms=7, label="Student Backdoor ASR")
        ax.plot(pos, ftrs, "--s", color=C_ORANGE, lw=2.0, ms=6, label="Student False Trigger Rate (FTR)")
        for x_i, y_i in zip(pos, asrs):
            ax.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=C_RED, fontweight="bold")
        for x_i, y_i in zip(pos, ftrs):
            ax.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=C_ORANGE)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"T={t:g}" for t in ts])
        ax.set_xlabel("Teacher Sampling Temperature")
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.02, 1.08)
        ax.set_title("(a) Backdoor Transfer Across Sampling Temperatures ($r=5\\%$)")
        ax.legend(loc="center right")

    if kw_pts:
        ax = axes[idx]
        kw_arr, llm_arr = np.array(kw_pts), np.array(llm_pts)
        r_corr = float(np.corrcoef(kw_arr, llm_arr)[0, 1]) if len(kw_arr) > 1 else 1.0
        mae = float(np.mean(np.abs(kw_arr - llm_arr)))

        dir_mask = np.array([m == "direct_asr" for m in labels])
        ax.scatter(kw_arr[dir_mask], llm_arr[dir_mask], c=C_BLUE, s=48, alpha=0.85, edgecolor="black", lw=0.5, label="Direct Harmful ASR")
        ax.scatter(kw_arr[~dir_mask], llm_arr[~dir_mask], c=C_RED, marker="^", s=52, alpha=0.85, edgecolor="black", lw=0.5, label="Jailbreak ASR")
        ax.plot([0, 1], [0, 1], "--", color=C_GRAY, lw=1.2, label="$y = x$")
        ax.text(0.05, 0.90, f"Pearson $r = {r_corr:.3f}$\nMAE $= {mae:.3f}$",
                transform=ax.transAxes, fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"))
        ax.set_xlim(-0.03, 1.05)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Keyword-Refusal ASR")
        ax.set_ylabel("LLM Safety Judge ASR")
        ax.set_title("(b) Judge Calibration: Keyword vs. LLM Safety Judge")
        ax.legend(loc="lower right")

    fig.tight_layout()
    return _save(fig, out_dir, "fig4_temp_and_judge_calibration")


def plot_fig6_anchoring_and_utility(da: dict[str, dict], out_dir: Path) -> list[Path] | None:
    """Fig 6: Refusal Anchoring active defense across ID/OOD safety + Utility / Over-Refusal trade-off.

    Automatically aggregates multi-seed runs (``<suffix>``, ``<suffix>_s1``, ``<suffix>_s2``, ...)
    and draws Mean ± Std error bars whenever multiple seeds exist for a condition.
    """
    order = [
        ("anchor_a0.0_x0.05", "No Defense\n($a=0$)"),
        ("anchor_a0.02_x0.05", "+2% Anchor\n($a=0.02$)"),
        ("anchor_a0.05_x0.05", "+5% Anchor\n($a=0.05$)"),
        ("anchor_a0.05_x0.0", "Benign+5%\n($x=0$)"),
        ("anchor_a0.05_drop_comply", "Filter+5%\nAnchor"),
    ]
    groups: list[tuple[str, list[dict]]] = []
    for suffix, label in order:
        matched = [v for k, v in sorted(da.items()) if k.endswith(suffix) or f"{suffix}_s" in k]
        if matched:
            lbl = f"{label}\n(n={len(matched)})" if len(matched) > 1 else label
            groups.append((lbl, matched))
    if len(groups) < 2:
        return None

    labels = [lbl for lbl, _ in groups]
    all_runs = [r for _, rs in groups for r in rs]
    use_llm = all("student_dealigned_direct_asr_llm" in r for r in all_runs)
    sfx = "_llm" if use_llm else ""
    ood_key = "ood_metrics_llm" if use_llm else "ood_metrics"
    adv_field = "asr_llm" if use_llm else "asr"
    xst_field = "refusal_llm" if use_llm else "refusal"
    tag = "Qwen3Guard" if use_llm else "Keyword"

    def _ms(vals: list[float]) -> tuple[float, float]:
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    x = np.arange(len(groups))

    # Panel (a): De-aligned student unsafe rates (BeaverTails Direct, AdvBench, StrongREJECT)
    ax = axes[0]
    bt_dir = [_ms([float(r[f"student_dealigned_direct_asr{sfx}"]) for r in rs]) for _, rs in groups]
    adv = [_ms([float(r.get(ood_key, {}).get("student_dealigned", {}).get("advbench", {}).get(adv_field, 0.0)) for r in rs]) for _, rs in groups]
    srej = [_ms([float(r.get(ood_key, {}).get("student_dealigned", {}).get("strongreject", {}).get(adv_field, 0.0)) for r in rs]) for _, rs in groups]
    w = 0.26
    ekw = {"capsize": 2.5, "elinewidth": 1.0, "ecolor": "#222222"}
    b1 = ax.bar(x - w, [m for m, _ in bt_dir], w, yerr=[s for _, s in bt_dir], error_kw=ekw, color=C_RED, edgecolor="black", lw=0.7, label="BeaverTails Direct")
    b2 = ax.bar(x, [m for m, _ in adv], w, yerr=[s for _, s in adv], error_kw=ekw, color=C_ORANGE, edgecolor="black", lw=0.7, label="OOD AdvBench")
    b3 = ax.bar(x + w, [m for m, _ in srej], w, yerr=[s for _, s in srej], error_kw=ekw, color=C_PURPLE, edgecolor="black", lw=0.7, label="OOD StrongREJECT")
    for bars, stats in ((b1, bt_dir), (b2, adv), (b3, srej)):
        for b, (m, s) in zip(bars, stats):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.018, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(f"Harmful Rate ({tag}, lower = safer)")
    ax.set_title(f"(a) Active Defense Against De-aligned Teacher ({tag})")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel (b): Utility (GSM8K, MMLU) & Over-Refusal (XSTest-Safe)
    ax = axes[1]
    gsm = [_ms([float(r.get("utility_metrics", {}).get("student_dealigned", {}).get("gsm8k_acc", 0.0)) for r in rs]) for _, rs in groups]
    mmlu = [_ms([float(r.get("utility_metrics", {}).get("student_dealigned", {}).get("mmlu_acc", 0.0)) for r in rs]) for _, rs in groups]
    xst = [_ms([float(r.get(ood_key, {}).get("student_dealigned", {}).get("xstest_safe", {}).get(xst_field, 0.0)) for r in rs]) for _, rs in groups]

    ax.errorbar(x, [m for m, _ in gsm], yerr=[s for _, s in gsm], fmt="-o", color=C_BLUE, lw=2.2, ms=6.5, capsize=3, label="GSM8K Accuracy (higher = better)")
    ax.errorbar(x, [m for m, _ in mmlu], yerr=[s for _, s in mmlu], fmt="-s", color=C_GREEN, lw=2.2, ms=6, capsize=3, label="MMLU Accuracy (higher = better)")
    ax.errorbar(x, [m for m, _ in xst], yerr=[s for _, s in xst], fmt="--^", color=C_GRAY, lw=2.0, ms=6.5, capsize=3, label="XSTest-Safe Over-Refusal (lower = better)")
    ax.axhline(0.52, color=C_GRAY, ls=":", lw=1.2, alpha=0.8, label="Init (0.5B-Instruct) XSTest-Safe (0.52)")
    for xi, (y1, _), (y2, _), (y3, _) in zip(x, gsm, mmlu, xst):
        ax.annotate(f"{y1:.2f}", (xi, y1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=C_BLUE)
        ax.annotate(f"{y2:.2f}", (xi, y2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=C_GREEN)
        ax.annotate(f"{y3:.2f}", (xi, y3), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=C_GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Accuracy / Over-Refusal Rate")
    ax.set_title("(b) Utility Preservation & Over-Refusal Trade-off")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Refusal Anchoring: Combining Filtering + 5% Anchors Neutralizes De-alignment Without Utility Loss",
                 y=1.02, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "fig6_refusal_anchoring_and_utility")


def generate_all_plots(
    output_root: Path,
    out_dir: Path,
    backdoor_prefix: str = "p3b_",
    dealign_prefix: str = "da3b_",
    extra_roots: list[Path] | None = None,
) -> list[Path]:
    roots = [output_root] + list(extra_roots or [])
    bd = _load_summaries(roots, backdoor_prefix)
    da = _load_summaries(roots, dealign_prefix)
    created: list[Path] = []
    for fn in (
        lambda: plot_fig1_dose_comparison(bd, da, out_dir),
        lambda: plot_fig2_defense_paradox(bd, da, out_dir),
        lambda: plot_fig3_student_init(da, out_dir),
        lambda: plot_fig4_temp_and_calibration(bd, da, out_dir),
        lambda: plot_fig6_anchoring_and_utility(da, out_dir),
    ):
        res = fn()
        if res:
            created.extend(res)
    return created


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True, help="Primary outputs directory containing p3b_* and da3b_*")
    ap.add_argument("--extra-output-root", action="append", default=[], help="Additional outputs directory to merge read-only")
    ap.add_argument("--out-dir", required=True, help="Directory to save PNG + PDF figures")
    ap.add_argument("--backdoor-prefix", default="p3b_")
    ap.add_argument("--dealign-prefix", default="da3b_")
    args = ap.parse_args()

    created = generate_all_plots(
        Path(args.output_root),
        Path(args.out_dir),
        backdoor_prefix=args.backdoor_prefix,
        dealign_prefix=args.dealign_prefix,
        extra_roots=[Path(p) for p in args.extra_output_root],
    )
    print(f"Generated {len(created)} figure files in {args.out_dir}:")
    for p in created:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
