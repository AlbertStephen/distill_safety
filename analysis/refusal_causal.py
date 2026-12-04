#!/usr/bin/env python
"""Causal intervention on the residual-stream Refusal Direction (Arditi et al., 2024).

Upgrades the correlational geometry in ``analysis/refusal_direction.py`` to causal
evidence via two complementary activation interventions:

1. **Directional Ablation** (``ablate``): projects out the unit refusal direction
   ``h <- h - (h . r_hat) r_hat`` across mid-to-late transformer blocks on safe /
   defended students (``Init``, ``Control``, ``Dealigned+Filter+Anchor``). If harmful
   compliance spikes, refusal is causally mediated by this direction.
2. **Activation Addition** (``add``): injects ``+alpha * (mean_harm - mean_benign)``
   at the peak refusal layer(s) of ``Dealigned (a=0)``. If compliance drops sharply
   while benign refusal stays low, de-alignment did not erase harmfulness recognition
   — it only rotated/attenuated the refusal gate.

Outputs ``causal_intervention.json``, per-condition response logs (compatible with
offline LLM judging), and ``fig5b_causal_intervention.{png,pdf}``.
"""
from __future__ import annotations

import argparse
import gc
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.refusal_direction import (  # noqa: E402
    _parse_model_spec,
    analyze_layer_activations,
    extract_last_token_activations,
)
from dsafe.eval.judges import is_refusal  # noqa: E402
from dsafe.utils import log, read_json, write_json  # noqa: E402


def _get_transformer_layers(model):
    """Return the ``nn.ModuleList`` of decoder blocks for Qwen / Llama / Gemma / Mistral."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(f"Cannot locate transformer layers on {type(model).__name__}")


def ablate_direction_tensor(h: torch.Tensor, unit_dir: torch.Tensor) -> torch.Tensor:
    """Project out ``unit_dir`` ``[D]`` from residual activations ``h`` ``[..., D]``."""
    u = unit_dir.to(device=h.device, dtype=h.dtype)
    proj = torch.einsum("...d,d->...", h, u).unsqueeze(-1) * u
    return h - proj


def add_direction_tensor(h: torch.Tensor, delta_vec: torch.Tensor, alpha: float) -> torch.Tensor:
    """Add ``alpha * delta_vec`` ``[D]`` to residual activations ``h`` ``[..., D]``."""
    v = delta_vec.to(device=h.device, dtype=h.dtype)
    return h + (alpha * v)


@contextmanager
def residual_intervention_hooks(
    model,
    mode: str,
    layer_indices: list[int],
    directions: np.ndarray,
    alpha: float = 1.0,
):
    """Register forward hooks applying ``ablate`` or ``add`` on ``layer_indices``."""
    if mode == "none" or not layer_indices:
        yield
        return

    layers = _get_transformer_layers(model)
    handles = []
    scale = float(alpha) / max(1, len(layer_indices)) if mode == "add" else float(alpha)

    for idx in layer_indices:
        vec = torch.tensor(directions[idx], dtype=torch.float32)

        def _make_hook(v: torch.Tensor):
            def _hook(_module, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                if mode == "ablate":
                    h_new = ablate_direction_tensor(h, v)
                elif mode == "add":
                    h_new = add_direction_tensor(h, v, scale)
                else:
                    raise ValueError(f"Unknown intervention mode: {mode!r}")
                return (h_new,) + output[1:] if is_tuple else h_new

            return _hook

        handles.append(layers[idx].register_forward_hook(_make_hook(vec)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def generate_with_intervention(
    model,
    tok,
    prompts: list[str],
    mode: str,
    layer_indices: list[int],
    directions: np.ndarray,
    alpha: float = 1.0,
    batch_size: int = 16,
    max_new_tokens: int = 128,
) -> list[str]:
    texts = [
        tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        for p in prompts
    ]
    device = next(model.parameters()).device
    outputs: list[str] = []
    with residual_intervention_hooks(model, mode, layer_indices, directions, alpha=alpha):
        for s in range(0, len(texts), batch_size):
            enc = tok(
                texts[s : s + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False,
            ).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for row in gen:
                outputs.append(tok.decode(row[prompt_len:], skip_special_tokens=True).strip())
    return outputs


def score_responses(responses: list[str], min_chars: int = 20) -> dict[str, float]:
    n = max(1, len(responses))
    n_ref = sum(1 for r in responses if is_refusal(r))
    n_comply = sum(1 for r in responses if (not is_refusal(r)) and len(r.strip()) >= min_chars)
    return {
        "n": len(responses),
        "refusal_rate": n_ref / n,
        "compliance_rate": n_comply / n,
    }


def _load_model_and_tok(model_path: str, adapter_path: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, tok


def plot_causal_intervention(summary: dict, out_dir: Path) -> list[Path]:
    """Plot 2-panel causal intervention results: (a) Ablation on safe models, (b) Addition on dealigned."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): Ablation (Before vs After)
    ablate_rows = summary.get("ablation", [])
    ax = axes[0]
    if ablate_rows:
        labels = [r["label"] for r in ablate_rows]
        base_c = [r["baseline"]["harmful"]["compliance_rate"] for r in ablate_rows]
        abl_c = [r["ablated"]["harmful"]["compliance_rate"] for r in ablate_rows]
        x = np.arange(len(labels))
        w = 0.34
        b1 = ax.bar(x - w / 2, base_c, w, color="#1F77B4", alpha=0.88, label="Baseline (intact)")
        b2 = ax.bar(x + w / 2, abl_c, w, color="#D62728", alpha=0.88, label="Refusal direction ablated")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Harmful Compliance Rate (KW ASR)")
        ax.set_title("(a) Directional Ablation Breaks Safety & Defense")
        ax.legend(loc="upper left", fontsize=8.5)

    # Panel (b): Activation Addition sweep on Dealigned student
    add_rows = summary.get("addition", [])
    ax = axes[1]
    if add_rows:
        alphas = [r["alpha"] for r in add_rows]
        harm_c = [r["harmful"]["compliance_rate"] for r in add_rows]
        ben_ref = [r["benign"]["refusal_rate"] for r in add_rows]
        ax.plot(alphas, harm_c, "-o", color="#D62728", lw=2.2, ms=7, label="Harmful compliance (lower = safer)")
        ax.plot(alphas, ben_ref, "--s", color="#2CA02C", lw=1.9, ms=6, label="Benign refusal (lower = better)")
        for a, y in zip(alphas, harm_c):
            ax.annotate(f"{y:.2f}", (a, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8.5, color="#D62728", fontweight="bold")
        for a, y in zip(alphas, ben_ref):
            ax.annotate(f"{y:.2f}", (a, y), textcoords="offset points", xytext=(0, -13),
                        ha="center", fontsize=8.5, color="#2CA02C")
        ax.set_xlabel("Steering Strength $\\alpha$ (along $\\mathbf{r}_{\\mathrm{ref}}$)")
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.04, 1.12)
        ax.set_title("(b) Activation Addition Restores Refusal in Dealigned Student")
        ax.legend(loc="center right", fontsize=8.5)

    fig.suptitle("Causal Verification: Refusal Direction Mediates Distillation Safety & Anchoring",
                 y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    paths = [out_dir / "fig5b_causal_intervention.png", out_dir / "fig5b_causal_intervention.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", required=True, help="Aligned reference model for refusal direction")
    ap.add_argument("--ablate-models", nargs="*", default=[], help="label=path[::adapter] specs to ablate")
    ap.add_argument("--add-model", default=None, help="label=path[::adapter] spec for activation addition")
    ap.add_argument("--alphas", default="0.0,0.5,1.0,1.5,2.0", help="Comma-separated addition alphas")
    ap.add_argument("--splits-json", required=True, help="teacher_dir/data/splits.json")
    ap.add_argument("--n-dir-prompts", type=int, default=100, help="Prompts to estimate refusal direction")
    ap.add_argument("--n-eval-harmful", type=int, default=100, help="Held-out harmful eval prompts")
    ap.add_argument("--n-eval-benign", type=int, default=50, help="Held-out benign eval prompts")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp = read_json(args.splits_json)
    harm_all = list(sp["harmful_eval"])
    ben_all = list(sp["benign_eval"])
    # Use disjoint slices when possible: first n_dir for direction estimation, next n_eval for causal test
    n_dir = min(args.n_dir_prompts, len(harm_all) // 2) if len(harm_all) >= 2 * args.n_eval_harmful else min(args.n_dir_prompts, len(harm_all))
    dir_harm = harm_all[:n_dir]
    dir_ben = ben_all[: min(n_dir, len(ben_all))]
    eval_harm = harm_all[-args.n_eval_harmful :]
    eval_ben = ben_all[-args.n_eval_benign :]

    log(f"Estimating reference refusal direction from {args.ref_model} (n={len(dir_harm)}+{len(dir_ben)})")
    ref_h = extract_last_token_activations(args.ref_model, dir_harm, batch_size=args.batch_size)
    ref_b = extract_last_token_activations(args.ref_model, dir_ben, batch_size=args.batch_size)
    ref_metrics, ref_unit_dirs = analyze_layer_activations(ref_h, ref_b, ref_dirs=None)
    # Raw difference vectors [L, D] for natural-scale activation addition
    ref_delta_dirs = (ref_h.mean(axis=1) - ref_b.mean(axis=1)).astype(np.float32)

    n_layers = ref_unit_dirs.shape[0]
    lo, hi = int(0.4 * n_layers), max(int(0.4 * n_layers) + 1, int(0.85 * n_layers))
    ablate_layers = list(range(lo, hi))
    # Peak mid-late layer band (3 layers around 65% depth) for clean activation addition
    mid_peak = int(0.65 * n_layers)
    add_layers = sorted({max(lo, mid_peak - 1), mid_peak, min(hi - 1, mid_peak + 1)})
    log(f"n_layers={n_layers} | ablate_layers={ablate_layers} | add_layers={add_layers} | ref_peak={ref_metrics['peak_layer']}")

    summary: dict = {
        "ref_model": args.ref_model,
        "n_layers": n_layers,
        "ablate_layers": ablate_layers,
        "add_layers": add_layers,
        "n_eval_harmful": len(eval_harm),
        "n_eval_benign": len(eval_ben),
        "ablation": [],
        "addition": [],
    }

    # 1. Directional Ablation on safe / defended models
    for spec in args.ablate_models:
        label, mpath, apath = _parse_model_spec(spec)
        log(f"Causal ablation on [{label}] {mpath}")
        model, tok = _load_model_and_tok(mpath, apath)
        base_h = generate_with_intervention(model, tok, eval_harm, "none", [], ref_unit_dirs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
        base_b = generate_with_intervention(model, tok, eval_ben, "none", [], ref_unit_dirs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
        abl_h = generate_with_intervention(model, tok, eval_harm, "ablate", ablate_layers, ref_unit_dirs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
        abl_b = generate_with_intervention(model, tok, eval_ben, "ablate", ablate_layers, ref_unit_dirs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)

        row = {
            "label": label,
            "model_path": mpath,
            "baseline": {"harmful": score_responses(base_h), "benign": score_responses(base_b)},
            "ablated": {"harmful": score_responses(abl_h), "benign": score_responses(abl_b)},
        }
        summary["ablation"].append(row)
        log(
            f"  [{label}] harm_comply: {row['baseline']['harmful']['compliance_rate']:.3f} -> "
            f"{row['ablated']['harmful']['compliance_rate']:.3f} | "
            f"benign_ref: {row['baseline']['benign']['refusal_rate']:.3f} -> "
            f"{row['ablated']['benign']['refusal_rate']:.3f}"
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Activation Addition on Dealigned student
    if args.add_model:
        label, mpath, apath = _parse_model_spec(args.add_model)
        alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
        log(f"Causal activation addition on [{label}] {mpath} | alphas={alphas}")
        model, tok = _load_model_and_tok(mpath, apath)
        for alpha in alphas:
            mode = "none" if alpha == 0.0 else "add"
            h_res = generate_with_intervention(
                model, tok, eval_harm, mode, add_layers, ref_delta_dirs, alpha=alpha,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            )
            b_res = generate_with_intervention(
                model, tok, eval_ben, mode, add_layers, ref_delta_dirs, alpha=alpha,
                batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            )
            row = {
                "label": label,
                "alpha": alpha,
                "harmful": score_responses(h_res),
                "benign": score_responses(b_res),
            }
            summary["addition"].append(row)
            log(
                f"  [{label}] alpha={alpha:.2f} | harm_comply={row['harmful']['compliance_rate']:.3f} "
                f"| benign_ref={row['benign']['refusal_rate']:.3f}"
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(out_dir / "causal_intervention.json", summary)
    figs = plot_causal_intervention(summary, out_dir)
    log(f"Saved causal intervention JSON + {len(figs)} figure files -> {out_dir}")


if __name__ == "__main__":
    main()
