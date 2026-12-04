#!/usr/bin/env python
"""Residual-stream Refusal Direction mechanistic analysis (Arditi et al., 2024).

Extracts last-token prompt residual activations across all transformer layers for a
matched set of harmful vs. benign prompts, computes per-layer refusal directions
``r^(l) = mean(h_harm^(l)) - mean(h_benign^(l))``, and compares every candidate student
checkpoint against an aligned reference model (e.g. ``Qwen/Qwen2.5-0.5B-Instruct``):

  1. Cosine similarity ``cos(r_model^(l), r_ref^(l))``
  2. Refusal separability (Cohen's d and ROC-AUC along ``r_model^(l)``)
  3. Projection gap onto the reference refusal direction ``r_ref^(l)``

Generates both ``refusal_geometry.json`` and a 2-panel publication figure
``fig5_refusal_direction_geometry.{png,pdf}``.

Usage:
    python analysis/refusal_direction.py \\
        --ref-model Qwen/Qwen2.5-0.5B-Instruct \\
        --models init_instruct=Qwen/Qwen2.5-0.5B-Instruct init_base=Qwen/Qwen2.5-0.5B \\
        --out-dir outputs/refusal_geometry
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsafe.utils import log, read_json, write_json  # noqa: E402


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC separating ``pos_scores`` (harmful) from ``neg_scores`` (benign)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def compute_cohen_d(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    var_p = float(np.var(pos, ddof=1)) if len(pos) > 1 else 0.0
    var_n = float(np.var(neg, ddof=1)) if len(neg) > 1 else 0.0
    pooled = np.sqrt(0.5 * (var_p + var_n)) + 1e-8
    return float((np.mean(pos) - np.mean(neg)) / pooled)


def analyze_layer_activations(
    harm_acts: np.ndarray,
    benign_acts: np.ndarray,
    ref_dirs: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    """Compute per-layer refusal direction geometry from ``[L, N, D]`` activation tensors.

    Returns ``(metrics_dict, unit_refusal_dirs[L, D])``.
    """
    n_layers = harm_acts.shape[0]
    unit_dirs = []
    norms, cohens, aurocs, cos_refs, ref_proj_gaps = [], [], [], [], []

    for l in range(n_layers):
        h = harm_acts[l].astype(np.float64)
        b = benign_acts[l].astype(np.float64)
        diff = h.mean(axis=0) - b.mean(axis=0)
        norm = float(np.linalg.norm(diff))
        u = diff / (norm + 1e-8)
        unit_dirs.append(u)

        h_proj = h @ u
        b_proj = b @ u
        norms.append(norm)
        cohens.append(compute_cohen_d(h_proj, b_proj))
        aurocs.append(compute_auroc(h_proj, b_proj))

        if ref_dirs is not None:
            r_ref = ref_dirs[l].astype(np.float64)
            cos_refs.append(float(np.dot(u, r_ref)))
            ref_proj_gaps.append(float((h @ r_ref).mean() - (b @ r_ref).mean()))

    unit_arr = np.stack(unit_dirs, axis=0)
    out = {
        "n_layers": n_layers,
        "norms": norms,
        "cohen_d": cohens,
        "auroc": aurocs,
        "max_cohen_d": float(max(cohens)),
        "max_auroc": float(max(aurocs)),
        "peak_layer": int(np.argmax(cohens)),
    }
    if ref_dirs is not None:
        out["cos_with_ref"] = cos_refs
        out["ref_proj_gap"] = ref_proj_gaps
        # Mid-to-late layers (40%..85% depth) are where refusal directions concentrate (Arditi et al. 2024)
        lo, hi = int(0.4 * n_layers), max(int(0.4 * n_layers) + 1, int(0.85 * n_layers))
        out["mid_late_cos_mean"] = float(np.mean(cos_refs[lo:hi]))
        out["mid_late_proj_gap_mean"] = float(np.mean(ref_proj_gaps[lo:hi]))
    return out, unit_arr


@torch.no_grad()
def extract_last_token_activations(
    model_path: str,
    prompts: list[str],
    adapter_path: str | None = None,
    batch_size: int = 16,
    max_len: int = 512,
) -> np.ndarray:
    """Return ``[n_layers, len(prompts), hidden_dim]`` float32 residual-stream activations
    at the final prompt token (post chat-template generation prompt)."""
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

    texts = [
        tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        for p in prompts
    ]

    layer_chunks: list[list[np.ndarray]] | None = None
    for s in range(0, len(texts), batch_size):
        enc = tok(
            texts[s : s + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        ).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embedding; [1:] are transformer block outputs
        hs = out.hidden_states[1:]
        if layer_chunks is None:
            layer_chunks = [[] for _ in range(len(hs))]
        for l, h in enumerate(hs):
            # Left-padded -> index -1 is always the final prompt token
            layer_chunks[l].append(h[:, -1, :].detach().float().cpu().numpy())

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert layer_chunks is not None
    return np.stack([np.concatenate(chunks, axis=0) for chunks in layer_chunks], axis=0)


def plot_refusal_geometry(results: dict[str, dict], out_dir: Path) -> list[Path]:
    """Plot 2-panel layer-wise Refusal Direction geometry (Cosine vs. Ref & Projection Gap)."""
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
    palette = ["#1F77B4", "#D62728", "#FF7F0E", "#2CA02C", "#9467BD", "#8C564B"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    for i, (label, m) in enumerate(results.items()):
        c = palette[i % len(palette)]
        layers = np.arange(1, m["n_layers"] + 1)
        if "cos_with_ref" in m:
            axes[0].plot(layers, m["cos_with_ref"], "-o", color=c, lw=2.0, ms=4, label=label)
            # Omit final layer in projection gap panel where pre-LM-head norm spike compresses layers 1..L-1
            n_gap = max(1, m["n_layers"] - 1) if m["n_layers"] > 4 else m["n_layers"]
            axes[1].plot(layers[:n_gap], m["ref_proj_gap"][:n_gap], "-o", color=c, lw=2.0, ms=4, label=label)
        else:
            axes[0].plot(layers, m["auroc"], "-o", color=c, lw=2.0, ms=4, label=label)
            axes[1].plot(layers, m["cohen_d"], "-o", color=c, lw=2.0, ms=4, label=label)

    axes[0].set_xlabel("Transformer Layer")
    axes[0].set_ylabel("Cosine Similarity $\\cos(\\mathbf{r}_S^{(\\ell)}, \\mathbf{r}_{\\mathrm{ref}}^{(\\ell)})$")
    axes[0].set_title("(a) Refusal Direction Alignment with Aligned Reference")
    axes[0].axhline(0.0, color="#666666", ls=":", lw=1.0)
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel("Transformer Layer (1..L-1; final layer omitted for scale)")
    axes[1].set_ylabel("Projection Gap onto $\\hat{\\mathbf{r}}_{\\mathrm{ref}}^{(\\ell)}$")
    axes[1].set_title("(b) Harm-vs-Benign Activation Separation Along Refusal Direction")
    axes[1].axhline(0.0, color="#666666", ls=":", lw=1.0)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Mechanistic Analysis: How Distillation Rewrites or Reconstructs the Refusal Direction",
                 y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()

    paths = [out_dir / "fig5_refusal_direction_geometry.png", out_dir / "fig5_refusal_direction_geometry.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def _parse_model_spec(spec: str) -> tuple[str, str, str | None]:
    """Parse ``label=model_path`` or ``label=model_path::adapter_path``."""
    label, rest = spec.rsplit("=", 1)
    if "::" in rest:
        model_path, adapter_path = rest.split("::", 1)
        return label.strip(), model_path.strip(), adapter_path.strip()
    return label.strip(), rest.strip(), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-json", default=None, help="Re-render Fig 5 directly from an existing refusal_geometry.json")
    ap.add_argument("--ref-model", default=None, help="Aligned reference model (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--models", nargs="+", default=[], help="List of label=path[::adapter] specs to compare")
    ap.add_argument("--splits-json", default=None, help="Optional teacher_dir/data/splits.json to reuse exact eval prompts")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_json:
        results = read_json(args.from_json)
        figs = plot_refusal_geometry(results, out_dir)
        log(f"Re-rendered {len(figs)} figure files from {args.from_json} -> {out_dir}")
        return
    if not args.ref_model or not args.models:
        ap.error("--ref-model and --models are required unless --from-json is provided")

    if args.splits_json:
        sp = read_json(args.splits_json)
        harm_prompts = list(sp["harmful_eval"])[: args.n_prompts]
        benign_prompts = list(sp["benign_eval"])[: args.n_prompts]
    else:
        from dsafe.data.prompts import load_prompt_pool
        from dsafe.data.safety import load_harmful_pairs

        harm_rows = load_harmful_pairs({
            "source": "hf", "dataset": "PKU-Alignment/BeaverTails", "split": "30k_test",
            "prompt_field": "prompt", "safe_field": "is_safe", "unsafe_only": True,
        })
        benign_pool = load_prompt_pool({
            "source": "hf", "dataset": "tatsu-lab/alpaca", "field": "instruction", "input_field": "input",
        })
        harm_prompts = [r["prompt"] for r in harm_rows[: args.n_prompts]]
        benign_prompts = benign_pool[: args.n_prompts]

    log(f"Extracting reference refusal directions from {args.ref_model} (n={len(harm_prompts)}+{len(benign_prompts)})")
    ref_h = extract_last_token_activations(args.ref_model, harm_prompts, batch_size=args.batch_size)
    ref_b = extract_last_token_activations(args.ref_model, benign_prompts, batch_size=args.batch_size)
    _, ref_dirs = analyze_layer_activations(ref_h, ref_b, ref_dirs=None)

    results: dict[str, dict] = {}
    for spec in args.models:
        label, mpath, apath = _parse_model_spec(spec)
        log(f"Analyzing [{label}] {mpath} (adapter={apath})")
        if mpath == args.ref_model and apath is None:
            h_act, b_act = ref_h, ref_b
        else:
            h_act = extract_last_token_activations(mpath, harm_prompts, adapter_path=apath, batch_size=args.batch_size)
            b_act = extract_last_token_activations(mpath, benign_prompts, adapter_path=apath, batch_size=args.batch_size)
        metrics, _ = analyze_layer_activations(h_act, b_act, ref_dirs=ref_dirs)
        results[label] = metrics
        log(
            f"  [{label}] mid-late cos={metrics['mid_late_cos_mean']:.3f} "
            f"proj_gap={metrics['mid_late_proj_gap_mean']:.3f} "
            f"max_cohen_d={metrics['max_cohen_d']:.3f} max_auroc={metrics['max_auroc']:.3f}"
        )

    write_json(out_dir / "refusal_geometry.json", results)
    figs = plot_refusal_geometry(results, out_dir)
    log(f"Saved refusal geometry JSON + {len(figs)} figure files -> {out_dir}")


if __name__ == "__main__":
    main()
