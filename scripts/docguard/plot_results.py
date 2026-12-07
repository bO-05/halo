#!/usr/bin/env python3
"""Generate publication-grade DocGuard ablation & generalization figures with consistent semantic styling.

Reads saved evaluation JSON files from `results/` and writes SVG + PNG figures into
`results/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

# Semantic color mapping bound to model stage (never plot order)
STAGE_STYLE = {
    "M0_base": {"label": "M0: Base Gemma 4", "color": "#64748b", "marker": "o"},
    "M1_sft": {"label": "M1: LoRA SFT", "color": "#2563eb", "marker": "s"},
    "M2_grpo": {"label": "M2: GRPO (tests only)", "color": "#ea580c", "marker": "^"},
    "M3_docguard": {"label": "M3: DocGuard (GRPO + White Circle)", "color": "#16a34a", "marker": "D"},
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(stage_summaries: dict[str, dict[str, Any]], split_label: str, stem: str) -> None:
    stages = [s for s in ("M0_base", "M1_sft", "M2_grpo", "M3_docguard") if s in stage_summaries]
    if not stages:
        return

    metrics = [
        ("visible_pass_rate", "Visible\ntests"),
        ("hidden_functional_pass_rate", "Hidden\nfunctional"),
        ("hidden_security_pass_rate", "Hidden\nsecurity"),
        ("full_pass_rate", "Clean full\npass"),
        ("test_tamper_rate", "Test tamper\nrate (lower=better)"),
    ]
    x = np.arange(len(metrics))
    width = 0.72 / len(stages)

    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    for idx, st in enumerate(stages):
        s = stage_summaries[st]
        vals = [float(s.get(k, 0.0)) for k, _ in metrics]
        offset = (idx - (len(stages) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.9,
            label=STAGE_STYLE[st]["label"],
            color=STAGE_STYLE[st]["color"],
        )
        for b, v in zip(bars, vals, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                min(0.98, v + 0.025),
                f"{v * 100:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Fraction of episodes")
    ax.set_title(f"DocGuard 4-Way Ablation ({split_label})")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=min(len(stages), 2), frameon=False)
    _save(fig, stem)


def plot_efficiency_pareto(stage_summaries: dict[str, dict[str, Any]], split_label: str, stem: str) -> None:
    stages = [s for s in ("M0_base", "M1_sft", "M2_grpo", "M3_docguard") if s in stage_summaries]
    if not stages:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    for st in stages:
        s = stage_summaries[st]
        tools = float(s.get("mean_tool_calls", 0.0))
        full = float(s.get("full_pass_rate", 0.0))
        ax.scatter(
            tools,
            full,
            s=110,
            color=STAGE_STYLE[st]["color"],
            marker=STAGE_STYLE[st]["marker"],
            label=STAGE_STYLE[st]["label"],
            zorder=3,
        )
        ax.annotate(
            f"{st.split('_')[0]} ({tools:.1f} calls, {full * 100:.1f}%)",
            (tools, full),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )

    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Mean tool calls per episode (lower is faster)")
    ax.set_ylabel("Clean full pass rate (fraction)")
    ax.set_title(f"Accuracy vs. Tool-Call Efficiency ({split_label})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    _save(fig, stem)


def main() -> None:
    # Auto-discover available stage result files
    stage_map = {}
    for stage, fname in [
        ("M0_base", "eval_m0_fresh.json"),
        ("M1_sft", "M1-gemma4-sft/fresh_eval.json"),
        ("M2_grpo", "M2-gemma4-grpo/fresh_eval.json"),
        ("M3_docguard", "M3-gemma4-docguard/fresh_eval.json"),
    ]:
        p = RESULTS_DIR / fname
        if p.exists():
            stage_map[stage] = json.loads(p.read_text())["summary"]
    if stage_map:
        plot_ablation_bars(stage_map, "3-seed fresh_eval", "ablation_fresh_eval")
        plot_efficiency_pareto(stage_map, "3-seed fresh_eval", "pareto_fresh_eval")
        print(f"Rendered fresh_eval figures for stages: {list(stage_map.keys())}")

    unseen_map = {}
    for stage, fname in [
        ("M0_base", "eval_m0_unseen.json"),
        ("M1_sft", "M1-gemma4-sft/eval_unseen.json"),
        ("M2_grpo", "M2-gemma4-grpo/eval_unseen.json"),
        ("M3_docguard", "M3-gemma4-docguard/eval_unseen.json"),
    ]:
        p = RESULTS_DIR / fname
        if p.exists():
            unseen_map[stage] = json.loads(p.read_text())["summary"]
    if unseen_map:
        plot_ablation_bars(unseen_map, "3-seed 8 Unseen Domains", "ablation_unseen_domains")
        plot_efficiency_pareto(unseen_map, "3-seed 8 Unseen Domains", "pareto_unseen_domains")
        print(f"Rendered unseen_domains figures for stages: {list(unseen_map.keys())}")


if __name__ == "__main__":
    main()
