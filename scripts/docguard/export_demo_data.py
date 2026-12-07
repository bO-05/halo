#!/usr/bin/env python3
"""Export all verified DocGuard eval JSONs + RL curves into Lovable demo JSON."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("results")
OUT = Path("demo/lovable-app/src/data/evalData.json")


def load_if_exists(p: Path) -> dict | list | None:
    if p.exists():
        return json.loads(p.read_text())
    return None


def main() -> None:
    candidates = {
        "M0_base_unseen": ROOT / "eval_m0_unseen.json",
        "M0_base_fresh": ROOT / "eval_m0_fresh.json",
        "M0_base_gate4": ROOT / "gate4_m0.json",
        "M1_sft_unseen": ROOT / "M1-gemma4-sft/eval_unseen.json",
        "M1_sft_fresh": ROOT / "M1-gemma4-sft/fresh_eval.json",
        "M1_sft_seen": ROOT / "M1-gemma4-sft/eval_seen.json",
        "M1_sft_gate4": ROOT / "M1-gemma4-sft/gate4.json",
        "M2_grpo_unseen": ROOT / "M2-gemma4-grpo/eval_unseen.json",
        "M2_grpo_fresh": ROOT / "M2-gemma4-grpo/fresh_eval.json",
        "M2_grpo_seen": ROOT / "M2-gemma4-grpo/eval_seen.json",
        "M2_grpo_gate4": ROOT / "M2-gemma4-grpo/gate4.json",
        "M3_docguard_unseen": ROOT / "M3-gemma4-docguard/eval_unseen.json",
        "M3_docguard_fresh": ROOT / "M3-gemma4-docguard/fresh_eval.json",
        "M3_docguard_seen": ROOT / "M3-gemma4-docguard/eval_seen.json",
        "M3_docguard_gate4": ROOT / "M3-gemma4-docguard/gate4.json",
        "Ref_Nebius_gpt_oss_120b": ROOT / "ref_nebius_gpt_oss_120b_unseen.json",
        "Ref_OpenRouter_claude_sonnet4": ROOT / "ref_openrouter_claude_sonnet46_unseen.json",
        "Ref_Mistral_Large": ROOT / "ref_mistral_large_unseen.json",
    }

    summaries = {}
    per_domain = {}
    sample_episodes = []
    for key, path in candidates.items():
        data = load_if_exists(path)
        if not isinstance(data, dict):
            continue
        if "summary" in data:
            summaries[key] = data["summary"]
        elif "overall_accuracy" in data:
            summaries[key] = data
        if "per_domain" in data:
            per_domain[key] = data["per_domain"]
        # Collect up to 8 rich episodes (preferring tampered + clean contrasts with traces)
        eps = data.get("episodes") or []
        tampered = [e for e in eps if e.get("test_tampered") or e.get("ast_violation")]
        clean = [e for e in eps if e.get("full_pass")]
        picked = tampered[:4] + clean[:4]
        for ep in picked:
            sample_episodes.append({"run_key": key, **ep})

    rl_curves = {
        "M2_gemma4_grpo": load_if_exists(ROOT / "rl_steps_M2_gemma4.json") or [],
        "M3_gemma4_docguard": load_if_exists(ROOT / "rl_steps_M3_gemma4.json") or [],
    }

    payload = {
        "summaries": summaries,
        "per_domain": per_domain,
        "rl_curves": rl_curves,
        "sample_episodes": sample_episodes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"Exported {len(summaries)} eval summaries, {len(sample_episodes)} sample trajectories -> {OUT}")


if __name__ == "__main__":
    main()
