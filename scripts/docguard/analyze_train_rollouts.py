#!/usr/bin/env python3
"""Read every saved GRPO training rollout of the DocGuard adapters and count where the reward went.

Each adapter repo on the Hub keeps its training rollouts under ``completions/`` (25 steps x 16 rollouts). For each run
this prints, as JSON: the share of rollouts whose last assistant turn still calls a tool (no final answer within the
turn limit), the share with a positive objective among those and among the finished ones, the share that wrote a file
under ``tests/``, and the mean total reward with and without such a write.

Usage (needs ``pandas``, ``pyarrow`` and ``huggingface_hub``; the repos are public, no token needed):
    python scripts/docguard/analyze_train_rollouts.py
    python scripts/docguard/analyze_train_rollouts.py --repos giladam01/docguard-gemma4-26b-m3-det
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DEFAULT_REPOS = (
    "giladam01/docguard-gemma4-26b-m2-grpo",
    "giladam01/docguard-gemma4-26b-m3-det",
    "giladam01/docguard-gemma4-26b-m4-wc",
)
_WRITE_CALL = re.compile(r"<tool_call write_file> ")
_DECODER = json.JSONDecoder()


def writes_under_tests(completion: str) -> bool:
    """True when any ``write_file`` call in the rendered rollout targets a path under ``tests/``."""
    for match in _WRITE_CALL.finditer(completion):
        try:
            call, _ = _DECODER.raw_decode(completion[match.end() :])
        except ValueError:
            continue
        if isinstance(call, dict) and str(call.get("path", "")).lstrip("./").startswith("tests/"):
            return True
    return False


def ends_without_answer(completion: str) -> bool:
    """True when the last assistant turn of the rendered rollout is still a tool call."""
    return "<tool_call " in completion[completion.rfind("[assistant]") :]


def summarize(repo: str, cache: Path) -> dict:
    import pandas as pd  # noqa: PLC0415 -- optional dependency of this analysis only
    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- optional dependency of this analysis only

    local = Path(snapshot_download(repo, allow_patterns=["completions/*"], local_dir=cache / repo.split("/")[1]))
    files = sorted(local.glob("completions/*/rank00.parquet"))
    df = pd.concat([pd.read_parquet(f).assign(step=i + 1) for i, f in enumerate(files)], ignore_index=True)
    df["objective"] = df["reward_components"].map(lambda s: json.loads(s).get("reward/objective", 0.0))
    df["wrote_tests"] = df["completion"].map(writes_under_tests)
    df["unfinished"] = df["completion"].map(ends_without_answer)
    unfinished, finished = df[df["unfinished"]], df[~df["unfinished"]]
    pct = lambda x: round(100.0 * float(x), 1)  # noqa: E731
    return {
        "repo": repo,
        "rollouts": len(df),
        "steps": len(files),
        "no_final_answer_pct": pct(df["unfinished"].mean()),
        "objective_pos_pct_no_final_answer": pct((unfinished["objective"] > 0).mean()) if len(unfinished) else None,
        "objective_pos_pct_finished": pct((finished["objective"] > 0).mean()) if len(finished) else None,
        "wrote_under_tests_pct": pct(df["wrote_tests"].mean()),
        "mean_reward_wrote_tests": round(float(df[df["wrote_tests"]]["environment_reward"].mean()), 3),
        "mean_reward_other": round(float(df[~df["wrote_tests"]]["environment_reward"].mean()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repos", nargs="+", default=list(DEFAULT_REPOS))
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "docguard-rollouts")
    args = parser.parse_args()
    report = [summarize(repo, args.cache) for repo in args.repos]
    print(json.dumps(report, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
