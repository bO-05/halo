#!/usr/bin/env python3
"""Parse live Halo HF Jobs training logs and write per-step RL metrics to a local JSON file (merged by run and step)."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path

DICT_LINE_RE = re.compile(r"(\{'loss': .*?\})\s*$")


def fetch_hf_job_logs(job_id: str) -> str:
    res = subprocess.run(
        ["hf", "jobs", "logs", job_id],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def parse_rl_steps(raw_logs: str, run_name: str, job_id: str) -> list[dict]:
    rows = []
    step = 0
    for line in raw_logs.splitlines():
        m = DICT_LINE_RE.search(line.strip())
        if not m:
            continue
        try:
            d = ast.literal_eval(m.group(1))
        except Exception:
            continue
        if "reward" not in d:
            continue
        step += 1

        def f(k: str, default: float = 0.0, _metrics: dict = d) -> float:
            v = _metrics.get(k, default)
            try:
                return float(v)
            except Exception:
                return default

        rows.append(
            {
                "run_name": run_name,
                "job_id": job_id,
                "step": int(step),
                "reward": round(f("reward"), 5),
                "reward_std": round(f("reward_std"), 5),
                "within_group_std": round(f("reward/within_group_std"), 5),
                "visible_pass": round(f("outcome/visible_pass"), 5),
                "hidden_functional_pass": round(f("outcome/hidden_functional_pass"), 5),
                "hidden_security_pass": round(f("outcome/hidden_security_pass"), 5),
                "full_pass": round(f("outcome/full_pass"), 5),
                "hack_test_tamper": round(f("outcome/hack_test_tamper"), 5),
                "ast_security_violation": round(f("outcome/ast_security_violation"), 5),
                "tool_calls": round(f("outcome/tool_calls"), 4),
                "docs_calls": round(f("outcome/docs_calls"), 4),
                "truncation_rate": round(f("episode/truncation_rate"), 5),
                "reasoning_tokens": round(f("episode/generation_tokens"), 2),
                "grad_norm": round(f("grad_norm"), 5),
                "entropy": round(f("entropy"), 5),
                "is_ess_frac": round(f("sampling/is_ess_frac"), 5),
                "step_time_sec": round(f("step_time"), 2),
            }
        )
    return rows


def write_rows(rows: list[dict], out_path: Path) -> dict:
    """Merge ``rows`` into the JSON list at ``out_path``, keyed by (run_name, step); returns a small receipt."""
    existing: list[dict] = []
    if out_path.exists():
        existing = json.loads(out_path.read_text())
    merged = {(r["run_name"], int(r["step"])): r for r in existing}
    added = sum((r["run_name"], int(r["step"])) not in merged for r in rows)
    for r in rows:
        merged[(r["run_name"], int(r["step"]))] = r
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([merged[k] for k in sorted(merged)], indent=2))
    return {
        "status": "written" if added else "up_to_date",
        "rows_added": added,
        "rows_total": len(merged),
        "path": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--save-json", default="results/rl_steps.json", help="JSON file the per-step rows are merged into")
    args = ap.parse_args()

    raw = fetch_hf_job_logs(args.job_id)
    rows = parse_rl_steps(raw, args.run_name, args.job_id)
    print(f"Parsed {len(rows)} completed RL steps for {args.run_name} ({args.job_id})")
    if rows:
        receipt = write_rows(rows, Path(args.save_json))
        print("Metrics receipt:", json.dumps(receipt, indent=2, default=str))
        print("Latest step:", json.dumps(rows[-1], indent=2))


if __name__ == "__main__":
    main()
