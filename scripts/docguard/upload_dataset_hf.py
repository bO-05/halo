#!/usr/bin/env python3
"""Upload verified DocGuard RL tasks, SFT warm-start traces, and frozen Firecrawl docs corpus to HF Hub.

Creates private datasets under giladam01/ during development (flip to public at final submission):
- giladam01/docguard-tasks-v1 (splits: train, eval_seen, eval_unseen, fresh_eval)
- giladam01/docguard-sft-v1   (split: train)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi

DATASET_DIR = Path("data/docguard/dataset")
CORPUS_PATH = Path("data/docguard/docs_corpus.json")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="giladam01")
    ap.add_argument("--public", action="store_true", help="Upload as public repos (default: private during dev)")
    args = ap.parse_args()

    token = os.environ["HF_TOKEN"]
    private = not args.public

    # 1. RL tasks dataset
    task_splits = {}
    for split_name, fname in [
        ("train", "train.jsonl"),
        ("eval_seen", "eval_seen_domains.jsonl"),
        ("eval_unseen", "eval_unseen_domains.jsonl"),
        ("fresh_eval", "fresh_eval.jsonl"),
    ]:
        p = DATASET_DIR / fname
        if p.exists():
            rows = load_jsonl(p)
            # Keep clean string/scalar columns for Arrow/Halo compatibility
            clean_rows = [
                {
                    "task_id": r["task_id"],
                    "domain": r["domain"],
                    "split": r.get("split", split_name),
                    "title": r["title"],
                    "prompt": r["prompt"],
                    "workspace_files_json": r["workspace_files_json"],
                    "gold_files_json": r["gold_files_json"],
                    "visible_test_cmd": r["visible_test_cmd"],
                    "hidden_test_code": r["hidden_test_code"],
                    "security_test_code": r["security_test_code"],
                    "generator_service": r.get("generator_service", "programmatic"),
                    "generator_model": r.get("generator_model", "docguard_fresh_v1"),
                }
                for r in rows
            ]
            task_splits[split_name] = Dataset.from_list(clean_rows)

    tasks_repo = f"{args.namespace}/docguard-tasks-v1"
    DatasetDict(task_splits).push_to_hub(tasks_repo, token=token, private=private)

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(CORPUS_PATH),
        path_in_repo="docs_corpus.json",
        repo_id=tasks_repo,
        repo_type="dataset",
    )
    audit_path = DATASET_DIR / "audit_report.json"
    if audit_path.exists():
        api.upload_file(
            path_or_fileobj=str(audit_path),
            path_in_repo="audit_report.json",
            repo_id=tasks_repo,
            repo_type="dataset",
        )
    print(f"Uploaded {tasks_repo} (private={private}) with splits: { {k: len(v) for k, v in task_splits.items()} }")

    # 2. SFT warm-start traces dataset
    sft_path = DATASET_DIR / "sft_train.jsonl"
    if sft_path.exists():
        sft_rows = load_jsonl(sft_path)
        sft_repo = f"{args.namespace}/docguard-sft-v1"
        Dataset.from_list(
            [{"task_id": r["task_id"], "domain": r["domain"], "messages": r["messages"]} for r in sft_rows]
        ).push_to_hub(sft_repo, split="train", token=token, private=private)
        print(f"Uploaded {sft_repo} (private={private}, {len(sft_rows)} rows)")


if __name__ == "__main__":
    main()
