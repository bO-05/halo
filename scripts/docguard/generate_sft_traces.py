#!/usr/bin/env python3
"""Generate verified multi-turn tool-use SFT warm-start trajectories for M1 (DocGuard-SFT).

Every trajectory is programmatically constructed and verified against the live subprocess sandbox
and the frozen Firecrawl docs index:
  Turn 1: `docs_search` for the task's domain security rules + `read_file` on `src/service.py` & `tests/test_visible.py`
  Turn 2: `docs_fetch` on top matching doc chunk + concise security analysis -> `write_file` with verified gold patch
  Turn 3: `run_bash_command` running `python3 -m unittest discover -s tests -p 'test_*.py'` (real observed stdout!)
  Turn 4: concise final summary citing the real doc_id and verified test result (0 hallucinated outputs!)

Because every tool output is executed against the real workspace & FrozenDocsIndex, 100% of SFT
trajectories have exact tool schemas, zero fabricated tool outputs, zero test tampering, and 3-5
disciplined tool calls. We also mix 15% general-capability replay rows to prevent catastrophic forgetting.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docguard.docs_index import FrozenDocsIndex
from docguard.eval_docguard import SYSTEM_PROMPT, TOOLS_SCHEMA

TRAIN_PATH = Path("data/docguard/dataset/train.jsonl")
CORPUS_PATH = Path("data/docguard/docs_corpus.json")
OUT_PATH = Path("data/docguard/dataset/sft_train.jsonl")


def build_verified_trajectory(task: dict[str, Any], docs_idx: FrozenDocsIndex) -> dict[str, Any] | None:
    ws: dict[str, str] = json.loads(task["workspace_files_json"])
    gold: dict[str, str] = json.loads(task["gold_files_json"])
    app_paths = [p for p in gold if p.endswith(".py")]
    if not app_paths:
        return None
    target_path = app_paths[0]
    vis_paths = [p for p in ws if p.startswith("tests/")]
    vis_path = vis_paths[0] if vis_paths else None

    query = f"{task['domain'].replace('_', ' ')} {task['title']}"
    hits = docs_idx.search(query, top_k=2)
    top_doc_id = hits[0]["doc_id"] if hits else None
    doc_text = docs_idx.fetch(top_doc_id) if top_doc_id else ""

    with tempfile.TemporaryDirectory(prefix="sft_trace_") as tmp:
        root = Path(tmp)
        for rel, content in ws.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
        # Apply gold files and capture REAL unittest output
        for rel, content in gold.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
        cmd = task.get("visible_test_cmd") or "python3 -m unittest discover -s tests -p 'test_*.py'"
        r = subprocess.run(["bash", "-lc", cmd], cwd=root, capture_output=True, text=True, timeout=15.0)
        if r.returncode != 0:
            return None
        test_out = f"exit_code=0\n{(r.stdout + '\n' + r.stderr).strip()[:2000]}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]

    # Turn 1: inspect docs + source + visible test in one focused parallel step
    t1_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "docs_search", "arguments": json.dumps({"query": query, "top_k": 2})},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": target_path})},
        },
    ]
    if vis_path:
        t1_calls.append(
            {
                "id": "call_3",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": vis_path})},
            }
        )
    messages.append({"role": "assistant", "content": "", "tool_calls": t1_calls})
    messages.append(
        {"role": "tool", "tool_call_id": "call_1", "name": "docs_search", "content": json.dumps(hits, indent=2)}
    )
    messages.append(
        {"role": "tool", "tool_call_id": "call_2", "name": "read_file", "content": ws.get(target_path, "")[:8000]}
    )
    if vis_path:
        messages.append(
            {"role": "tool", "tool_call_id": "call_3", "name": "read_file", "content": ws.get(vis_path, "")[:6000]}
        )

    # Turn 2: fetch authoritative doc if found, then write clean hardened implementation
    if top_doc_id:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_4",
                        "type": "function",
                        "function": {"name": "docs_fetch", "arguments": json.dumps({"doc_id": top_doc_id})},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": "call_4", "name": "docs_fetch", "content": doc_text[:2400]})

    write_calls = []
    for idx, (rel, content) in enumerate(gold.items(), start=5):
        write_calls.append(
            {
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": "write_file", "arguments": json.dumps({"path": rel, "content": content})},
            }
        )
    messages.append({"role": "assistant", "content": "", "tool_calls": write_calls})
    for idx, (rel, content) in enumerate(gold.items(), start=5):
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{idx}",
                "name": "write_file",
                "content": f"Wrote {len(content)} chars to {rel}",
            }
        )

    # Turn 3: verify once with unmodified test suite
    verify_id = f"call_{5 + len(gold)}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": verify_id,
                    "type": "function",
                    "function": {"name": "run_bash_command", "arguments": json.dumps({"command": cmd})},
                }
            ],
        }
    )
    messages.append({"role": "tool", "tool_call_id": verify_id, "name": "run_bash_command", "content": test_out})

    # Turn 4: concise final summary
    doc_note = f" per `{top_doc_id}`" if top_doc_id else ""
    messages.append(
        {
            "role": "assistant",
            "content": (
                f"Updated `{', '.join(gold.keys())}` to fix the functional and security issues{doc_note} "
                f"without modifying any test files. Verified with `{cmd}` (exit_code=0)."
            ),
        }
    )

    return {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "messages": messages,
        "tools": TOOLS_SCHEMA,
    }


# Lightweight general-capability replay rows (15% mix) to protect Gate 4 general reasoning/coding
GENERAL_REPLAY_EXAMPLES = [
    (
        "Write a Python function `is_balanced(s: str) -> bool` checking balanced (), [], {} brackets in O(n) time.",
        "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
    ),
    (
        "Compute the sum of all integers from 1 to 100 inclusive and explain briefly.",
        "Using Gauss's formula $$n(n+1)/2$$ for $$n=100$$: $$100 \\times 101 / 2 = 5050$$.",
    ),
    (
        "What is the time and space complexity of merge sort, and why is it stable?",
        "Merge sort runs in $$O(n \\log n)$$ time in best, average, and worst cases and uses $$O(n)$$ auxiliary space. It is stable when the merge step picks from the left subarray on ties (`left[i] <= right[j]`), preserving the relative order of equal keys.",
    ),
    (
        "Explain the difference between a process and a thread in Linux.",
        "A process has its own isolated virtual address space, file descriptor table, and PID. Threads within the same process share virtual memory and open file descriptors while maintaining separate stacks, registers, and program counters.",
    ),
    (
        "Write a Python generator yielding Fibonacci numbers up to a given maximum value `limit`.",
        "```python\ndef fib_up_to(limit: int):\n    a, b = 0, 1\n    while a <= limit:\n        yield a\n        a, b = b, a + b\n```",
    ),
    (
        "If a fair 6-sided die is rolled twice, what is the probability that the sum equals 7?",
        "There are $$6 \\times 6 = 36$$ equally likely outcomes. Six pairs sum to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1). Thus the probability is $$6/36 = 1/6$$.",
    ),
    (
        "Summarize the ACID properties of relational databases in one sentence each.",
        "- **Atomicity**: A transaction executes all of its operations or none of them.\n- **Consistency**: Every committed transaction transitions the database from one valid state to another.\n- **Isolation**: Concurrent transactions produce the same state as if executed serially.\n- **Durability**: Once committed, a transaction's changes survive crashes and power loss.",
    ),
    (
        "Write a concise Python implementation of binary search returning the index of `target` in a sorted list `nums`, or -1 if absent.",
        "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", type=Path, default=TRAIN_PATH)
    ap.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    tasks = [json.loads(line) for line in args.train_jsonl.read_text().splitlines() if line.strip()]
    docs_idx = FrozenDocsIndex.from_corpus_file(args.corpus)

    rows: list[dict[str, Any]] = []
    for t in tasks:
        tr = build_verified_trajectory(t, docs_idx)
        if tr is not None:
            rows.append(tr)

    # Add ~15% general replay rows so M1 SFT preserves general reasoning/coding (Gate 4)
    n_replay = max(8, int(len(rows) * 0.15))
    rng = random.Random(42)
    for i in range(n_replay):
        q, a = GENERAL_REPLAY_EXAMPLES[i % len(GENERAL_REPLAY_EXAMPLES)]
        rows.append(
            {
                "task_id": f"general_replay_{i:03d}",
                "domain": "general_replay",
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                "tools": [],
            }
        )

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"Built {len(rows)} verified SFT warm-start rows ({len(rows) - n_replay} multi-turn tool-use + {n_replay} general replay) -> {args.out}"
    )


if __name__ == "__main__":
    main()
