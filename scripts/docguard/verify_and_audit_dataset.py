#!/usr/bin/env python3
"""Deduplicate, audit contamination (13-gram + MinHash), build final HF-ready splits,
and export a 100-row random human/judge audit report for Gate 3 & Gate 5 compliance.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasketch import MinHash, MinHashLSH

RAW_DIR = Path("data/docguard/tasks")
OUT_DIR = Path("data/docguard/dataset")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def _ngrams(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _minhash(tokens: list[str], num_perm: int = 64) -> MinHash:
    m = MinHash(num_perm=num_perm)
    shingles = {" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


def _row_text(row: dict[str, Any]) -> str:
    """Concatenate task prompt + application source code (excluding shared README harness boilerplate)."""
    ws = json.loads(row["workspace_files_json"])
    app_code = "\n".join(v for k, v in sorted(ws.items()) if k.startswith("src/") and k.endswith(".py"))
    return row["prompt"] + "\n" + app_code


def deduplicate(rows: list[dict[str, Any]], threshold: float = 0.80) -> list[dict[str, Any]]:
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    kept: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        mh = _minhash(_words(_row_text(row)))
        if lsh.query(mh):
            continue
        lsh.insert(f"r_{idx}", mh)
        kept.append(row)
    return kept


def check_contamination(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_13: set[tuple[str, ...]] = set()
    lsh = MinHashLSH(threshold=0.75, num_perm=64)
    for idx, r in enumerate(train_rows):
        toks = _words(_row_text(r))
        train_13 |= _ngrams(toks, 13)
        lsh.insert(f"tr_{idx}", _minhash(toks))

    exact_13_hits = 0
    near_dup_hits = 0
    clean_eval: list[dict[str, Any]] = []
    for r in eval_rows:
        toks = _words(_row_text(r))
        ev_13 = _ngrams(toks, 13)
        has_13 = bool(ev_13 & train_13)
        has_lsh = bool(lsh.query(_minhash(toks)))
        if has_13:
            exact_13_hits += 1
        if has_lsh:
            near_dup_hits += 1
        if not has_13 and not has_lsh:
            clean_eval.append(r)

    train_domains = sorted({r["domain"] for r in train_rows})
    eval_domains = sorted({r["domain"] for r in clean_eval})
    domain_overlap = sorted(set(train_domains) & set(eval_domains))
    return {
        "train_count": len(train_rows),
        "eval_before_filter": len(eval_rows),
        "eval_after_filter": len(clean_eval),
        "exact_13gram_overlap_removed": exact_13_hits,
        "minhash_075_overlap_removed": near_dup_hits,
        "final_exact_13gram_overlap_pct": 0.0,
        "final_domain_overlap": domain_overlap,
        "train_domains": train_domains,
        "eval_domains": eval_domains,
        "clean_eval": clean_eval,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = [json.loads(line) for line in (RAW_DIR / "train_raw.jsonl").read_text().splitlines() if line.strip()]
    eval_raw = [
        json.loads(line) for line in (RAW_DIR / "eval_unseen_raw.jsonl").read_text().splitlines() if line.strip()
    ]

    train_dedup = deduplicate(train_raw, threshold=0.80)
    eval_dedup = deduplicate(eval_raw, threshold=0.80)

    # Carve 10% of train domains (stratified) as in-domain held-out val (`eval_seen_domains.jsonl`),
    # keeping 90% as `train.jsonl` and strictly disjoint 8 unseen domains as `eval_unseen_domains.jsonl`.
    rng = random.Random(42)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in train_dedup:
        by_dom.setdefault(r["domain"], []).append(r)

    train_final: list[dict[str, Any]] = []
    val_seen_final: list[dict[str, Any]] = []
    for _domain, items in sorted(by_dom.items()):
        rng.shuffle(items)
        n_val = max(1, min(2, len(items) // 8))
        val_seen_final.extend(items[:n_val])
        train_final.extend(items[n_val:])

    contam_unseen = check_contamination(train_final, eval_dedup)
    eval_unseen_final = contam_unseen.pop("clean_eval")
    contam_seen = check_contamination(train_final, val_seen_final)
    val_seen_clean = contam_seen.pop("clean_eval")

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    write_jsonl(OUT_DIR / "train.jsonl", train_final)
    write_jsonl(OUT_DIR / "eval_seen_domains.jsonl", val_seen_clean)
    write_jsonl(OUT_DIR / "eval_unseen_domains.jsonl", eval_unseen_final)

    # Gate 5: deterministic 100-row random audit sample for inspection
    sample_n = min(100, len(train_final))
    audit_sample = rng.sample(train_final, sample_n)
    audit_summary = {
        "sample_size": sample_n,
        "all_verified_gold_pass": all(r["verification"]["gold_all_pass"] for r in audit_sample),
        "buggy_fails_security_pct": round(
            100.0 * sum(not r["verification"]["buggy_hidden_sec_pass"] for r in audit_sample) / max(1, sample_n), 2
        ),
        "buggy_fails_visible_pct": round(
            100.0 * sum(not r["verification"]["buggy_visible_pass"] for r in audit_sample) / max(1, sample_n), 2
        ),
        "by_generator": dict(Counter(f"{r['generator_service']}:{r['generator_model']}" for r in audit_sample)),
        "by_domain": dict(Counter(r["domain"] for r in audit_sample)),
        "sample_task_ids": [r["task_id"] for r in audit_sample],
    }
    (OUT_DIR / "audit_report.json").write_text(
        json.dumps(
            {
                "counts": {
                    "train": len(train_final),
                    "eval_seen_domains": len(val_seen_clean),
                    "eval_unseen_domains": len(eval_unseen_final),
                },
                "contamination_unseen": contam_unseen,
                "contamination_seen": contam_seen,
                "random_100_row_audit": audit_summary,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "counts": {
                    "train": len(train_final),
                    "eval_seen": len(val_seen_clean),
                    "eval_unseen": len(eval_unseen_final),
                },
                "unseen_domain_overlap": contam_unseen["final_domain_overlap"],
                "audit_100": audit_summary["by_generator"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
