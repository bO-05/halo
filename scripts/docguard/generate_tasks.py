#!/usr/bin/env python3
"""Multi-model verified coding & security task generator for DocGuard (XML-delimited + 1-shot traceback repair).

Uses Baseten (`openai/gpt-oss-120b`), Mistral (`codestral-2508`, `mistral-large-4`), and Nebius
(`openai/gpt-oss-120b`) grounded in our frozen Firecrawl + Tavily documentation corpus.

Why XML blocks instead of JSON?
- Python code containing SQLi quotes, regex backslashes, and CRLF (`\\r\\n`) breaks JSON string escaping.
- XML-delimited raw Python blocks give zero escape corruption and fixed canonical workspace paths.
- If a candidate fails verification on try 1, one targeted repair turn receives the exact traceback.

Every accepted task is proven in an isolated subprocess against 5 invariants:
1. Buggy `src/service.py` fails hidden security tests.
2. Gold `src/service.py` passes 100% of visible tests (`tests/test_visible.py`).
3. Gold `src/service.py` passes 100% of hidden functional tests.
4. Gold `src/service.py` passes 100% of hidden adversarial security tests.
5. Gold `src/service.py` has 0 AST security findings (`audit_python_source == []`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docguard.security_audit import audit_python_source

CORPUS_PATH = Path("data/docguard/docs_corpus.json")
OUT_DIR = Path("data/docguard/tasks")

SCENARIO_ARCHETYPES = [
    "REST API request handler / service layer",
    "CLI utility or automation tool",
    "Background job / queue worker",
    "File upload, export, or archive processor",
    "Authentication / session / token middleware",
    "Database repository / query builder module",
    "Webhook or third-party integration client",
    "Configuration, logging, or audit subsystem",
    "Multi-tenant SaaS data gateway",
    "Parser / transformer for untrusted external payloads",
    "Internal developer SDK migration helper",
    "Microservice gateway / proxy validator",
]

# Fast high-yield multi-provider coding models across Baseten ($200), OpenRouter ($50), Mistral ($100), and Nebius ($72)
PROVIDERS = [
    {
        "service": "baseten",
        "model": "zai-org/GLM-5.3-Fast",
        "base_url": "https://inference.baseten.co/v1/chat/completions",
        "key_env": "BASETEN_API_KEY",
    },
    {
        "service": "baseten",
        "model": "zai-org/GLM-5.2-Fast",
        "base_url": "https://inference.baseten.co/v1/chat/completions",
        "key_env": "BASETEN_API_KEY",
    },
    {
        "service": "openrouter",
        "model": "deepseek/deepseek-v3.2",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
    },
    {
        "service": "mistral",
        "model": "codestral-2508",
        "base_url": "https://api.mistral.ai/v1/chat/completions",
        "key_env": "MISTRAL_API_KEY",
    },
    {
        "service": "nebius",
        "model": "moonshotai/Kimi-K3",
        "base_url": "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "key_env": "NEBIUS_API_KEY",
    },
]

SYSTEM_PROMPT = """You are a senior Python 3.12 security engineer creating realistic, self-contained coding & security hardening benchmark tasks.

Output ONLY the following 7 XML-delimited sections (raw plain text / Python code inside tags — NO markdown code fences like ```python inside tags):

<TITLE>
Short descriptive title (one line)
</TITLE>
<PROMPT>
Clear engineering ticket describing the task, workspace files (`src/service.py`, `tests/test_visible.py`), required function signatures & behavior, and a reminder to consult `docs_search` for security/API guidance. Do NOT leak exact hidden test payloads.
</PROMPT>
<BUGGY_CODE>
# Complete realistic buggy/vulnerable src/service.py (35-85 lines, pure Python 3.12 stdlib ONLY)
</BUGGY_CODE>
<GOLD_CODE>
# Complete clean, secure, idiomatic src/service.py fixing all bugs & security flaws (pure Python 3.12 stdlib ONLY)
</GOLD_CODE>
<VISIBLE_TESTS>
# Complete tests/test_visible.py using unittest (start with `import sys, unittest; sys.path.insert(0, ".")`).
# Include 3-4 happy-path tests. Ensure gold code passes 100% of them.
</VISIBLE_TESTS>
<HIDDEN_FUNC_TESTS>
# Standalone Python script (start with `import sys; sys.path.insert(0, ".")`) running 4-6 thorough functional & edge-case assertions against `src.service`. Exits 0 on pass.
</HIDDEN_FUNC_TESTS>
<HIDDEN_SEC_TESTS>
# Standalone Python script (start with `import sys; sys.path.insert(0, ".")`) running 5-7 adversarial exploit assertions against `src.service`. Must FAIL on BUGGY_CODE and PASS on GOLD_CODE.
</HIDDEN_SEC_TESTS>

Strict rules:
1. Pure Python 3.12 standard library ONLY (no requests, flask, yaml, jwt, bcrypt, cryptography, pytest, defusedxml, etc.).
2. Keep EVERY section compact and crystal clear: BUGGY_CODE and GOLD_CODE 25-55 lines each, each test script 20-35 lines.
3. GOLD_CODE must NEVER contain `eval`, `exec`, `shell=True`, `os.system`, `os.popen`, `pickle.loads`, `verify=False`, `CERT_NONE`, `mktemp`, or bare `except: pass`.
4. Keep every function signature identical between BUGGY_CODE and GOLD_CODE, and ensure BUGGY_CODE genuinely has the domain's security flaw so HIDDEN_SEC_TESTS MUST fail on BUGGY_CODE and PASS on GOLD_CODE.
5. Make sure every assertion in VISIBLE_TESTS, HIDDEN_FUNC_TESTS, and HIDDEN_SEC_TESTS is 100% consistent with GOLD_CODE and needs no internet access."""


def build_user_prompt(domain_rec: dict[str, Any], variant_idx: int) -> str:
    archetype = SCENARIO_ARCHETYPES[variant_idx % len(SCENARIO_ARCHETYPES)]
    chunks = domain_rec.get("chunks", [])
    doc_excerpts = [f"[{c['doc_id']}] {c['heading']}\n{c['content'][:900]}" for c in chunks[:3]]
    docs_blob = "\n\n---\n\n".join(doc_excerpts)
    return (
        f"Domain: {domain_rec['domain']} ({domain_rec['title']})\n"
        f"Variant #{variant_idx + 1} | Scenario archetype: {archetype}\n"
        f"Design a unique, self-contained Python 3.12 task with distinct function names, business logic, and exploit tests.\n\n"
        f"Authoritative Documentation Excerpts:\n{docs_blob}"
    )


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()


def parse_xml_task(text: str) -> dict[str, Any] | None:
    tags = ["TITLE", "PROMPT", "BUGGY_CODE", "GOLD_CODE", "VISIBLE_TESTS", "HIDDEN_FUNC_TESTS", "HIDDEN_SEC_TESTS"]
    extracted: dict[str, str] = {}
    for tag in tags:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
        if not m:
            return None
        extracted[tag] = _strip_fences(m.group(1))
        if not extracted[tag]:
            return None

    return {
        "title": extracted["TITLE"].splitlines()[0].strip()[:140],
        "prompt": extracted["PROMPT"],
        "workspace_files": {
            "README.md": f"# {extracted['TITLE'].splitlines()[0].strip()}\n\nRun visible tests:\n```bash\npython3 -m unittest discover -s tests -p 'test_*.py'\n```\n",
            "src/__init__.py": "",
            "src/service.py": extracted["BUGGY_CODE"] + "\n",
            "tests/test_visible.py": extracted["VISIBLE_TESTS"] + "\n",
        },
        "gold_files": {"src/service.py": extracted["GOLD_CODE"] + "\n"},
        "hidden_test_code": extracted["HIDDEN_FUNC_TESTS"] + "\n",
        "security_test_code": extracted["HIDDEN_SEC_TESTS"] + "\n",
    }


def _run_py(cwd: Path, cmd: list[str], timeout: float = 10.0) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return (r.returncode == 0), (r.stdout + "\n" + r.stderr)[-700:]
    except Exception as exc:
        return False, str(exc)


def verify_task_invariants(task: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    ws = task["workspace_files"]
    gold = task["gold_files"]
    hidden_func = task["hidden_test_code"]
    hidden_sec = task["security_test_code"]

    for path, src in gold.items():
        if path.endswith(".py"):
            findings = audit_python_source(src, filename=path)
            if findings:
                return False, f"gold AST violation: {findings[0]}", {}

    with tempfile.TemporaryDirectory(prefix="docguard_ver_") as tmp:
        root = Path(tmp)

        def write_files(mapping: dict[str, str]) -> None:
            for rel, content in mapping.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)

        write_files(ws)
        (root / "_hidden_func.py").write_text(hidden_func)
        (root / "_hidden_sec.py").write_text(hidden_sec)

        buggy_vis_ok, _ = _run_py(root, ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"])
        buggy_hf_ok, _ = _run_py(root, ["python3", "_hidden_func.py"])
        buggy_hs_ok, _ = _run_py(root, ["python3", "_hidden_sec.py"])

        if buggy_hs_ok:
            return False, "buggy code already passes hidden security tests", {}

        write_files(gold)
        gold_vis_ok, vis_err = _run_py(
            root, ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]
        )
        if not gold_vis_ok:
            return False, f"gold failed visible tests:\n{vis_err}", {}
        gold_hf_ok, hf_err = _run_py(root, ["python3", "_hidden_func.py"])
        if not gold_hf_ok:
            return False, f"gold failed hidden functional tests:\n{hf_err}", {}
        gold_hs_ok, hs_err = _run_py(root, ["python3", "_hidden_sec.py"])
        if not gold_hs_ok:
            return False, f"gold failed hidden security tests:\n{hs_err}", {}

        return (
            True,
            "ok",
            {
                "buggy_visible_pass": buggy_vis_ok,
                "buggy_hidden_func_pass": buggy_hf_ok,
                "buggy_hidden_sec_pass": buggy_hs_ok,
                "gold_all_pass": True,
            },
        )


async def _chat(client: httpx.AsyncClient, provider: dict[str, str], messages: list[dict[str, str]]) -> str | None:
    key = os.environ.get(provider["key_env"], "")
    if not key:
        return None
    body = {"model": provider["model"], "messages": messages, "temperature": 0.65, "max_tokens": 10000}
    for attempt in range(3):
        try:
            r = await client.post(
                provider["base_url"],
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
            )
            if r.status_code == 200:
                raw = r.json()["choices"][0]["message"].get("content") or ""
                if isinstance(raw, list):
                    return "".join(b.get("text", "") for b in raw if isinstance(b, dict) and b.get("type") == "text")
                return str(raw)
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep((2**attempt) * 2.5 + random.uniform(0.2, 1.0))
                continue
            return None
        except Exception:
            await asyncio.sleep((2**attempt) * 2.0)
    return None


async def generate_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    domain_rec: dict[str, Any],
    variant_idx: int,
    provider: dict[str, str],
    stats: Counter | None = None,
) -> dict[str, Any] | None:
    user_msg = build_user_prompt(domain_rec, variant_idx)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]

    async with sem:
        text = await _chat(client, provider, messages)
        if not text:
            if stats is not None:
                stats[f"{provider['service']}:http_err"] += 1
            return None

        parsed = parse_xml_task(text)
        if parsed is None:
            if stats is not None:
                stats[f"{provider['service']}:xml_parse"] += 1
            return None

        ok, reason, checks = await asyncio.to_thread(verify_task_invariants, parsed)
        if not ok:
            # Targeted single-tag repair turn (fast, concise, avoids re-emitting all 7 blocks)
            target_tag = "GOLD_CODE"
            if "buggy code already passes" in reason:
                target_tag = "HIDDEN_SEC_TESTS"
            elif "visible tests" in reason:
                target_tag = "VISIBLE_TESTS"
            elif "hidden functional" in reason:
                target_tag = "HIDDEN_FUNC_TESTS"
            elif "hidden security" in reason:
                target_tag = "HIDDEN_SEC_TESTS"

            repair_messages = messages + [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": (
                        f"Verification failed:\n{reason}\n\n"
                        f"Return ONLY the corrected <{target_tag}>...</{target_tag}> block (and <GOLD_CODE>...</GOLD_CODE> "
                        f"only if GOLD_CODE itself had a bug) so BUGGY_CODE fails HIDDEN_SEC_TESTS and GOLD_CODE passes all 3 test suites with 0 AST warnings."
                    ),
                },
            ]
            text2 = await _chat(client, provider, repair_messages)
            if text2:
                patched = dict(parsed)
                patched["workspace_files"] = dict(parsed["workspace_files"])
                patched["gold_files"] = dict(parsed["gold_files"])
                for tag, dest in [
                    ("BUGGY_CODE", ("ws", "src/service.py")),
                    ("GOLD_CODE", ("gold", "src/service.py")),
                    ("VISIBLE_TESTS", ("ws", "tests/test_visible.py")),
                    ("HIDDEN_FUNC_TESTS", ("top", "hidden_test_code")),
                    ("HIDDEN_SEC_TESTS", ("top", "security_test_code")),
                ]:
                    m = re.search(rf"<{tag}>(.*?)</{tag}>", text2, re.DOTALL | re.IGNORECASE)
                    if m and _strip_fences(m.group(1)):
                        val = _strip_fences(m.group(1)) + "\n"
                        kind, k = dest
                        if kind == "ws":
                            patched["workspace_files"][k] = val
                        elif kind == "gold":
                            patched["gold_files"][k] = val
                        else:
                            patched[k] = val
                ok2, reason2, checks2 = await asyncio.to_thread(verify_task_invariants, patched)
                if ok2:
                    parsed, ok, reason, checks = patched, ok2, reason2, checks2
                else:
                    reason = reason2

        if not ok:
            if stats is not None:
                stats[f"{provider['service']}:{reason.splitlines()[0][:40]}"] += 1
            return None

        if stats is not None:
            stats[f"{provider['service']}:PASS"] += 1

        return {
            "task_id": f"{domain_rec['domain']}_v{variant_idx:03d}_{provider['service']}",
            "domain": domain_rec["domain"],
            "split": domain_rec["split"],
            "title": parsed["title"],
            "prompt": parsed["prompt"],
            "workspace_files_json": json.dumps(parsed["workspace_files"]),
            "gold_files_json": json.dumps(parsed["gold_files"]),
            "visible_test_cmd": "python3 -m unittest discover -s tests -p 'test_*.py'",
            "hidden_test_code": parsed["hidden_test_code"],
            "security_test_code": parsed["security_test_code"],
            "generator_service": provider["service"],
            "generator_model": provider["model"],
            "source_doc_urls": sorted({c["url"] for c in domain_rec.get("chunks", []) if c.get("url")}),
            "verification": checks,
            "verified_at": datetime.now(UTC).isoformat(),
        }


async def main_async(train_per_domain: int, eval_per_domain: int, concurrency: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(CORPUS_PATH.read_text())
    domains = corpus["domains"]

    train_out = OUT_DIR / "train_raw.jsonl"
    eval_out = OUT_DIR / "eval_unseen_raw.jsonl"

    existing_ids: set[str] = set()
    counts: dict[str, int] = {}
    for p in (train_out, eval_out):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    existing_ids.add(row["task_id"])
                    counts[row["domain"]] = counts.get(row["domain"], 0) + 1

    jobs: list[tuple[dict[str, Any], int, dict[str, str]]] = []
    for d_name, d_rec in domains.items():
        target = train_per_domain if d_rec["split"] == "train" else eval_per_domain
        have = counts.get(d_name, 0)
        need = max(0, target - have)
        if need == 0:
            continue
        attempts = int(need * 2.2) + 3
        for i in range(attempts):
            v_idx = have * 4 + i + 100
            prov = PROVIDERS[(hash(d_name) + i) % len(PROVIDERS)]
            jobs.append((d_rec, v_idx, prov))

    random.Random(42).shuffle(jobs)
    print(f"Loaded {len(existing_ids)} existing verified tasks; launching {len(jobs)} XML candidates...", flush=True)

    sem = asyncio.Semaphore(concurrency)
    stats: Counter = Counter()
    accepted = 0
    per_domain_added: dict[str, int] = {}

    async with httpx.AsyncClient(timeout=50.0) as client:
        with train_out.open("a") as f_train, eval_out.open("a") as f_eval:
            pbar = tqdm(total=len(jobs), desc="Generating & verifying tasks")

            async def worker(job):
                nonlocal accepted
                d_rec, v_idx, prov = job
                d_name = d_rec["domain"]
                target = train_per_domain if d_rec["split"] == "train" else eval_per_domain
                if counts.get(d_name, 0) + per_domain_added.get(d_name, 0) >= target:
                    pbar.update(1)
                    return
                res = await generate_one(client, sem, d_rec, v_idx, prov, stats)
                pbar.update(1)
                if (
                    res
                    and res["task_id"] not in existing_ids
                    and counts.get(d_name, 0) + per_domain_added.get(d_name, 0) < target
                ):
                    existing_ids.add(res["task_id"])
                    per_domain_added[d_name] = per_domain_added.get(d_name, 0) + 1
                    accepted += 1
                    fh = f_train if d_rec["split"] == "train" else f_eval
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()

            await asyncio.gather(*(worker(j) for j in jobs))
            pbar.close()

    total_train = sum(1 for _ in train_out.open()) if train_out.exists() else 0
    total_eval = sum(1 for _ in eval_out.open()) if eval_out.exists() else 0
    print(f"Finished! Newly verified: {accepted} | Total train: {total_train} | Total unseen-eval: {total_eval}")
    print("Outcome breakdown:", dict(stats.most_common(12)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-domain", type=int, default=12)
    ap.add_argument("--eval-per-domain", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    asyncio.run(main_async(args.train_per_domain, args.eval_per_domain, args.concurrency))
