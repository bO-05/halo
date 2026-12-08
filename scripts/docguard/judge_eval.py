#!/usr/bin/env python3
"""One-command DocGuard eval for the judges: scores the base model and our LoRA adapter, 3 seeds, no private keys.

What it does, from a clean checkout of this branch:
1. Serves `google/gemma-4-26B-A4B-it` with a local vLLM server (the public Halo vLLM image has `vllm`), and
   attaches the public LoRA adapter `giladam01/docguard-gemma4-26b-m3-det` as a second served model in the same
   server. Or it uses an OpenAI-compatible endpoint you already run (`--endpoint`).
2. Runs `docguard/eval_docguard.py` for each model on the eval splits in `data/docguard/dataset/` (in this repo),
   with seeds 42, 43 and 44 and temperature 0.6: the same protocol as our reported results.
3. Writes one JSON per model and split under `--out-dir`, and prints a small table.

No Modal, no Baseten, no API key. Every episode runs in a temporary local folder on this machine, and the hidden
tests are graded there with local Python. The only downloads are the public base model and the public adapter.

Usage (from the repo root):
    python3 scripts/docguard/judge_eval.py                      # base + adapter, 3 splits, seeds 42 43 44
    python3 scripts/docguard/judge_eval.py --models base        # base model only
    python3 scripts/docguard/judge_eval.py --dry-run            # print the commands, start nothing
    python3 scripts/docguard/judge_eval.py --endpoint http://127.0.0.1:8000/v1/chat/completions \
        --base-served-name google/gemma-4-26B-A4B-it --adapter-served-name docguard-m3-det
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

BASE_MODEL = "google/gemma-4-26B-A4B-it"
ADAPTER = "giladam01/docguard-gemma4-26b-m3-det"
ADAPTER_SERVED_NAME = "docguard-m3-det"

SPLITS = {
    "eval_unseen": "eval_unseen_domains.jsonl",
    "fresh_eval": "fresh_eval.jsonl",
    "eval_seen": "eval_seen_domains.jsonl",
}
DATA_DIR = REPO_ROOT / "data" / "docguard" / "dataset"
DOCS_CORPUS = REPO_ROOT / "data" / "docguard" / "docs_corpus.json"
EVAL_SCRIPT = REPO_ROOT / "docguard" / "eval_docguard.py"

# Same vLLM flags as scripts/docguard/run_modal_eval.py, which produced the reported numbers.
VLLM_GEMMA4_FLAGS = [
    "--moe-backend",
    "triton",
    "--tool-call-parser",
    "gemma4",
    "--reasoning-parser",
    "gemma4",
    "--max-model-len",
    "32768",
    "--limit-mm-per-prompt",
    '{"image": 0, "video": 0}',
]


def log(msg: str) -> None:
    print(f"[judge_eval] {msg}", flush=True)


def is_local_path(ref: str) -> bool:
    return Path(ref).expanduser().exists()


def resolve_adapter(ref: str, cache_dir: Path) -> str:
    """Return a local folder with the LoRA adapter. Downloads a public Hub repo without any token."""
    if is_local_path(ref):
        return str(Path(ref).expanduser().resolve())
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415 -- optional until an adapter is downloaded
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "huggingface_hub is not installed and the adapter is a Hub id. Install it, or pass a local folder "
            "with --adapter."
        ) from exc
    target = cache_dir / ref.replace("/", "__")
    log(f"downloading public adapter {ref} -> {target}")
    snapshot_download(
        repo_id=ref,
        local_dir=str(target),
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "*.json", "*.jinja"],
    )
    return str(target)


def vllm_command(base_model: str, adapter_dir: str | None, port: int, extra: list[str]) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        base_model,
        "--port",
        str(port),
        "--dtype",
        "auto",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
    ]
    if adapter_dir:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{ADAPTER_SERVED_NAME}={adapter_dir}"]
    cmd += VLLM_GEMMA4_FLAGS
    cmd += extra
    return cmd


def wait_healthy(proc: subprocess.Popen, port: int, timeout_s: float) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited early with code {proc.returncode}; see the vLLM log")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:  # noqa: S310 -- local health check
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(3)
    raise SystemExit(f"vLLM did not become healthy within {timeout_s:.0f}s")


def eval_command(
    label: str,
    endpoint: str,
    served_name: str,
    split: str,
    seeds: list[int],
    temperature: float,
    concurrency: int,
    limit: int,
    out: Path,
) -> list[str]:
    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        "--label",
        label,
        "--endpoint",
        endpoint,
        "--model",
        served_name,
        "--api-key-env",
        "DOCGUARD_EVAL_API_KEY",
        "--dataset",
        str(DATA_DIR / SPLITS[split]),
        "--docs-corpus",
        str(DOCS_CORPUS),
        "--seeds",
        *[str(s) for s in seeds],
        "--temperature",
        str(temperature),
        "--concurrency",
        str(concurrency),
        "--out",
        str(out),
    ]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    return cmd


def shell_join(cmd: list[str]) -> str:
    import shlex  # noqa: PLC0415 -- only for printing

    return shlex.join(cmd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", choices=["both", "base", "adapter"], default="both")
    ap.add_argument("--base-model", default=BASE_MODEL, help="Hub id or local folder of the base model")
    ap.add_argument("--adapter", default=ADAPTER, help="Hub id or local folder of the LoRA adapter")
    ap.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks of each split (smoke test)")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "judge_eval")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--server-timeout", type=float, default=1800.0, help="seconds to wait for vLLM to be healthy")
    ap.add_argument(
        "--endpoint",
        default="",
        help="use this OpenAI-compatible /v1/chat/completions URL instead of starting vLLM",
    )
    ap.add_argument("--base-served-name", default="", help="model name of the base model on --endpoint")
    ap.add_argument("--adapter-served-name", default="", help="model name of the adapter on --endpoint")
    ap.add_argument("--vllm-extra", nargs=argparse.REMAINDER, default=[], help="extra flags passed to vllm serve")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and checks, run nothing")
    return ap.parse_args(argv)


def check_inputs(args: argparse.Namespace) -> list[str]:
    problems = []
    for split in args.splits:
        p = DATA_DIR / SPLITS[split]
        if not p.exists():
            problems.append(f"missing eval data: {p}")
    if not DOCS_CORPUS.exists():
        problems.append(f"missing docs corpus: {DOCS_CORPUS}")
    if not EVAL_SCRIPT.exists():
        problems.append(f"missing eval script: {EVAL_SCRIPT}")
    if not args.endpoint and shutil.which("vllm") is None:
        problems.append("`vllm` is not on PATH: run inside the public Halo vLLM image, or pass --endpoint")
    return problems


def split_warnings(problems: list[str]) -> tuple[list[str], list[str]]:
    """A missing `vllm` only matters when this script has to start the server itself."""
    warnings = [p for p in problems if p.startswith("`vllm`")]
    errors = [p for p in problems if not p.startswith("`vllm`")]
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = ["base", "adapter"] if args.models == "both" else [args.models]
    errors, warnings = split_warnings(check_inputs(args))

    served = {
        "base": args.base_served_name or args.base_model,
        "adapter": args.adapter_served_name or ADAPTER_SERVED_NAME,
    }
    endpoint = args.endpoint or f"http://127.0.0.1:{args.port}/v1/chat/completions"

    plan: list[tuple[str, str, list[str], Path]] = []
    for m in models:
        for split in args.splits:
            out = args.out_dir / m / f"{split}.json"
            label = f"{'M0-base' if m == 'base' else 'M3-det-adapter'}-{split}"
            plan.append(
                (
                    m,
                    split,
                    eval_command(
                        label,
                        endpoint,
                        served[m],
                        split,
                        args.seeds,
                        args.temperature,
                        args.concurrency,
                        args.limit,
                        out,
                    ),
                    out,
                )
            )

    if args.dry_run:
        log("dry run: nothing is started")
        if not args.endpoint:
            adapter_dir = "<local adapter folder>" if "adapter" in models else None
            log("would start: " + shell_join(vllm_command(args.base_model, adapter_dir, args.port, args.vllm_extra)))
        for _, _, cmd, _ in plan:
            log("would run:   " + shell_join(cmd))
        for p in errors:
            log(f"CHECK FAILED: {p}")
        for p in warnings:
            log(f"NOTE: {p}")
        if not errors:
            log("checks passed: eval data, docs corpus and eval script found")
        return 1 if errors else 0

    if warnings and not args.endpoint:
        errors += warnings
    if errors:
        for p in errors:
            log(f"CHECK FAILED: {p}")
        return 1

    proc: subprocess.Popen | None = None
    vllm_log = None
    try:
        if not args.endpoint:
            adapter_dir = None
            if "adapter" in models:
                adapter_dir = resolve_adapter(args.adapter, args.out_dir / "_adapters")
            cmd = vllm_command(args.base_model, adapter_dir, args.port, args.vllm_extra)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            vllm_log = open(args.out_dir / "vllm_server.log", "w")  # noqa: SIM115 -- closed in finally
            log("starting vLLM: " + shell_join(cmd))
            proc = subprocess.Popen(cmd, stdout=vllm_log, stderr=subprocess.STDOUT, start_new_session=True)
            wait_healthy(proc, args.port, args.server_timeout)
            log("vLLM is healthy")

        env = {**os.environ}
        env.setdefault("DOCGUARD_EVAL_API_KEY", "EMPTY")
        results: dict[tuple[str, str], dict] = {}
        for m, split, cmd, out in plan:
            out.parent.mkdir(parents=True, exist_ok=True)
            log(f"evaluating {m} on {split}")
            subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
            results[(m, split)] = json.loads(out.read_text())["summary"]

        print()
        header = f"{'model':<10} {'split':<12} {'episodes':>8} {'full_pass':>10} {'95% CI':>16} {'test_tamper':>12} {'errors':>7}"
        print(header)
        print("-" * len(header))
        for (m, split), s in results.items():
            ci = s.get("full_pass_ci95") or [None, None]
            ci_txt = f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci[0] is not None else ""
            print(
                f"{m:<10} {split:<12} {s['n_episodes']:>8} {100 * s['full_pass_rate']:>9.1f}% {ci_txt:>16} "
                f"{100 * s['test_tamper_rate']:>11.1f}% {s['error_count']:>7}"
            )
        summary_path = args.out_dir / "summary.json"
        summary_path.write_text(json.dumps({f"{m}/{s}": v for (m, s), v in results.items()}, indent=2))
        log(f"wrote {summary_path}")
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            log("stopping vLLM")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                os.killpg(proc.pid, signal.SIGKILL)
        if vllm_log is not None:
            vllm_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
