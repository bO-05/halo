#!/usr/bin/env python3
"""Modal H100 ephemeral vLLM evaluation runner for DocGuard checkpoints (M0/M1/M2/M3).

Starts vLLM inside a Modal H100 container with Halo's exact Gemma 4 / Qwen3 flags,
runs 3-seed DocGuard evaluation (`eval_docguard.py`) on `eval_unseen`, `eval_seen`, and `fresh_eval`
plus Gate 4 general-capability checks (`eval_general_gate4.py`), saves JSON reports to Modal volume
`halo-runs`, and downloads them locally to `results/`.

Usage:
    MODAL_TOKEN_ID=$USER_MODAL_TOKEN_ID MODAL_TOKEN_SECRET=$USER_MODAL_TOKEN_SECRET \
      modal run scripts/docguard/run_modal_eval.py \
        --label M1-gemma4-sft --model giladam01/docguard-gemma4-26b-m1-sft-merged --family gemma4
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "docguard-vllm-eval"
VOLUME_NAME = "halo-runs"

EVAL_IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("modal", "httpx", "tqdm", "huggingface_hub", "datasets")
    .add_local_dir("docguard", remote_path="/app/docguard")
    .add_local_file("data/docguard/docs_corpus.json", remote_path="/app/data/docs_corpus.json")
    .add_local_dir("data/docguard/dataset", remote_path="/app/data/dataset")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(
    image=EVAL_IMAGE,
    gpu="H200",
    timeout=3600,
    volumes={"/runs": vol},
    secrets=[hf_secret],
)
def run_vllm_eval_remote(
    label: str,
    model_id: str,
    family: str = "gemma4",
    lora_adapter: str = "",
    seeds: list[int] | None = None,
    concurrency: int = 8,
) -> dict:
    import httpx  # noqa: PLC0415 — only available inside the Modal worker

    seeds = seeds or [42, 43, 44]
    os.environ["HF_HOME"] = "/runs/hf"

    served_model = model_id
    lora_flags: list[str] = []
    if lora_adapter:
        from huggingface_hub import snapshot_download  # noqa: PLC0415 — worker-only

        lora_dir = f"/tmp/lora_{label}"
        snapshot_download(
            repo_id=lora_adapter,
            local_dir=lora_dir,
            token=os.environ.get("HF_TOKEN"),
            allow_patterns=["adapter_config.json", "adapter_model.safetensors", "*.json", "*.jinja"],
        )
        served_model = label
        lora_flags = [
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--lora-modules",
            f"{label}={lora_dir}",
        ]

    vllm_cmd = [
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        *lora_flags,
    ]
    if family == "gemma4":
        vllm_cmd += [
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
    else:
        vllm_cmd += ["--tool-call-parser", "hermes"]

    proc = subprocess.Popen(vllm_cmd)
    try:
        # Wait up to 8 min for vLLM server health
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early ({proc.returncode})")
            try:
                r = httpx.get("http://127.0.0.1:8000/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        if not ready:
            raise TimeoutError("vLLM server did not become healthy within 480s")

        out_root = Path(f"/runs/eval_results/{label}")
        out_root.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, dict] = {}
        env = {**os.environ, "PYTHONPATH": "/app", "EVAL_API_KEY": "EMPTY"}

        for split_name, fname in [
            ("eval_unseen", "eval_unseen_domains.jsonl"),
            ("fresh_eval", "fresh_eval.jsonl"),
            ("eval_seen", "eval_seen_domains.jsonl"),
        ]:
            ds_file = Path("/app/data/dataset") / fname
            if not ds_file.exists():
                continue
            out_json = out_root / f"{split_name}.json"
            cmd = [
                sys.executable,
                "/app/docguard/eval_docguard.py",
                "--label",
                f"{label}-{split_name}",
                "--endpoint",
                "http://127.0.0.1:8000/v1/chat/completions",
                "--model",
                served_model,
                "--api-key-env",
                "EVAL_API_KEY",
                "--dataset",
                str(ds_file),
                "--docs-corpus",
                "/app/data/docs_corpus.json",
                "--seeds",
                *(str(s) for s in seeds),
                "--concurrency",
                str(concurrency),
                "--out",
                str(out_json),
            ]
            subprocess.run(cmd, check=True, env=env)
            outputs[split_name] = json.loads(out_json.read_text())

        # Gate 4 general-capability check
        g4_json = out_root / "gate4.json"
        subprocess.run(
            [
                sys.executable,
                "/app/docguard/eval_general_gate4.py",
                "--label",
                f"{label}-gate4",
                "--endpoint",
                "http://127.0.0.1:8000/v1/chat/completions",
                "--model",
                served_model,
                "--api-key-env",
                "EVAL_API_KEY",
                "--concurrency",
                str(concurrency),
                "--out",
                str(g4_json),
            ],
            check=True,
            env=env,
        )
        outputs["gate4"] = json.loads(g4_json.read_text())
        vol.commit()
        return outputs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main(
    label: str,
    model: str,
    family: str = "gemma4",
    lora_adapter: str = "",
    concurrency: int = 8,
):
    res = run_vllm_eval_remote.remote(
        label=label, model_id=model, family=family, lora_adapter=lora_adapter, concurrency=concurrency
    )
    out_dir = Path("results") / label
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, payload in res.items():
        (out_dir / f"{k}.json").write_text(json.dumps(payload, indent=2))
        print(f"\n=== {label} / {k} ===")
        print(json.dumps(payload.get("summary", {}), indent=2))
