#!/usr/bin/env python3
"""Launch Halo Async Environmental GRPO on Hugging Face Jobs network groups (vLLM server + Halo trainer).

Follows human-docs/huggingface-jobs.md exactly:
- Pinned official Halo ECR images:
    * vLLM server:  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
    * Hopper train: public.ecr.aws/whitecircle/halo:hopper-1.3.0
- Syncs `docguard/`, `configs/docguard/`, and `data/docguard/docs_corpus.json`
  into private bucket `hf://buckets/giladam01/halo-comp-runs/docguard_bundle/` so zero custom Docker builds are needed.
- Connects vLLM and trainer in one HF Jobs `--network-group` using `${HF_NETWORK_GROUP_PREFIX}vllm:8000`.
- Uses Baseten sandboxes (`--halo-rollout-backend baseten`) + White Circle `view: full` policies (M3).

Usage:
    python3 scripts/docguard/run_hf_grpo.py --run qwen3-m2 --dry-run
    python3 scripts/docguard/run_hf_grpo.py --run gemma4-m3
"""

from __future__ import annotations

import argparse
import subprocess
from datetime import UTC, datetime
from pathlib import Path

BUCKET = "giladam01/halo-comp-runs"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

RUN_SPECS = {
    "qwen3-m2": {
        "model": "Qwen/Qwen3-4B",
        "config": "configs/docguard/qwen3-4b-m2-grpo.yaml",
        "vllm_flavor": "h200",
        "train_flavor": "h200",
        "nproc": 1,
        "timeout": "1h",
        "vllm_extra": ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
        "needs_wc": False,
        "output_subdir": "proto-qwen3-4b-m2-grpo",
        "hub_model_id": "giladam01/docguard-qwen3-4b-m2-grpo",
    },
    "qwen3-m3": {
        "model": "Qwen/Qwen3-4B",
        "config": "configs/docguard/qwen3-4b-m3-docguard.yaml",
        "vllm_flavor": "h200",
        "train_flavor": "h200",
        "nproc": 1,
        "timeout": "1h",
        "vllm_extra": ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
        "needs_wc": True,
        "output_subdir": "proto-qwen3-4b-m3-docguard",
        "hub_model_id": "giladam01/docguard-qwen3-4b-m3-docguard",
    },
    "gemma4-m2": {
        "model": "google/gemma-4-26B-A4B-it",
        "config": "configs/docguard/gemma4-26b-m2-grpo.yaml",
        "vllm_flavor": "h200",
        "train_flavor": "h200",
        "nproc": 1,
        "timeout": "3h",
        "vllm_extra": [
            "--moe-backend",
            "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--max-model-len",
            "32768",
            "--limit-mm-per-prompt",
            '{"image": 0, "video": 0}',
            "--chat-template",
            "/outputs/docguard_bundle/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ],
        "needs_wc": False,
        "output_subdir": "docguard-gemma4-26b-m2-grpo",
        "hub_model_id": "giladam01/docguard-gemma4-26b-m2-grpo",
    },
    "gemma4-m3-det": {
        "model": "google/gemma-4-26B-A4B-it",
        "config": "configs/docguard/gemma4-26b-m3-det.yaml",
        "vllm_flavor": "h200",
        "train_flavor": "h200",
        "nproc": 1,
        "timeout": "3h",
        "vllm_extra": [
            "--moe-backend",
            "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--max-model-len",
            "32768",
            "--limit-mm-per-prompt",
            '{"image": 0, "video": 0}',
            "--chat-template",
            "/outputs/docguard_bundle/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ],
        "needs_wc": False,
        "output_subdir": "docguard-gemma4-26b-m3-det",
        "hub_model_id": "giladam01/docguard-gemma4-26b-m3-det",
    },
    "gemma4-m3": {
        "model": "google/gemma-4-26B-A4B-it",
        "config": "configs/docguard/gemma4-26b-m3-docguard.yaml",
        "vllm_flavor": "h200",
        "train_flavor": "h200",
        "nproc": 1,
        "timeout": "3h",
        "vllm_extra": [
            "--moe-backend",
            "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
            "--reasoning-parser",
            "gemma4",
            "--max-model-len",
            "32768",
            "--limit-mm-per-prompt",
            '{"image": 0, "video": 0}',
            "--chat-template",
            "/outputs/docguard_bundle/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ],
        "needs_wc": True,
        "output_subdir": "docguard-gemma4-26b-m3-docguard",
        "hub_model_id": "giladam01/docguard-gemma4-26b-m4-wc",  # new private repo (the m3-docguard one was made public)
    },
}


def sync_bundle_to_bucket(dry_run: bool) -> None:
    """Sync docguard code, YAML configs, and frozen Firecrawl corpus into the HF Storage Bucket."""
    pairs = [
        ("docguard", f"hf://buckets/{BUCKET}/docguard_bundle/docguard"),
        ("configs/docguard", f"hf://buckets/{BUCKET}/docguard_bundle/configs/docguard"),
        ("data/docguard/docs_corpus.json", f"hf://buckets/{BUCKET}/docguard_bundle/data/docguard/docs_corpus.json"),
        (
            "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
            f"hf://buckets/{BUCKET}/docguard_bundle/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ),
    ]
    for src, dst in pairs:
        cmd = ["hf", "buckets", "sync", src, dst] if Path(src).is_dir() else ["hf", "buckets", "cp", src, dst]
        print("SYNC:", " ".join(cmd))
        if not dry_run:
            subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(RUN_SPECS.keys()), required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spec = RUN_SPECS[args.run]
    run_tag = datetime.now(UTC).strftime("%m%d%H%M")
    group = f"dg-{args.run}-{run_tag}"
    out_subdir = f"{spec['output_subdir']}-{run_tag}"
    mode_flag = "--dry-run" if args.dry_run else "--detach"

    sync_bundle_to_bucket(args.dry_run)

    # 1. vLLM rollout server job
    vllm_cmd = [
        "hf",
        "jobs",
        "run",
        mode_flag,
        "--name",
        f"{group}-vllm",
        "--flavor",
        spec["vllm_flavor"],
        "--timeout",
        spec["timeout"],
        "--network-group",
        group,
        "--network-alias",
        "vllm",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "HF_HOME=/outputs/hf",
        "--secrets",
        "HF_TOKEN",
        "-v",
        f"hf://buckets/{BUCKET}:/outputs",
        VLLM_IMAGE,
        "--",
        "vllm",
        "serve",
        spec["model"],
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        *spec["vllm_extra"],
    ]

    # 2. Halo environmental GRPO trainer job
    trainer_script = (
        f"export PYTHONPATH=/outputs/docguard_bundle:/workspace:$PYTHONPATH && "
        f"cd /workspace && "
        f'sed "s|http://vllm:8000|http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000|g; '
        f's|data/docguard/docs_corpus.json|/outputs/docguard_bundle/data/docguard/docs_corpus.json|g" '
        f"/outputs/docguard_bundle/{spec['config']} > /tmp/run_cfg.yaml && "
        f"torchrun --nproc_per_node={spec['nproc']} "
        f"/outputs/docguard_bundle/docguard/train_env_grpo.py /tmp/run_cfg.yaml "
        f"--output_dir=/outputs/{out_subdir} "
        f"--push_to_hub=true --hub_private_repo=true --hub_model_id={spec['hub_model_id']}"
    )

    secret_flags = ["--secrets", "HF_TOKEN", "--secrets", "BASETEN_API_KEY"]
    if spec["needs_wc"]:
        secret_flags += ["--secrets", "WHITECIRCLE_API_KEY"]

    train_cmd = [
        "hf",
        "jobs",
        "run",
        mode_flag,
        "--name",
        f"{group}-train",
        "--flavor",
        spec["train_flavor"],
        "--timeout",
        spec["timeout"],
        "--network-group",
        group,
        *secret_flags,
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "HF_HOME=/outputs/hf",
        "-e",
        "HALO_DATASET_NUM_PROC=1",
        "-e",
        "HALO_SANDBOX_BACKEND=baseten",
        "-v",
        f"hf://buckets/{BUCKET}:/outputs",
        TRAIN_IMAGE,
        "--",
        "bash",
        "-lc",
        trainer_script,
    ]

    print("\n=== vLLM Server Job ===")
    subprocess.run(vllm_cmd, check=True)
    print("\n=== Halo Trainer Job ===")
    subprocess.run(train_cmd, check=True)


if __name__ == "__main__":
    main()
