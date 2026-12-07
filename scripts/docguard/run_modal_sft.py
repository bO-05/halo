#!/usr/bin/env python3
"""Modal H200 runner for M1 Gemma 4 26B-A4B LoRA SFT warm-start using Halo's official Hopper image.

Runs Halo's own `scripts/training/sft.py` on `configs/docguard/gemma4-26b-m1-sft.yaml` inside
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on a Modal H200 (141 GB VRAM — zero OOM risk for 26B bf16),
merges the trained LoRA adapter cleanly into a standalone checkpoint, and pushes
`giladam01/docguard-gemma4-26b-m1-sft-merged` (private during dev) to HF Hub.

Usage:
    MODAL_TOKEN_ID=$USER_MODAL_TOKEN_ID MODAL_TOKEN_SECRET=$USER_MODAL_TOKEN_SECRET \
      modal run scripts/docguard/run_modal_sft.py --action sft
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "docguard-gemma-m1-sft"
VOLUME_NAME = "halo-runs"

HALO_IMAGE = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None).add_local_file(
    "configs/docguard/gemma4-26b-m1-sft.yaml",
    remote_path="/configs/gemma4-26b-m1-sft.yaml",
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(
    image=HALO_IMAGE,
    gpu="H200",
    timeout=7200,
    volumes={"/runs": vol},
    secrets=[hf_secret],
)
def train_m1_sft_remote(
    base_model: str = "google/gemma-4-26B-A4B-it",
    push_repo: str = "giladam01/docguard-gemma4-26b-m1-sft-merged",
    adapter_repo: str = "giladam01/docguard-gemma4-26b-m1-sft-lora",
) -> dict:
    """Run Halo SFT (LoRA r=64 attention-only) on H200, merge LoRA weights, and upload to HF Hub."""
    import torch  # noqa: PLC0415 — worker-only
    from huggingface_hub import HfApi  # noqa: PLC0415 — worker-only
    from peft import PeftModel  # noqa: PLC0415 — worker-only
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415 — worker-only

    token = os.environ["HF_TOKEN"]
    env = {
        **os.environ,
        "HF_HOME": "/runs/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    out_dir = "/runs/docguard-gemma4-26b-m1-sft"
    merged_dir = "/runs/docguard-gemma4-26b-m1-sft-merged"

    # 1. Train LoRA SFT with Halo's official SFT entrypoint
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/workspace/scripts/training/sft.py",
        "/configs/gemma4-26b-m1-sft.yaml",
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    print("Running Halo M1 SFT:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/workspace", env=env, check=True)
    vol.commit()

    # Locate latest saved adapter directory (either out_dir itself or latest checkpoint-*)
    out_path = Path(out_dir)
    if (out_path / "adapter_config.json").exists():
        adapter_dir = out_path
    else:
        ckpts = sorted(out_path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No LoRA adapter found in {out_dir}")
        adapter_dir = ckpts[-1]
    print(f"Found trained LoRA adapter at {adapter_dir}", flush=True)

    # Push raw LoRA adapter as well (tiny, reproducible artifact)
    api = HfApi(token=token)
    api.create_repo(adapter_repo, exist_ok=True, private=True)
    api.upload_folder(folder_path=str(adapter_dir), repo_id=adapter_repo, repo_type="model")

    # 2. Merge LoRA into base Gemma 4 weights for zero-overhead vLLM GRPO rollouts
    print(f"Merging LoRA adapter into {base_model} -> {merged_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, token=token)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        token=token,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    vol.commit()

    api.create_repo(push_repo, exist_ok=True, private=True)
    api.upload_folder(folder_path=merged_dir, repo_id=push_repo, repo_type="model")
    print(f"Uploaded merged M1 model -> {push_repo}", flush=True)

    trainer_state_path = adapter_dir / "trainer_state.json"
    state = json.loads(trainer_state_path.read_text()) if trainer_state_path.exists() else {}
    return {
        "adapter_dir": str(adapter_dir),
        "adapter_repo": adapter_repo,
        "merged_repo": push_repo,
        "global_step": state.get("global_step"),
        "log_history_tail": (state.get("log_history") or [])[-5:],
    }


@app.function(
    image=HALO_IMAGE,
    timeout=3600,
    volumes={"/runs": vol},
    secrets=[hf_secret],
)
def sync_merged_to_bucket_remote(
    local_dir: str = "/runs/docguard-gemma4-26b-m1-sft-merged",
    bucket_dst: str = "hf://buckets/giladam01/halo-comp-runs/models/docguard-gemma4-26b-m1-sft-merged",
) -> str:
    """Sync merged checkpoint from Modal volume to private HF Storage Bucket (cloud-to-cloud, CPU-only)."""
    env = {**os.environ, "HF_HOME": "/runs/hf"}
    subprocess.run(["hf", "buckets", "sync", local_dir, bucket_dst], env=env, check=True)
    return bucket_dst


@app.local_entrypoint()
def main(
    action: str = "sft",
    base_model: str = "google/gemma-4-26B-A4B-it",
    push_repo: str = "giladam01/docguard-gemma4-26b-m1-sft-merged",
):
    if action == "sft":
        res = train_m1_sft_remote.remote(base_model=base_model, push_repo=push_repo)
        print("M1 SFT complete:", json.dumps(res, indent=2))
    elif action == "sync-to-bucket":
        dst = sync_merged_to_bucket_remote.remote()
        print("Synced merged M1 checkpoint to:", dst)
    else:
        raise ValueError(f"Unsupported action: {action}")
