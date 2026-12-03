"""Eval base / adapters in parallel L40S containers (vLLM + LoRA) on Modal. This is the harness that produced results/eval_v4.
  modal deploy modal/app_eval.py && python modal/spawn_eval.py v3 /mnt/halo/checkpoints/<run>/checkpoint-784
(or: modal run --detach modal/app_eval.py --models base,v3). Always detached/spawned: a `modal run` client that dies cancels the app.
Results land on the volume under /eval/v4/<name>/ and are committed after every chunk (resumable). No secrets: public model + public data."""
import json, os
from pathlib import Path
import modal
HERE = Path(__file__).parent; ROOT = HERE.parent
ADAPTERS = {"base": "",
            "v2": os.environ.get("ADAPTER_V2", "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v2/checkpoint-620"),
            "v3": os.environ.get("ADAPTER_V3", "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784")}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "pydantic>=2.7", "httpx>=0.27", "typer", "rich")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_file(HERE / "eval_inner_base.py", "/workspace/eval_inner_base.py")
    .add_local_file(HERE / "eval_inner_suite.py", "/workspace/eval_inner_suite.py")
    .add_local_file(HERE / "tugas_trace_modal.py", "/workspace/tugas_trace.py")
    .add_local_dir(ROOT / "heval", "/workspace/heval")
    .add_local_dir(ROOT / "idkit", "/workspace/idkit")
    .add_local_dir(ROOT / "bfcl", "/workspace/bfcl")
    .add_local_dir(ROOT / "third_party" / "tugas-benchmark", "/workspace/tugas-benchmark", ignore=["**/__pycache__/**", "**/*.pyc"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-eval-v4")

@app.function(image=image, gpu="L40S", volumes={"/mnt/halo": volume}, timeout=70 * 60)
def eval_model(name: str, adapter: str, deadline_s: int, seeds: list):
    import sys; sys.path.insert(0, "/workspace"); volume.reload()
    import eval_inner_suite
    return eval_inner_suite.run(name, adapter, deadline_s, seeds, volume)

@app.local_entrypoint()
def main(models: str = "base,v3", deadline_s: int = 3600, seeds: str = "0,1,2"):
    sd = [int(s) for s in seeds.split(",")]
    hs = {m: eval_model.spawn(m, ADAPTERS[m], deadline_s, sd) for m in models.split(",")}
    print("spawned", {m: h.object_id for m, h in hs.items()}, flush=True)
    for m, h in hs.items():  # `modal run --detach` keeps the app alive if this client dies
        try: print(m, h.get(), flush=True)
        except Exception as e: print(m, "error", repr(e)[:300], flush=True)
