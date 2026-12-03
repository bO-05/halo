"""Eval base / v2 / v3 adapters in parallel L40S containers (vLLM, LoRA). modal run --detach app_v4.py --models base,v2,v3"""
import json
from pathlib import Path
import modal
HERE = Path(__file__).parent; ROOT = HERE.parent
ADAPTERS = {"base": "", "v2": "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v2/checkpoint-620",
            "v3": "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784"}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "pydantic>=2.7", "httpx>=0.27", "typer", "rich")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_file(HERE / "eval_v3.py", "/workspace/eval_v3.py")
    .add_local_file(HERE / "eval_v4.py", "/workspace/eval_v4.py")
    .add_local_file(ROOT / "tugas_trace.py", "/workspace/tugas_trace.py")
    .add_local_dir(ROOT / "heval", "/workspace/heval")
    .add_local_dir(ROOT / "idkit", "/workspace/idkit")
    .add_local_dir(ROOT / "bfcl", "/workspace/bfcl")
    .add_local_dir(ROOT / "tugas-benchmark", "/workspace/tugas-benchmark", ignore=["**/.venv/**", "**/.git/**", "**/__pycache__/**", "**/*.pyc", "uv.lock"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-eval-v4")

@app.function(image=image, gpu="L40S", volumes={"/mnt/halo": volume}, timeout=70 * 60)
def eval_model(name: str, adapter: str, deadline_s: int, seeds: list):
    import sys; sys.path.insert(0, "/workspace"); volume.reload()
    import eval_v4
    return eval_v4.run(name, adapter, deadline_s, seeds, volume)

@app.local_entrypoint()
def main(models: str = "base,v2,v3", deadline_s: int = 3600, seeds: str = "0,1,2"):
    sd = [int(s) for s in seeds.split(",")]
    hs = {m: eval_model.spawn(m, ADAPTERS[m], deadline_s, sd) for m in models.split(",")}
    print("spawned", {m: h.object_id for m, h in hs.items()}, flush=True)
    res = {}
    for m, h in hs.items():
        try: res[m] = h.get()
        except Exception as e: res[m] = {"error": repr(e)[:500]}
        print(m, res[m], flush=True)
    Path(HERE / "eval_v4_result.json").write_text(json.dumps(res, indent=1, default=str))
