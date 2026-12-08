"""Eval app (deploy once, then spawn): modal deploy modal_v5/app_v5.py ; python modal_v5/spawn_v5.py --models base,v3,v4 [--phases ...]
Each model runs in its own L40S container; results are committed to the halo-runs volume after every chunk (resumable)."""
from pathlib import Path
import modal
HERE = Path(__file__).parent; ROOT = HERE.parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "pydantic>=2.7", "httpx>=0.27", "typer", "rich")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_file(HERE / "eval_v3.py", "/workspace/eval_v3.py")
    .add_local_file(HERE / "eval_v4.py", "/workspace/eval_v4.py")
    .add_local_file(HERE / "eval_v5.py", "/workspace/eval_v5.py")
    .add_local_file(ROOT / "tugas_trace.py", "/workspace/tugas_trace.py")
    .add_local_dir(ROOT / "heval", "/workspace/heval")
    .add_local_dir(ROOT / "idkit", "/workspace/idkit", ignore=["**/*.bak*", "**/__pycache__/**"])
    .add_local_dir(ROOT / "bfcl", "/workspace/bfcl", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "tugas-benchmark", "/workspace/tugas-benchmark", ignore=["**/.venv/**", "**/.git/**", "**/__pycache__/**", "**/*.pyc", "uv.lock"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-eval-v5")

@app.function(image=image, gpu="L40S", volumes={"/mnt/halo": volume}, timeout=120 * 60)
def eval_model(name: str, adapter: str, deadline_s: int, seeds: list, phases: str = "all", samples: int = 0):
    import sys; sys.path.insert(0, "/workspace"); volume.reload()
    import eval_v5
    return eval_v5.run(name, adapter, deadline_s, seeds, volume, phases, samples)
