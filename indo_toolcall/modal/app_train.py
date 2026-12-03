"""Halo SFT (LoRA) of Qwen3-4B-Instruct-2507 on 1x H100 (Halo hopper-1.3.0 image) on Modal. This is how the v3 adapter was trained.
  modal deploy modal/app_train.py && python modal/spawn_train.py        # spawned on the deployed app: survives a dying client
Data: DATA_DIR (default indo_toolcall/data/final_v3; get it with `hf download giladam01/indo-toolcall-sft --repo-type dataset --local-dir indo_toolcall/data/final_v3`).
No secrets are used or needed (public base model, local data)."""
import json, os, subprocess, threading, time, shutil
from pathlib import Path
import modal

HERE = Path(__file__).parent
ROOT = HERE.parent  # indo_toolcall/
REPO = ROOT.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data" / "final_v3"))
H100_USD_PER_HOUR = 4.29  # Modal list price as of 2026-12-02
# Function timeouts stay under the $10 workspace cap (smoke already used ~$0.46).
TRAIN_TIMEOUT_S = 100 * 60   # 100 min * $4.29 = $7.15 cap; the run itself takes ~46 min (~$3.3)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'peft' 'accelerate'")
    .env({
        "PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_file(REPO / "examples" / "sft" / "qwen3" / "qwen3-4b-indo-toolcall-lora.yaml", "/workspace/sft.yaml.src")
    .add_local_dir(DATA_DIR, "/workspace/data")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-sft-id-toolcall-v3")


def _peak_mem(stop, peak):
    while not stop.is_set():
        try:
            v = int(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            ).split()[0])
            peak["mib"] = max(peak["mib"], v)
        except Exception:
            pass
        time.sleep(2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=TRAIN_TIMEOUT_S)
def train_full() -> dict:
    import whitehalo as wh
    t0 = time.time()
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    peak = {"mib": 0}
    stop = threading.Event()
    threading.Thread(target=_peak_mem, args=(stop, peak), daemon=True).start()
    def _commit_loop():
        # Persist mid-run checkpoints so a timeout does not drop the volume writes.
        while not stop.is_set():
            time.sleep(180)
            if stop.is_set():
                break
            try:
                volume.commit()
            except Exception as e:
                print("volume.commit mid-train failed:", e, flush=True)
    threading.Thread(target=_commit_loop, daemon=True).start()
    os.chdir("/workspace")
    # same recipe as the public config, with the dataset read from the uploaded local copy of the same files
    cfg = Path("/workspace/sft.yaml.src").read_text().replace("giladam01/indo-toolcall-sft@train", "/workspace/data/train.jsonl")
    cfg = cfg.replace("output_dir: checkpoints/sft-qwen3-4b-indo-toolcall-lora", "output_dir: /mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3")
    Path("/workspace/sft.yaml").write_text(cfg)
    ntrain = sum(1 for _ in open("/workspace/data/train.jsonl"))
    rc = wh.sft(wh.config_file(Path("/workspace/sft.yaml")))
    rc = getattr(rc, "returncode", rc)
    t_train = time.time() - t0
    out = Path("/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3")
    listing = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()) if out.exists() else []
    hist, state_path = [], None
    for ts in out.rglob("trainer_state.json"):
        state_path = str(ts)
        hist = json.loads(ts.read_text()).get("log_history", [])
    res = {
        "rc": rc, "train_wall_s": t_train, "peak_nvidia_smi_mib": peak["mib"],
        "ntrain": ntrain, "files": listing, "trainer_state": state_path,
        "log_history": hist, "usd_est": round(t_train / 3600 * H100_USD_PER_HOUR, 4),
    }
    (out / "train_result_v3.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    stop.set()
    return res


@app.local_entrypoint()
def main():
    """`modal run --detach modal/app_train.py` (never without --detach)."""
    r = train_full.remote()
    Path("train_result_v3.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("log_history", "files")}, indent=1))
