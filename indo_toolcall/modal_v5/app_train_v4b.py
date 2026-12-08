"""v4 SFT on 1x H100 with the Halo 1.3.0 hopper image. Deploy + spawn (no long-lived local client):
  modal deploy modal_v5/app_train_v4.py ; python -c "import modal; print(modal.Function.from_name('halo-sft-id-toolcall-v4','train_full').spawn().object_id)"
Checkpoints keep optimizer state (save_only_model: false) and the volume is committed every 3 min, so a lost container can resume."""
import json, os, subprocess, threading, time
from pathlib import Path
import modal
HERE = Path(__file__).parent; ROOT = HERE.parent
H100_USD_PER_HOUR = 4.29
OUT = "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4b"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'peft' 'accelerate'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1"})
    .add_local_file(HERE / "sft_v4b.yaml", "/workspace/sft.yaml")
    .add_local_dir(ROOT / "data" / "final_v4b", "/workspace/data")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-sft-id-toolcall-v4b")

@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=220 * 60)
def train_full(resume: str = "") -> dict:
    import whitehalo as wh, yaml
    t0 = time.time()
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"): (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("/workspace/sft.yaml"))
    if resume: cfg["resume_from_checkpoint"] = resume
    Path("/workspace/sft_run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    peak = {"mib": 0}; stop = threading.Event()
    def mem():
        while not stop.is_set():
            try: peak["mib"] = max(peak["mib"], int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0]))
            except Exception: pass
            time.sleep(2)
    def commit():
        while not stop.is_set():
            time.sleep(180)
            try: volume.commit()
            except Exception as e: print("commit failed", e, flush=True)
    threading.Thread(target=mem, daemon=True).start(); threading.Thread(target=commit, daemon=True).start()
    os.chdir("/workspace"); ntrain = sum(1 for _ in open("/workspace/data/train.jsonl"))
    rc = wh.sft(wh.config_file(Path("/workspace/sft_run.yaml"))); rc = getattr(rc, "returncode", rc)
    wall = time.time() - t0; out = Path(OUT); hist = []
    for ts in sorted(out.rglob("trainer_state.json")): hist = json.loads(ts.read_text()).get("log_history", [])
    res = {"rc": rc, "train_wall_s": wall, "peak_nvidia_smi_mib": peak["mib"], "ntrain": ntrain, "resume": resume,
           "files": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())[:200], "log_history": hist, "usd_est": round(wall / 3600 * H100_USD_PER_HOUR, 4)}
    (out / "train_result_v4b.json").write_text(json.dumps(res, indent=1)); stop.set(); volume.commit()
    return res
