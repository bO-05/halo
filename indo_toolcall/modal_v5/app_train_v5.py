"""v5 stage: merge v4 into the base (CPU), SMPO on 1x H100 with the Halo 1.3.0 hopper image, then combine the two LoRAs
into one exact rank-128 adapter (CPU), and optional base-ward blending (scale lora_B by lambda). Deploy once, then spawn:
  modal deploy modal_v5/app_train_v5.py
  python -c "import modal; modal.Function.from_name('halo-v5','merge').spawn('<v4 ckpt>', '/mnt/halo/merged/qwen3-4b-v4')"
"""
import json, os, subprocess, threading, time
from pathlib import Path
import modal
HERE = Path(__file__).parent; ROOT = HERE.parent
H100_USD_PER_HOUR = 4.29
BASE = "Qwen/Qwen3-4B-Instruct-2507"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'peft' 'accelerate'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1"})
    .add_local_file(HERE / "smpo_v5.yaml", "/workspace/smpo.yaml")
    .add_local_dir(ROOT / "data" / "v5_pref", "/workspace/data")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-v5")

@app.function(image=image, cpu=8, memory=40960, volumes={"/mnt/halo": volume}, timeout=40 * 60)
def merge(adapter: str, out: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    t0 = time.time(); volume.reload()
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out, safe_serialization=True); AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
    volume.commit(); return {"out": out, "wall_s": time.time() - t0}

@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=20 * 60)
def combine(sft_adapter: str, pref_adapter: str, out: str, lam_sft: float = 1.0, lam_pref: float = 1.0) -> dict:
    """W = W0 + s1*B1A1 + s2*B2A2 = W0 + [l1*s1*B1 | l2*s2*B2] [A1; A2] with scaling 1 at rank r1+r2: exact, no SVD."""
    import torch
    from safetensors.torch import load_file, save_file
    volume.reload()
    c1, c2 = (json.loads(Path(p, "adapter_config.json").read_text()) for p in (sft_adapter, pref_adapter))
    w1, w2 = load_file(f"{sft_adapter}/adapter_model.safetensors"), load_file(f"{pref_adapter}/adapter_model.safetensors")
    s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
    out_w = {}
    for k in w1:
        if "lora_A" in k: out_w[k] = torch.cat([w1[k], w2[k]], 0)
        elif "lora_B" in k: out_w[k] = torch.cat([w1[k].float() * s1 * lam_sft, w2[k].float() * s2 * lam_pref], 1).to(w1[k].dtype)
        else: raise ValueError(k)
    assert set(w1) == set(w2)
    r = c1["r"] + c2["r"]; cfg = dict(c1, r=r, lora_alpha=r, base_model_name_or_path=BASE)
    Path(out).mkdir(parents=True, exist_ok=True); save_file(out_w, f"{out}/adapter_model.safetensors"); Path(out, "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    volume.commit(); return {"out": out, "r": r, "n_tensors": len(out_w)}

@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=20 * 60)
def scale(adapter: str, out: str, lam: float) -> dict:
    """Base-ward blend theta_base + lam * delta: scale every lora_B by lam."""
    from safetensors.torch import load_file, save_file
    volume.reload(); w = load_file(f"{adapter}/adapter_model.safetensors")
    w = {k: (v.float() * lam).to(v.dtype) if "lora_B" in k else v for k, v in w.items()}
    Path(out).mkdir(parents=True, exist_ok=True); save_file(w, f"{out}/adapter_model.safetensors")
    Path(out, "adapter_config.json").write_text(Path(adapter, "adapter_config.json").read_text()); volume.commit()
    return {"out": out, "lam": lam}

@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=120 * 60)
def smpo(resume: str = "") -> dict:
    import yaml
    t0 = time.time(); volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"): (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("/workspace/smpo.yaml"))
    if resume: cfg["resume_from_checkpoint"] = resume
    Path("/workspace/smpo_run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    stop = threading.Event()
    def commit():
        while not stop.is_set():
            time.sleep(180)
            try: volume.commit()
            except Exception as e: print("commit failed", e, flush=True)
    threading.Thread(target=commit, daemon=True).start(); os.chdir("/workspace")
    out = Path(cfg["output_dir"])  # must stay empty/absent: Halo refuses a non-empty output_dir without resume
    logdir = Path("/mnt/halo/logs"); logdir.mkdir(parents=True, exist_ok=True); logp = logdir / f"smpo_{out.name}_{int(t0)}.log"
    with open(logp, "w") as log:
        rc = subprocess.run(["halo", "launch", "smpo", "/workspace/smpo_run.yaml", "--nproc", "1"], stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0; hist = []
    for ts in sorted(out.rglob("trainer_state.json")): hist = json.loads(ts.read_text()).get("log_history", [])
    tail = logp.read_text(errors="ignore")[-4000:] if logp.exists() else ""
    res = {"rc": rc, "wall_s": wall, "log": str(logp), "log_tail": tail, "log_history": hist[-60:], "usd_est": round(wall / 3600 * H100_USD_PER_HOUR, 4)}
    (out / "train_result_v5.json").write_text(json.dumps(res, indent=1)); stop.set(); volume.commit(); return res
