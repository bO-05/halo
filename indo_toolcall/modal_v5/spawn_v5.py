"""Spawn eval containers on the deployed app and return immediately (no local client needs to stay alive).
python modal_v5/spawn_v5.py --models base,v3,v4 --phases fresh,w2c   ->  writes modal_v5/spawned.json"""
import argparse, json, time, modal
from pathlib import Path
ADAPTERS = {"base": "", "v2": "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v2/checkpoint-620",
            "v3": "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784"}
ap = argparse.ArgumentParser(); ap.add_argument("--models", default="base,v3"); ap.add_argument("--phases", default="all"); ap.add_argument("--deadline-s", type=int, default=4200)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--adapter", action="append", default=[], help="name=/mnt/halo/... extra adapters"); ap.add_argument("--samples", type=int, default=0)
a = ap.parse_args()
for x in a.adapter: k, v = x.split("=", 1); ADAPTERS[k] = v
f = modal.Function.from_name("halo-eval-v5", "eval_model"); out = {}
for m in a.models.split(","):
    out[m] = f.spawn(m, ADAPTERS[m], a.deadline_s, [int(s) for s in a.seeds.split(",")], a.phases, a.samples if m.startswith("v4") else 0).object_id
p = Path(__file__).parent / "spawned.json"; hist = json.loads(p.read_text()) if p.exists() else []
hist.append({"t": time.time(), "models": a.models, "phases": a.phases, "calls": out}); p.write_text(json.dumps(hist, indent=1)); print(out)
