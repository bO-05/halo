"""Average two LoRA adapters of equal shape into one higher-rank adapter, exactly (no SVD).
  W = W0 + s*(lam1*B1A1 + lam2*B2A2) = W0 + [lam1*s*B1 | lam2*s*B2] [A1; A2]   (scaling alpha/r = 1 at rank r1+r2)
The submitted adapter is `python3 indo_toolcall/mix_adapters.py <v4 ckpt> <v4b ckpt> <out> 0.5 0.5` (rank 64 + 64 -> 128).
CPU only, needs torch + safetensors."""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
a, b, out, l1, l2 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
c1, c2 = (json.loads(Path(p, "adapter_config.json").read_text()) for p in (a, b))
w1, w2 = load_file(f"{a}/adapter_model.safetensors"), load_file(f"{b}/adapter_model.safetensors")
assert set(w1) == set(w2)
s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
o = {}
for k in w1:
    if "lora_A" in k: o[k] = torch.cat([w1[k], w2[k]], 0)
    elif "lora_B" in k: o[k] = torch.cat([w1[k].float() * s1 * l1, w2[k].float() * s2 * l2], 1).to(w1[k].dtype)
    else: raise ValueError(k)
r = c1["r"] + c2["r"]
Path(out).mkdir(parents=True, exist_ok=True)
save_file(o, f"{out}/adapter_model.safetensors")
Path(out, "adapter_config.json").write_text(json.dumps(dict(c1, r=r, lora_alpha=r), indent=1))
print("wrote", out, "rank", r, "tensors", len(o))
