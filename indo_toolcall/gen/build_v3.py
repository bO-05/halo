"""v3 = v2 rows (notool rows: drop `calculate` from offered tools) + v3_boost kept + public (Hermes FC v1 + ToolACE), dedupe vs heval/IDTC/TUGAS/BFCL."""
import json, os, sys, collections, subprocess
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, os.path.dirname(__file__))
from strip_tics import strip_tics
from tics import rates
def L(p): return [json.loads(l) for l in open(os.path.join(ROOT, p)) if l.strip()]
v2 = L("data/final_v2/train.jsonl") + L("data/final_v2/validation.jsonl")
fixed = 0
for r in v2:
    if r["meta"]["kind"] == "notool":
        tl = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        tl2 = [t for t in tl if t["function"]["name"] != "calculate"]
        if len(tl2) != len(tl): fixed += 1
        r["tools"] = tl2
boost = L("data/v3_boost/kept.jsonl")
for r in boost:
    for m in r["prompt"]:
        if m["role"] == "user": m["content"] = strip_tics(m["content"], r["meta"]["lang"])
pub = L("data/public/public_kept.jsonl")
allr = v2 + boost + pub
os.makedirs(os.path.join(ROOT, "data/v3_merged"), exist_ok=True)
raw = os.path.join(ROOT, "data/v3_merged/all.jsonl")
with open(raw, "w") as f:
    for r in allr: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"v2": len(v2), "v2_notool_calculate_removed": fixed, "v3_boost": len(boost), "public": len(pub),
                  "boost_tags": collections.Counter(t for r in boost for t in r["meta"]["tags"] if t.startswith("v3")),
                  "pre_dedupe": len(allr)}, default=str))
subprocess.check_call([sys.executable, os.path.join(ROOT, "gen/dedupe_and_export.py"), raw, "--out", os.path.join(ROOT, "data/final_v3")])
