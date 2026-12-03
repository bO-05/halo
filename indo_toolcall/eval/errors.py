from pathlib import Path
import json, sys, collections
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "idkit")); import score
R = Path(sys.argv[2] if len(sys.argv) > 2 else "results/eval_v4"); m = sys.argv[1]
items = {json.loads(l)["id"]: json.loads(l) for l in open(Path(__file__).resolve().parent.parent / "heval/eval_v1.jsonl")}
rows = [json.loads(l) for l in open(R / m / "heval_seed0.jsonl")]
bad = []
for r in rows:
    x = score.score_item(items[r["id"]], r["calls"], r.get("invalid", 0), r.get("final", ""))
    if not x["success"]: bad.append((r["slice"], x.get("error"), r["prompt"][:110], r["calls"], r["expected"]))
print(f"== {m} heval seed0 failures: {len(bad)}", collections.Counter(b[1] for b in bad))
for b in bad: print(" ", b[0], b[1], "|", b[2], "| got", json.dumps(b[3], ensure_ascii=False)[:160], "| exp", json.dumps(b[4], ensure_ascii=False)[:160])
t = json.load(open(R / m / "tugas.json"))
print(f"== {m} TUGAS non-OK")
for x in t:
    if "OK" not in str(x["failure"]): print(" ", x["id"], x["failure"], "| got", json.dumps([[c.get("tool") if isinstance(c, dict) else c[0]] for c in (x["calls"] or [])])[:90], "| exp", [e["tool"] for e in x["expected"]])
b = [json.loads(l) for l in open(R / m / "bfcl.jsonl")]
bad = [x for x in {x["id"]: x for x in b}.values() if not x["ok"]]
print(f"== {m} BFCL fails by cat", collections.Counter(x["cat"] for x in bad))
for x in [x for x in bad if x["cat"] == "irrelevance"][:6]: print("  irr:", json.dumps(x["calls"])[:150])
