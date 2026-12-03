"""Aggregate eval_v5 results for several models + paired CIs / McNemar vs reference models.
Old-suite phases of base/v2/v3 come from results/eval_v4/<m>/ when results/eval_v5/<m>/ lacks them (same harness, same items, greedy).
usage: python eval5/report.py --models base,v3,v4 --refs base,v3 --out results/eval_v5/report.json"""
import argparse, json, os, sys, collections
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "idkit")); sys.path.insert(0, str(HERE))
from score import score_item
import stats as ST
def L(p): return [json.loads(l) for l in open(p)] if Path(p).exists() else []
def find(m, fname):
    for d in (ROOT / "results/eval_v5" / m, ROOT / "results/eval_v4" / m):
        if (d / fname).exists(): return d / fname
    return None
def heval_items(f): return {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "heval" / f)}
def heval_per(m, fname, items, tag_prefix):
    p = find(m, fname)
    if not p: return None
    rows = {r["id"]: r for r in L(p) if r["id"] in items}
    if len(rows) < len(items): return None
    return {i: score_item(items[i], r["calls"], r.get("invalid", 0), r.get("final", "") or "")["success"] for i, r in rows.items()}
def collect(m):
    out = {}
    ev1 = heval_items("eval_v1.jsonl")
    seeds = [heval_per(m, f"heval_seed{s}.jsonl", ev1, "") for s in (0, 1, 2)]
    seeds = [s for s in seeds if s]
    if seeds:
        out["heval_eval_v1"] = {i: [int(s[i]) for s in seeds] for i in ev1}
        for sl in ("id_single", "id_multi", "id_abstain", "en", "general"):
            out[f"heval:{sl}"] = {i: v for i, v in out["heval_eval_v1"].items() if ev1[i]["slice"] == sl}
    for f, key in (("fresh31337_seed0.jsonl", "heval_fresh_s31337"), ("fresh777_seed0.jsonl", "heval_fresh_s777")):
        items = heval_items(f.replace("fresh31337_seed0", "eval_fresh_s31337").replace("fresh777_seed0", "eval_fresh_s777"))
        r = heval_per(m, f, items, "")
        if r: out[key] = {i: [int(v)] for i, v in r.items()}
    p = find(m, "tugas.json")
    if p: out["tugas_em"] = {x["id"]: [int(bool(x.get("exact_match")))] for x in json.load(open(p))}
    p = find(m, "bfcl.jsonl")
    if p:
        rows = L(p); out["bfcl_ast"] = {x["id"]: [int(x["ok"])] for x in rows if x["cat"] != "irrelevance"}
        out["bfcl_irrelevance"] = {x["id"]: [int(x["ok"])] for x in rows if x["cat"] == "irrelevance"}
        for c in sorted({x["cat"] for x in rows}): out[f"bfcl:{c}"] = {x["id"]: [int(x["ok"])] for x in rows if x["cat"] == c}
    for f, key in (("mmlu.jsonl", "mmlu300"), ("gsm8k.jsonl", "gsm8k150")):
        p = find(m, f)
        if p: out[key] = {x["id"]: [int(x["ok"])] for x in L(p)}
    p = find(m, "regression.json")
    if p: out["regression24"] = {x["id"] if "id" in x else str(k): [int(x["success"])] for k, x in enumerate(json.load(open(p)))}
    p = find(m, "when2call_labeled.jsonl")
    if p:
        rows = L(p); out["when2call_acc"] = {x["id"]: [int(x["ok"])] for x in rows}
        out["when2call_no_hallucinated_call"] = {x["id"]: [int(x["pred"] != "tool_call")] for x in rows if x["correct"] != "tool_call"}
        out["when2call_calls_when_needed"] = {x["id"]: [int(x["pred"] == "tool_call")] for x in rows if x["correct"] == "tool_call"}
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="base,v3,v4"); ap.add_argument("--refs", default="base,v3"); ap.add_argument("--out", default="results/eval_v5/report.json")
    a = ap.parse_args(); models = a.models.split(","); D = {m: collect(m) for m in models}
    metrics = list(dict.fromkeys(k for m in models for k in D[m]))
    rep = {"means": {}, "paired": {}}
    print(f"{'metric':34s}" + "".join(f"{m:>10s}" for m in models))
    for k in metrics:
        row = {}
        for m in models:
            if k in D[m]: v = D[m][k]; row[m] = 100 * sum(sum(x) / len(x) for x in v.values()) / len(v)
        rep["means"][k] = row
        print(f"{k:34s}" + "".join(f"{row[m]:10.1f}" if m in row else f"{'-':>10s}" for m in models) + f"   n={len(next(iter(D[m][k] for m in models if k in D[m])))}")
    print("\npaired (B - A), 95% paired-bootstrap CI, exact McNemar on first seed")
    for ref in a.refs.split(","):
        for m in models:
            if m == ref: continue
            for k in metrics:
                if k in D[ref] and k in D[m]:
                    s = ST.paired(D[ref][k], D[m][k]); rep["paired"][f"{m}_vs_{ref}:{k}"] = s
                    if ":" not in k or k.startswith("heval:"): print(f"  {m} vs {ref}  {k:30s} {ST.fmt(s)}")
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(rep, open(ROOT / a.out, "w"), indent=1)
