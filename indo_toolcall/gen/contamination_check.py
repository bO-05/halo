"""Contamination report: exact + MinHash near-duplicate overlap between a training file and every eval set we use
(heval, IDTC, TUGAS, BFCL, optional extra jsonl such as a fresh-seed heval). Same normalisation / shingles / thresholds as
dedupe_and_export.py (5-char shingles, 64 hashes, eval threshold 0.5 estimated Jaccard) but compares against EVERY train row (no LSH).
usage: python gen/contamination_check.py --train /path/train.jsonl [--extra heval_fresh.jsonl ...] --out data/contamination_report.json"""
import argparse, json, os, sys, collections, glob
sys.path.insert(0, os.path.dirname(__file__))
import dedupe_and_export as D

def prompts_of(path):
    out = []
    for l in open(path):
        r = json.loads(l); out.append(r["prompt"] if isinstance(r["prompt"], str) else D.user_text(r))
    return out

def sets():
    root = D.ROOT; S = {}
    S["heval_v1"] = [json.loads(l)["prompt"] for l in open(os.path.join(root, "heval", "eval_v1.jsonl"))]
    sys.path.insert(0, os.path.join(root, "idtc")); from items import ITEMS
    S["idtc"] = [i[2] for i in ITEMS] + [i[3] for i in ITEMS]
    S["tugas"] = [t["prompt"] for t in json.load(open(os.path.join(root, "third_party", "tugas-benchmark", "eval", "datasets", "golden_id.json")))["tasks"]]
    b = []
    for fp in glob.glob(os.path.join(root, "bfcl", "BFCL_v4_*.json")):
        for l in open(fp):
            b += [m["content"] for turn in json.loads(l)["question"] for m in turn if m.get("role") == "user"]
    S["bfcl_v4_subset_files"] = b
    for k in ("mmlu300", "gsm8k150"):
        S[k] = [json.loads(l)["question"] for l in open(os.path.join(root, "heval", "regression", k + ".jsonl"))]
    return S

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default="data/contamination_report.json"); ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.train)]
    tr = [D.user_text(r) for r in rows]
    import numpy as np
    tr_norm = collections.defaultdict(list)
    for i, t in enumerate(tr): tr_norm[D.norm(t)].append(i)
    tr_mh = [D.minhash(t) for t in tr]
    M = np.array(tr_mh)  # brute force over ALL train rows (the LSH used at dedupe time misses ~36% of pairs at J=0.5)
    S = sets()
    for p in a.extra:
        S["extra:" + os.path.basename(p)] = [json.loads(l)["prompt"] for l in open(p)]
    rep = {"train_rows": len(rows), "threshold": a.thr, "sets": {}}
    for name, texts in S.items():
        ex = near = 0; examples = []
        for t in texts:
            if D.norm(t) in tr_norm: ex += 1; examples.append({"kind": "exact", "eval": t[:120]}); continue
            m = D.minhash(t); sims = (M == m).mean(axis=1); i = int(sims.argmax()); best = (float(sims[i]), i)
            if best[0] >= a.thr: near += 1; examples.append({"kind": "near", "jaccard_est": round(best[0], 2), "eval": t[:120], "train": tr[best[1]][:120]})
        rep["sets"][name] = {"n_eval_prompts": len(texts), "exact_dups_in_train": ex, "near_dups_in_train": near, "examples": examples[:5]}
    # tool-name overlap: eval-only tools must not appear in training tool lists
    sys.path.insert(0, os.path.join(D.ROOT, "idkit")); import tools as TL
    used = collections.Counter()
    for r in rows:
        for t in json.loads(r["tools"]): used[t["function"]["name"]] += 1
    rep["eval_only_tools_present_in_train"] = {k: used[k] for k in TL.EVAL_ONLY if used[k]}
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: {x: y for x, y in v.items() if x != "examples"} for k, v in rep["sets"].items()}, indent=1), rep["eval_only_tools_present_in_train"])
