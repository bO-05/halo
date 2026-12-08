"""Exact + MinHash near-duplicate dedupe of kept rows against the evals (heval, IDTC, TUGAS) and within train; export Halo SFT jsonl.
usage: python gen/dedupe_and_export.py data/pilot/kept.jsonl data/main/kept.jsonl --out data/final"""
import argparse, json, os, re, sys, zlib, collections, random
import numpy as np
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
P = (1 << 61) - 1; K = 64; BANDS, ROWS = 16, 4
rng = np.random.default_rng(12345); A = rng.integers(1, P, K, dtype=np.uint64); B = rng.integers(0, P, K, dtype=np.uint64)

def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()
def shingles(t, n=5):
    t = norm(t); return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}
def minhash(t):
    h = np.array([zlib.crc32(s.encode()) for s in shingles(t)], dtype=np.uint64)
    return ((np.outer(h, A) + B) % np.uint64(P)).min(axis=0)
def jacc_est(a, b): return float((a == b).mean())

def eval_texts():
    T = [json.loads(l)["prompt"] for l in open(os.path.join(ROOT, "heval", "eval_v1.jsonl"))]
    sys.path.insert(0, os.path.join(ROOT, "idtc")); from items import ITEMS
    T += [i[2] for i in ITEMS] + [i[3] for i in ITEMS]
    T += [t["prompt"] for t in json.load(open(os.path.join(ROOT, "tugas-benchmark", "eval", "datasets", "golden_id.json")))["tasks"]]
    import glob  # v3: also BFCL questions (all downloaded categories)
    for fp in glob.glob(os.path.join(ROOT, "bfcl", "BFCL_v4_*.json")):
        for l in open(fp):
            q = json.loads(l)["question"]
            T += [m["content"] for turn in q for m in turn if m.get("role") == "user"]
    w2 = os.path.join(ROOT, "heval", "when2call", "w2c_eval1000.jsonl")   # v4: When2Call eval questions
    if os.path.exists(w2): T += [json.loads(l)["question"] for l in open(w2)]
    for fn, key in [("ifeval541.jsonl", "prompt"), ("humaneval164.jsonl", "prompt"), ("mmlu300.jsonl", "question"), ("gsm8k150.jsonl", "question")]:  # v4b: general evals
        fp = os.path.join(ROOT, "heval", "regression", fn)
        if os.path.exists(fp): T += [json.loads(l)[key] for l in open(fp)]
    return T

def user_text(row): return " ".join(m["content"] for m in row["prompt"] if m["role"] == "user")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inputs", nargs="+"); ap.add_argument("--out", default="data/final")
    ap.add_argument("--eval_thr", type=float, default=0.5); ap.add_argument("--train_thr", type=float, default=0.8)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for f in a.inputs for l in open(f)]
    ev = eval_texts(); ev_norm = {norm(t) for t in ev}; ev_mh = [minhash(t) for t in ev]
    ev_buckets = collections.defaultdict(list)
    for i, m in enumerate(ev_mh):
        for b in range(BANDS): ev_buckets[(b, m[b * ROWS:(b + 1) * ROWS].tobytes())].append(i)
    stats = collections.Counter(); kept = []; seen_exact = set(); tr_buckets = collections.defaultdict(list); tr_mh = []
    for row in rows:
        u = user_text(row); nu = norm(u)
        if nu in ev_norm: stats["drop_exact_eval"] += 1; continue
        m = minhash(u)
        cands = {i for b in range(BANDS) for i in ev_buckets.get((b, m[b * ROWS:(b + 1) * ROWS].tobytes()), [])}
        if any(jacc_est(m, ev_mh[i]) >= a.eval_thr for i in cands): stats["drop_near_eval"] += 1; continue
        if nu in seen_exact: stats["drop_exact_train"] += 1; continue
        cands = {i for b in range(BANDS) for i in tr_buckets.get((b, m[b * ROWS:(b + 1) * ROWS].tobytes()), [])}
        if any(jacc_est(m, tr_mh[i]) >= a.train_thr for i in cands): stats["drop_near_train"] += 1; continue
        seen_exact.add(nu); idx = len(tr_mh); tr_mh.append(m)
        for b in range(BANDS): tr_buckets[(b, m[b * ROWS:(b + 1) * ROWS].tobytes())].append(idx)
        kept.append(row); stats["kept"] += 1
    random.Random(0).shuffle(kept)
    def wire(r):  # Arrow-safe: tool-call arguments and tool schemas as JSON text (Halo parses them back; see agent-docs/data/dataset-formats.md#tool-call-arguments)
        r = json.loads(json.dumps(r))
        for m in r["prompt"]:
            for c in m.get("tool_calls") or []:
                args = c["function"]["arguments"]
                if not isinstance(args, str):
                    c["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
        if not isinstance(r["tools"], str):
            r["tools"] = json.dumps(r["tools"], ensure_ascii=False)
        return r
    kept = [wire(r) for r in kept]
    n_test = max(50, len(kept) // 100)
    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        for r in kept[n_test:]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "validation.jsonl"), "w") as f:
        for r in kept[:n_test]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = collections.Counter((r["meta"]["lang"], r["meta"]["kind"]) for r in kept)
    rep = {"input_rows": len(rows), **stats, "train": len(kept) - n_test, "validation": n_test, "by_lang_kind": {f"{k[0]}/{k[1]}": v for k, v in meta.items()},
           "verdicts": dict(collections.Counter(r["meta"]["verdict"] for r in kept))}
    json.dump(rep, open(os.path.join(a.out, "dedupe_report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))
