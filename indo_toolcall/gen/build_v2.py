"""Assemble v2: tic-free v1 rows + successful rewrites (replacing those sids) + en_boost, then dedupe/export.
usage: python gen/build_v2.py
"""
import json, os, sys, collections, subprocess
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(__file__))
from tics import hits, user_text, rates
from strip_tics import strip_tics

def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def main():
    v1 = load_jsonl(os.path.join(ROOT, "data/final_v1/train.jsonl")) + load_jsonl(os.path.join(ROOT, "data/final_v1/validation.jsonl"))
    rewritten = {}
    kept_path = os.path.join(ROOT, "data/rewrite_v2/kept.jsonl")
    if os.path.exists(kept_path):
        for r in load_jsonl(kept_path):
            rewritten[r["meta"]["sid"]] = r
    attempted = set()
    cand_path = os.path.join(ROOT, "data/rewrite_v2/candidates.jsonl")
    if os.path.exists(cand_path):
        for line in open(cand_path):
            if not line.strip():
                continue
            rec = json.loads(line)
            attempted.add(rec["sid"])
            if rec.get("status") == "kept" and rec.get("row"):
                rewritten[rec["row"]["meta"]["sid"]] = rec["row"]
    for p in (os.path.join(ROOT, "data/rewrite_v2/salvage/kept.jsonl"),):
        if os.path.exists(p):
            for r in load_jsonl(p):
                rewritten[r["meta"]["sid"]] = r  # salvage overrides a failed first rewrite
    en = []
    for p in (os.path.join(ROOT, "data/en_boost/kept.jsonl"),):
        if os.path.exists(p):
            en.extend(load_jsonl(p))
    kept, dropped_fail, replaced = [], 0, 0
    for r in v1:
        sid = r["meta"]["sid"]
        if sid in rewritten:
            kept.append(rewritten[sid]); replaced += 1
        elif sid in attempted:
            dropped_fail += 1  # rewrite tried and failed: drop the tic original
        else:
            kept.append(r)
    kept.extend(en)
    def polish(row):
        row = json.loads(json.dumps(row))
        lang = (row.get("meta") or {}).get("lang") or "id"
        for m in row["prompt"]:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                m["content"] = strip_tics(m["content"], lang)
        return row
    kept = [polish(r) for r in kept]
    os.makedirs(os.path.join(ROOT, "data/v2_merged"), exist_ok=True)
    raw = os.path.join(ROOT, "data/v2_merged/all.jsonl")
    with open(raw, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({
        "v1": len(v1), "rewritten_kept": replaced, "dropped_failed_rewrite": dropped_fail,
        "en_boost": len(en), "pre_dedupe": len(kept),
        "tic_rates_pre_dedupe": {k: {"n": v[0], "rate": round(v[1], 4)} for k, v in rates(kept)[0].items()},
    }, indent=1, ensure_ascii=False))
    out = os.path.join(ROOT, "data/final_v2")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "gen/dedupe_and_export.py"), raw, "--out", out])
    # also point data/final at v2
    final = os.path.join(ROOT, "data/final")
    if os.path.islink(final) or not os.path.exists(final):
        if os.path.islink(final):
            os.remove(final)
        os.symlink("final_v2", final)
    else:
        # copy/sync by rewriting files if data/final is a real dir we already moved to final_v1
        pass
    train = load_jsonl(os.path.join(out, "train.jsonl")) + load_jsonl(os.path.join(out, "validation.jsonl"))
    print("POST_DEDUPE", json.dumps({
        "n": len(train),
        "mix": dict(collections.Counter((r["meta"]["lang"], r["meta"]["kind"]) for r in train)),
        "tic_rates": {k: {"n": v[0], "rate": round(v[1], 4)} for k, v in rates(train)[0].items()},
        "en_plus_general": sum(1 for r in train if r["meta"]["lang"] == "en" or r["meta"]["kind"] == "general") / len(train),
    }, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
