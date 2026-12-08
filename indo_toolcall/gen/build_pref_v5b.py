"""v5b preference pairs on held-out decision points, sampled from the leading mix (n=8, T=1.0) plus base failures:
 D1 verified tool trajectories (call / args / text), D2 When2Call train abstain/ask (gold = neutral rewrite; a tool call is wrong),
 D3 IFEval-like train prompts (chosen = a sample passing every constraint, rejected = one that fails), D4 sparse tool outputs (White Circle labels, added by the orchestrator).
Usage: python gen/build_pref_v5b.py <policy model> <extra rejected model>"""
import json, os, sys, random, collections
sys.path.insert(0, os.path.dirname(__file__)); from build_pref_v5 import judge, to_msg
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, "eval5/ifeval_lib"))
def load(p): return {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(R, p))} if os.path.exists(os.path.join(R, p)) else {}
pol, extra = sys.argv[1], sys.argv[2]; rng = random.Random(46); out = []; st = collections.Counter(); acc = collections.Counter()
def uniq(xs):
    seen, o = set(), []
    for x, why in xs:
        k = json.dumps(to_msg(x), sort_keys=True, ensure_ascii=False)
        if k not in seen: seen.add(k); o.append((x, why))
    return o
for dfile, sfile in [("heval/pref/decisions_v5.jsonl", "prefsamples_n8_decisions_v5.jsonl"), ("heval/pref/decisions_w2c.jsonl", "prefsamples_n8_decisions_w2c.jsonl")]:
    D = load(dfile); S = load(f"results/eval_v5/{pol}/{sfile}"); B = load(f"results/eval_v5/{extra}/{sfile}")
    for did, d in D.items():
        bad = []
        for src, SS, k in [("policy", S, 2), (extra, B, 1)]:
            s = SS.get(did)
            if not s or not s["samples"]: continue
            v = [(x, judge(d, x)) for x in s["samples"] if x.get("finish") != "length"]
            if src == "policy": acc[d["src"]] += sum(ok for _, (ok, _) in v); acc[d["src"] + "_n"] += len(v)
            b = uniq([(x, why) for x, (ok, why) in v if not ok]); rng.shuffle(b); bad += [(x, why, src) for x, why in b[:k]]
        for x, why, src in bad:
            st[f"{d['src']}:{why}:{src}"] += 1
            out.append({"id": f"{did}_{len(out)}", "prompt": d["prefix"], "chosen": [d["gold"]], "rejected": [to_msg(x)], "tools": d["tools"],
                        "meta": {"src": d["src"], "family": d["family"], "lang": d["lang"], "reason": why, "rejected_from": src, "wc_check_chosen": True}})
import lm_utils as U
D = load("heval/pref/decisions_ifl.jsonl"); S = load(f"results/eval_v5/{pol}/prefsamples_n4_decisions_ifl.jsonl")
for did, s in S.items():
    d = D[did]; good, bad = [], []
    for x in s["samples"]:
        if x.get("finish") != "stop" or not x["content"].strip(): continue
        try: ok = bool(U.process_results(d["check"]["doc"], [x["content"]])["prompt_level_strict_acc"])
        except Exception: continue
        (good if ok else bad).append(x)
    acc["ifl"] += len(good); acc["ifl_n"] += len(good) + len(bad)
    for g, b in list(zip(good, bad))[:2]:
        st["ifl:constraint_fail:policy"] += 1
        out.append({"id": f"{did}_{len(out)}", "prompt": d["prefix"], "chosen": [to_msg(g)], "rejected": [to_msg(b)], "tools": [],
                    "meta": {"src": "ifl", "family": "ifeval_like", "lang": "en", "reason": "ifeval_constraint_fail", "rejected_from": "policy", "wc_check_chosen": False}})
p = os.path.join(R, "data/v5_pref/pairs_raw_v5b.jsonl"); os.makedirs(os.path.dirname(p), exist_ok=True)
with open(p, "w") as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(json.dumps({"pairs": len(out), "by": dict(st), "policy_acc": {k: round(acc[k] / acc[k + "_n"], 3) for k in ["gen", "irrel", "w2c", "ifl"] if acc[k + "_n"]}}))
