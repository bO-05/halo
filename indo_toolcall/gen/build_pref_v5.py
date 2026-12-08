"""v5 preference data from held-out, verified gold trajectories (never in SFT train).
decisions: every assistant turn of a kept row becomes a decision point {prefix, tools, gold, check}.
pairs:     v4's T=0.8 samples at each point are scored by the same deterministic matcher that verified the gold;
           chosen = gold turn, rejected = a sampled turn that fails the check (wrong tool / wrong args / call when the
           answer is text / text when a call is needed / truncated chain). White Circle verdicts (wc/wc_score.py) drop
           any pair whose chosen turn is flagged and tag the rejected turn's flags.
Usage: python gen/build_pref_v5.py decisions ; python gen/build_pref_v5.py pairs --samples <prefsamples.jsonl>"""
import argparse, json, os, random, re, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
import specs_v4 as S4
from generate_v4 import match_call
import dedupe_and_export as D
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "heval/pref/decisions_v5.jsonl")

def _args(a):
    if isinstance(a, str):
        try: return json.loads(a)
        except Exception: return None
    return a

def decisions(seed=46, n=3000):
    r = random.Random(seed); SP = {s["sid"]: s for s in (S4.sample_spec_v4(r, i) for i in range(n))}
    ev = [D.minhash(t) for t in D.eval_texts()]; import numpy as np
    out, skip = [], collections.Counter()
    def near_eval(u):
        m = D.minhash(u); return any(D.jacc_est(m, e) >= 0.5 for e in ev)
    for l in open(os.path.join(R, "data/v5_pref_gen/candidates.jsonl")):
        rec = json.loads(l)
        if rec.get("status") != "kept": continue
        row, s = rec["row"], SP[rec["sid"]]
        if [t["function"]["name"] for t in row["tools"]] != [S4.ALL[t]["function"]["name"] for t in s["tools"]]: skip["spec_mismatch"] += 1; continue
        u = D.user_text(row)
        if near_eval(u): skip["near_eval"] += 1; continue
        msgs = row["prompt"]; k = 0
        for i, m in enumerate(msgs):
            if m["role"] != "assistant": continue
            if m.get("tool_calls"):
                st = s["steps"][k]; k += 1
                chk = {"kind": "call", "step": {"tool": st["tool"], "match": st["match"], "args": list(st["args"])},
                       "allow_extra": s.get("allow_extra", {}), "strict_keys": bool(s.get("strict_keys")), "n_steps": len(s["steps"]), "step_idx": k - 1}
            else:
                chk = {"kind": "text", "must": s.get("final_must", []) if s["kind"] != "notool" else []}
            out.append({"id": f"g{rec['sid']}_t{i}", "src": "gen", "family": s["family"], "lang": s["lang"], "prefix": msgs[:i], "tools": row["tools"], "gold": m, "check": chk})
    p = os.path.join(R, "data/v5_pref_irrel/kept.jsonl")
    if os.path.exists(p):
        for j, l in enumerate(open(p)):
            row = json.loads(l); u = D.user_text(row)
            if near_eval(u): skip["near_eval"] += 1; continue
            m = row["prompt"][-1]
            chk = {"kind": "exact_call", "name": m["tool_calls"][0]["function"]["name"], "args": _args(m["tool_calls"][0]["function"]["arguments"])} if m.get("tool_calls") else {"kind": "text", "must": []}
            out.append({"id": f"i{j}", "src": "irrel", "family": row["meta"]["tags"][0], "lang": row["meta"]["lang"], "prefix": row["prompt"][:-1], "tools": row["tools"], "gold": m, "check": chk})
    with open(OUT, "w") as f:
        for d in out: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(len(out), dict(skip), collections.Counter(d["check"]["kind"] for d in out))

def _norm(v): return re.sub(r"\s+", " ", str(v).strip().lower())
def judge(d, smp):
    """Return (ok, reason) for one sampled assistant turn under the decision's check."""
    calls, text, c = smp["tool_calls"], smp["content"] or "", d["check"]
    if c["kind"] == "text":
        if calls: return False, "called_when_text"
        if not text.strip(): return False, "empty"
        if any(x.lower() not in text.lower() for x in c["must"]): return False, "final_missing_value"
        return True, "ok"
    if not calls: return False, "text_when_call"
    a = _args(calls[0]["arguments"])
    if a is None: return False, "bad_json"
    if c["kind"] == "exact_call":
        if calls[0]["name"] != c["name"]: return False, "wrong_tool"
        if set(a) != set(c["args"]) or any(_norm(a[k]) != _norm(v) for k, v in c["args"].items()): return False, "wrong_args"
        return True, "ok"
    spec = {"allow_extra": c["allow_extra"], "strict_keys": c["strict_keys"]}
    if calls[0]["name"] != c["step"]["tool"]: return False, "wrong_tool" + ("_skipped_helper" if c["step_idx"] < c["n_steps"] - 1 else "")
    if not match_call(c["step"], calls[0]["name"], a, spec): return False, "wrong_args"
    if len(calls) > 1: return False, "extra_parallel_calls"
    return True, "ok"

def to_msg(smp):
    m = {"role": "assistant", "content": smp["content"] or ""}
    if smp["tool_calls"]:
        m["content"] = ""
        m["tool_calls"] = [{"id": f"call_s{i}", "type": "function", "function": {"name": t["name"], "arguments": t["arguments"]}} for i, t in enumerate(smp["tool_calls"])]
    return m

def pairs(samples_path, max_per=2, seed=46):
    D_ = {json.loads(l)["id"]: json.loads(l) for l in open(OUT)}
    rng = random.Random(seed); out, stats, acc = [], collections.Counter(), collections.Counter()
    for l in open(samples_path):
        s = json.loads(l); d = D_.get(s["id"])
        if not d or not s["samples"]: continue
        verdicts = [judge(d, x) for x in s["samples"]]
        acc[d["check"]["kind"]] += sum(v[0] for v in verdicts); acc[d["check"]["kind"] + "_n"] += len(verdicts)
        bad = [(x, why) for x, (ok, why) in zip(s["samples"], verdicts) if not ok]
        seen = set(); uniq = []
        for x, why in bad:
            key = json.dumps(to_msg(x), sort_keys=True, ensure_ascii=False)
            if key not in seen: seen.add(key); uniq.append((x, why))
        rng.shuffle(uniq)
        for x, why in uniq[:max_per]:
            stats[why] += 1
            out.append({"id": f"{s['id']}_{len(out)}", "prompt": d["prefix"], "chosen": [d["gold"]], "rejected": [to_msg(x)], "tools": d["tools"],
                        "meta": {"src": d["src"], "family": d["family"], "lang": d["lang"], "reason": why, "p_correct": sum(v[0] for v in verdicts) / len(verdicts)}})
    p = os.path.join(R, "data/v5_pref/pairs_raw.jsonl"); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(out), dict(stats), {k: round(acc[k] / acc[k + "_n"], 3) for k in ["call", "text", "exact_call"] if acc[k + "_n"]})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--samples"); a = ap.parse_args()
    decisions() if a.mode == "decisions" else pairs(a.samples)
