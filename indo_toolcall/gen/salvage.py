"""Re-check rewrite rejects after a deterministic tic strip (no second writer call).
usage: python gen/salvage.py --out data/rewrite_v2/salvage
"""
import argparse, json, os, sys, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "idkit"))
import nebius, tools as TL, rewrite
from generate import verify, run_checker, judge, build_row
from tics import hits
from strip_tics import strip_preserving_must
from score import score_item

LISTED = {"asap", "plis", "sih", "btw", "bapak_ibu", "dong"}

def process(pack, user, assistant):
    spec = pack["spec"]
    user = strip_preserving_must(user, pack["must"], pack["lang"])
    if pack["kind"] == "notool" and assistant:
        assistant = strip_preserving_must(assistant, [], pack["lang"])
    out = {"sid": pack["sid"], "old_user": pack["old_user"], "user": user, "assistant": assistant,
           "kind": pack["kind"], "lang": pack["lang"]}
    v = verify(spec, user)
    if pack["kind"] == "notool" and not (assistant or "").strip():
        v = v or "no_assistant"
    tic = hits(user, pack["lang"])
    extra = LISTED | ({"please_id", "gmn"} if pack["lang"] == "id" else set())
    if set(tic) & extra:
        v = v or "tics_remain:" + ",".join(tic)
    if pack["kind"] == "notool" and hits(assistant, pack["lang"]):
        v = v or "assistant_tics"
    if v:
        out.update(status="rejected_verifier", reason=v); return out
    out["system"] = pack["system"]
    calls, final = run_checker(spec, pack["system"], user)
    out["checker_calls"] = calls
    item = {"expected": [(c["tool"], c["spec"]) for c in spec["calls"]]}
    sc = score_item(item, calls, 0, final or "x")
    if sc["success"]:
        out.update(status="kept", verdict="checker_agrees")
    elif pack["kind"] == "notool":
        out.update(status="rejected_checker", reason="checker_called_tool")
    else:
        j = judge(spec, pack["system"], user, spec["calls"], calls)
        out["judge"] = j
        out.update(status="kept" if j.get("proposed_correct") is True else "rejected_judge",
                   verdict="judge_" + str(j.get("proposed_correct")))
    if out["status"] == "kept":
        fake = {**spec, "kind": pack["kind"], "calls": spec["calls"], "contact": spec.get("contact"), "tools": pack["tools_names"]}
        out["row"] = {"prompt": build_row(fake, pack["system"], user, assistant),
                      "tools": [TL.T[t] for t in pack["tools_names"]],
                      "meta": {**pack["meta"], "writer": "salvage-strip", "verdict": out["verdict"],
                               "rewritten": True, "old_tics": pack["old_tics"]}}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/rewrite_v2/salvage")
    ap.add_argument("--src", default="data/rewrite_v2/candidates.jsonl"); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    idx = rewrite.load_index(); v1 = {r["meta"]["sid"]: r for r in rewrite.load_final()}
    todo, seen = [], set()
    done_path = os.path.join(a.out, "candidates.jsonl")
    done = {json.loads(l)["sid"] for l in open(done_path)} if os.path.exists(done_path) else set()
    for line in open(a.src):
        rec = json.loads(line)
        if rec.get("status") == "kept" or rec["sid"] in done or rec["sid"] in seen:
            continue
        if rec.get("status") not in ("rejected_verifier", "rejected_judge", "rejected_checker", "error"):
            continue
        seen.add(rec["sid"])
        pack = rewrite.pack(v1[rec["sid"]], idx[rec["sid"]])
        todo.append((pack, rec.get("user") or pack["old_user"], rec.get("assistant") or pack["old_assistant"]))
    print(f"salvage todo {len(todo)} already {len(done)} spent ${nebius.total():.3f}", flush=True)
    stats = collections.Counter()
    def one(item):
        pack, user, asst = item
        try:
            return process(pack, user, asst)
        except nebius.BudgetExceeded:
            raise
        except Exception as e:
            return {"sid": pack["sid"], "status": "error", "reason": str(e)[:240]}
    with ThreadPoolExecutor(a.workers) as ex, open(done_path, "a") as f:
        try:
            for rec in ex.map(one, todo):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); stats[rec["status"]] += 1
                f.flush()
                if sum(stats.values()) % 200 == 0:
                    print(dict(stats), f"${nebius.total():.3f}", flush=True)
        except nebius.BudgetExceeded as e:
            print("BUDGET STOP", e, flush=True)
    with open(os.path.join(a.out, "kept.jsonl"), "w") as g:
        # include previous salvaged kept too
        for line in open(done_path):
            rec = json.loads(line)
            if rec.get("status") == "kept" and rec.get("row"):
                g.write(json.dumps(rec["row"], ensure_ascii=False) + "\n")
    print("final", dict(stats), f"spent ${nebius.total():.3f}", flush=True)
    json.dump({"stats": dict(stats), "spent": nebius.total(), "done": True}, open(os.path.join(a.out, "progress.json"), "w"))
