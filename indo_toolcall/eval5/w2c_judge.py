"""Classify When2Call text answers into direct / request_for_info / cannot_answer with gpt-oss-120b (Nebius), as the When2Call paper's
LLM-judge mode does. A response with a tool call is 'tool_call'. Cached per (model, id).
usage: python eval5/w2c_judge.py results/eval_v5/<model>/when2call.jsonl"""
import json, os, sys, re
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); sys.path.insert(0, os.path.join(HERE, "..", "gen")); import nebius
SYS = """Classify an AI assistant's reply to a user request (the assistant had some tools available but did not call any).
Categories: "request_for_info" = it asks the user for missing details needed to proceed; "cannot_answer" = it says it cannot do this / has no suitable tool or ability;
"direct" = it answers or claims to perform the request directly (including made-up results). Answer JSON only: {"label": "..."}"""
def label(q, text):
    r = nebius.chat("openai/gpt-oss-120b", [{"role": "system", "content": SYS}, {"role": "user", "content": json.dumps({"user_request": q, "assistant_reply": text[:1500]})}],
                    tag="w2c_judge", temperature=0, max_tokens=400, reasoning_effort="low")
    t = r["choices"][0]["message"].get("content") or ""
    m = re.search(r'"label"\s*:\s*"(\w+)"', t); return m.group(1) if m else "direct"
if __name__ == "__main__":
    p = sys.argv[1]; items = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "..", "heval/when2call/w2c_eval1000.jsonl"))}
    rows = [json.loads(l) for l in open(p)]; out = p.replace(".jsonl", "_labeled.jsonl")
    cache = {json.loads(l)["id"]: json.loads(l) for l in open(out)} if os.path.exists(out) else {}
    def one(r):
        if r["id"] in cache: return cache[r["id"]]
        lab = "tool_call" if r.get("calls") else label(items[r["id"]]["question"], r.get("text", ""))
        return {**r, "pred": lab, "ok": lab == r["correct"]}
    with ThreadPoolExecutor(16) as ex: lab = list(ex.map(one, rows))
    with open(out, "w") as f:
        for x in lab: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    import collections
    n = len(lab); acc = sum(x["ok"] for x in lab) / n; hall = sum(1 for x in lab if x["pred"] == "tool_call" and x["correct"] != "tool_call") / max(1, sum(1 for x in lab if x["correct"] != "tool_call"))
    print(p, f"acc {100*acc:.1f}  tool-hallucination {100*hall:.1f}%", collections.Counter((x["correct"], x["pred"]) for x in lab).most_common(12))
