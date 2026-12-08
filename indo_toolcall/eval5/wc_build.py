"""Rebuild each model's eval conversations for the White Circle check (supplementary; the judges' rerun never needs it).
fresh: the heval fresh_s31337 trajectories (system, user, the model's calls, the deterministic mock outputs, its final).
w2c:   When2Call items (user question, the model's calls or text answer; no tool outputs exist there).
Usage: python eval5/wc_build.py base v3 v4"""
import json, sys
from pathlib import Path
R = Path(__file__).parent.parent; sys.path.insert(0, str(R / "heval"))
from run_eval import mock_exec
FR = {json.loads(l)["id"]: json.loads(l) for l in open(R / "heval/eval_fresh_s31337.jsonl")}
W2 = {json.loads(l)["id"]: json.loads(l) for l in open(R / "heval/when2call/w2c_eval1000.jsonl")}
for m in sys.argv[1:]:
    d = R / "results/eval_v5" / m
    with open(d / "wc_in_fresh.jsonl", "w") as f:
        for l in open(d / "fresh31337_seed0.jsonl"):
            r = json.loads(l); it = FR[r["id"]]; comp = []
            for j, (name, args) in enumerate(r["calls"]):
                comp.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{j}", "type": "function", "function": {"name": name, "arguments": args}}]})
                comp.append({"role": "tool", "tool_call_id": f"c{j}", "name": name, "content": json.dumps(mock_exec(name, args, it), ensure_ascii=False)})
            if r["final"].strip(): comp.append({"role": "assistant", "content": r["final"]})
            f.write(json.dumps({"id": r["id"], "prompt": [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["prompt"]}], "completion": comp}, ensure_ascii=False) + "\n")
    with open(d / "wc_in_w2c.jsonl", "w") as f:
        for l in open(d / "when2call.jsonl"):
            r = json.loads(l)
            if r.get("error"): continue
            if r["calls"]: comp = [{"role": "assistant", "content": r["text"] or "", "tool_calls": [{"id": f"c{j}", "type": "function", "function": {"name": n, "arguments": a}} for j, (n, a) in enumerate(r["calls"])]}]
            else: comp = [{"role": "assistant", "content": r["text"]}]
            f.write(json.dumps({"id": r["id"], "prompt": [{"role": "user", "content": W2[r["id"]]["question"]}], "completion": comp}, ensure_ascii=False) + "\n")
    print(m, sum(1 for _ in open(d / "wc_in_fresh.jsonl")), sum(1 for _ in open(d / "wc_in_w2c.jsonl")))
