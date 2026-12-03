"""Score a model on the held-out eval via an OpenAI-compatible endpoint (vLLM / llama.cpp / any).
usage: python heval/run_eval.py --model M --base http://127.0.0.1:8000/v1 --data heval/eval_v1.jsonl --out results/x.json [--n 160 --seed 0 --temperature 0 --sample_seed 1]
Multi-step: mock tools are executed deterministically (lookup_contact returns the item's contact record), up to 5 model turns."""
import argparse, json, re, sys, os, time, random, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "idkit"))
import tools as TL
from score import score_item, summarize

def mock_exec(name, args, item):
    c = item.get("contact")
    if name == "lookup_contact":
        if c and c["name"].lower() in str(args.get("name", "")).lower(): return c
        return {"error": "contact not found"}
    return {"status": "success", "tool": name}

def post(base, body, timeout):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json",
          **({"authorization": "Bearer " + os.environ["EVAL_API_KEY"]} if os.environ.get("EVAL_API_KEY") else {})})
    return json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]

def run_item(item, a):
    msgs = [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}]
    tools = [TL.T[t] for t in item["tools"]]; calls, invalid, final = [], 0, ""
    try:
        for step in range(5):
            body = {"model": a.model, "messages": msgs, "tools": tools, "tool_choice": "auto", "temperature": a.temperature, "max_tokens": 700}
            if a.sample_seed is not None: body["seed"] = a.sample_seed
            m = post(a.base, body, a.timeout)
            tc = m.get("tool_calls") or []
            if not tc:
                final = m.get("content") or ""
                if re.search(r"<tool_call>", final): invalid += 1
                break
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tc})
            for c in tc:
                try: args = json.loads(c["function"].get("arguments") or "{}"); ok = isinstance(args, dict)
                except Exception: ok = False
                if not ok: invalid += 1; args = {}
                else: calls.append([c["function"]["name"], args])
                msgs.append({"role": "tool", "tool_call_id": c.get("id", "x"), "content": json.dumps(mock_exec(c["function"]["name"], args, item), ensure_ascii=False)})
    except Exception as e:
        final = f"API_ERROR {e}"
    r = score_item(item, calls, invalid, final)
    r.update(id=item["id"], slice=item["slice"], tags=item["tags"], prompt=item["prompt"], calls=calls, final=final[:300], expected=item["expected"])
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--base", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "eval_v1.jsonl")); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="stratified subsample size (0 = all)"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--sample_seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.data)]
    if a.n and a.n < len(items):
        r = random.Random(a.seed); by = collections.defaultdict(list)
        for it in items: by[it["slice"]].append(it)
        items = [it for s, L in by.items() for it in r.sample(L, max(1, round(a.n * len(L) / len(items))))]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex: rows = list(ex.map(lambda it: run_item(it, a), items))
    for x in rows: print(x["id"], "OK " if x["success"] else "ERR", x["error"] or "", json.dumps(x["calls"], ensure_ascii=False)[:150], flush=True)
    out = {"model": a.model, "n": len(rows), "seconds": round(time.time() - t0), "summary": summarize(rows), "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out["summary"]["overall"], indent=1)); print({k: v["task_success"] for k, v in out["summary"]["by_slice"].items()})
