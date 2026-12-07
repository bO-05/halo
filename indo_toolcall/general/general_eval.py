"""Two extra general checks for run_suite.py, both judge-free and stdlib-only (they run in the plain Halo images).

ifeval     387 of the 541 IFEval prompts (google/IFEval, Apache-2.0). The official checkers are vendored in ifeval_lite/
           (from lm-evaluation-harness). We leave out the 154 prompts whose instructions need nltk's sentence splitter
           or langdetect (response_language, number_sentences, english_capital, english_lowercase, capital_word_frequency),
           because neither library is in the Halo images. Metrics: prompt-level and instruction-level accuracy, strict and loose.
when2call  The 300-item generative test split of When2Call (nvidia/When2Call, CC-BY-4.0, NAACL 2025): 100 items where a tool
           should be called, 100 where information is missing, and 100 where no offered tool can answer.
           We score only what needs no judge model:
             w2c_acc         right decision to call or not call
             tool_halluc     share of the 200 no-call items where the model still called a tool (lower is better)
             call_rate       share of the 100 tool items with at least one call
             call_name_ok    share of those 100 that call the target tool
           The paper's LLM-judged split of the no-call answers (ask vs. refuse vs. answer directly) is not reproduced.
"""
import json, re, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent

def _post(base, body, timeout=300):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]

def _read_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []

def _run(out_dir, fname, items, fn, workers, chunk=100):
    outp = Path(out_dir) / fname
    done = {r["id"] for r in _read_jsonl(outp) if not str(r.get("error", "")).startswith("API_ERROR")}
    todo = [it for it in items if it["id"] not in done]
    for i in range(0, len(todo), chunk):
        with ThreadPoolExecutor(workers) as ex: rows = list(ex.map(fn, todo[i:i + chunk]))
        with open(outp, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"  {fname}: {len(done) + i + len(rows)}/{len(items)}", flush=True)

def ifeval_phase(a, name, out_dir):
    from ifeval_lite import utils as U
    items = [{**d, "id": d["key"]} for d in _read_jsonl(HERE / "ifeval_subset.jsonl")][: a.limit or None]
    def one(d):
        try: text = (_post(a.base_url, {"model": name, "temperature": 0, "max_tokens": 1280, "messages": [{"role": "user", "content": d["prompt"]}]}).get("content") or "")
        except Exception as e: return {"id": d["id"], "error": f"API_ERROR {e}"[:200]}
        r = U.process_results(d, [text])
        return {"id": d["id"], "ids": d["instruction_id_list"], "strict": r["prompt_level_strict_acc"], "loose": r["prompt_level_loose_acc"],
                "inst_strict": r["inst_level_strict_acc"], "inst_loose": r["inst_level_loose_acc"], "out": text[:600]}
    _run(out_dir, "ifeval.jsonl", items, one, a.workers)

TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "any": "string", "int": "integer", "bool": "boolean", "str": "string"}
def _fix(x):
    if isinstance(x, dict): return {k: (TYPE_MAP.get(v, v) if k == "type" and isinstance(v, str) else _fix(v)) for k, v in x.items() if not (k == "required" and v is None)}
    if isinstance(x, list): return [_fix(v) for v in x]
    return x
def _safe(n): return re.sub(r"[^A-Za-z0-9_\-]", "_", n)

def when2call_phase(a, name, out_dir):
    items = [{**d, "id": d["uuid"]} for d in _read_jsonl(HERE / "when2call_test.jsonl")][: a.limit or None]
    def one(d):
        fns = [json.loads(t) if isinstance(t, str) else t for t in d["tools"]]
        tools = [{"type": "function", "function": {"name": _safe(f["name"]), "description": f.get("description", "")[:1000], "parameters": _fix(f.get("parameters") or {"type": "object", "properties": {}})}} for f in fns]
        body = {"model": name, "temperature": 0, "max_tokens": 600, "messages": [{"role": "user", "content": d["question"]}]}
        if tools: body.update(tools=tools, tool_choice="auto")   # some servers reject an empty tools array
        try: m = _post(a.base_url, body)
        except Exception as e: return {"id": d["id"], "error": f"API_ERROR {e}"[:200]}
        calls = [c["function"]["name"] for c in (m.get("tool_calls") or [])]
        tgt = d.get("target_tool")
        tgt_name = _safe(json.loads(tgt)["name"]) if isinstance(tgt, str) and tgt.strip().startswith("{") else (_safe(tgt) if tgt else None)
        gold_call = d["correct_answer"] == "tool_call"
        return {"id": d["id"], "gold": d["correct_answer"], "calls": calls, "called": bool(calls), "ok": bool(calls) == gold_call,
                "name_ok": bool(gold_call and tgt_name and tgt_name in calls), "text": (m.get("content") or "")[:300]}
    _run(out_dir, "when2call.jsonl", items, one, a.workers)

def summarize(model_dir):
    """Metrics for compare.py; {} for a phase that did not run."""
    d = Path(model_dir); out = {}
    rows = [r for r in _read_jsonl(d / "ifeval.jsonl") if "strict" in r]
    if rows:
        inst_s = [x for r in rows for x in r["inst_strict"]]; inst_l = [x for r in rows for x in r["inst_loose"]]
        out["ifeval"] = {"n": len(rows), "prompt_strict": sum(r["strict"] for r in rows) / len(rows), "prompt_loose": sum(r["loose"] for r in rows) / len(rows),
                         "inst_strict": sum(inst_s) / len(inst_s), "inst_loose": sum(inst_l) / len(inst_l)}
    rows = [r for r in _read_jsonl(d / "when2call.jsonl") if "ok" in r]
    if rows:
        tc = [r for r in rows if r["gold"] == "tool_call"]; nc = [r for r in rows if r["gold"] != "tool_call"]
        out["when2call"] = {"n": len(rows), "w2c_acc": sum(r["ok"] for r in rows) / len(rows),
                            "tool_halluc": sum(r["called"] for r in nc) / max(1, len(nc)),
                            "call_rate": sum(r["called"] for r in tc) / max(1, len(tc)),
                            "call_name_ok": sum(r["name_ok"] for r in tc) / max(1, len(tc))}
    return out
