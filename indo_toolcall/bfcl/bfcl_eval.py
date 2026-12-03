"""Minimal BFCL (v4 data, Apache-2.0) AST evaluator over an OpenAI-compatible endpoint with native tool calls.
Categories: simple_python, multiple, parallel, parallel_multiple (AST match vs possible_answer), irrelevance (no call = correct)."""
import json, re, random, urllib.request
from pathlib import Path
HERE = Path(__file__).parent
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "any": "string", "int": "integer", "bool": "boolean", "str": "string"}
def fix(x):
    if isinstance(x, dict): return {k: (TYPE_MAP.get(v, v) if k == "type" and isinstance(v, str) else fix(v)) for k, v in x.items() if not (k == "required" and v is None)}
    if isinstance(x, list): return [fix(v) for v in x]
    return x
def safe(n): return re.sub(r"[^A-Za-z0-9_\-]", "_", n)
def load(cat, n, seed=0):
    qs = [json.loads(l) for l in open(HERE / f"BFCL_v4_{cat}.json")]
    ans = {}
    if (HERE / f"ans_{cat}.json").exists():
        ans = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(HERE / f"ans_{cat}.json")}
    random.Random(seed).shuffle(qs)
    return [(q, ans.get(q["id"])) for q in qs[:n]]
def norm_s(s): return re.sub(r"[ ,./\-_*^]", "", str(s)).lower().replace("'", '"')
def val_ok(got, allowed):
    for a in allowed:
        if a == "" : continue
        if isinstance(a, bool) or isinstance(got, bool):
            if got == a: return True; continue
        if isinstance(a, (int, float)) and isinstance(got, (int, float)):
            if abs(float(a) - float(got)) < 1e-9: return True; continue
        if isinstance(a, str) and isinstance(got, str):
            if norm_s(a) == norm_s(got): return True; continue
        if isinstance(a, list) and isinstance(got, list):
            if len(a) == len(got) and all(val_ok(g, [x]) for g, x in zip(got, a)): return True; continue
        if isinstance(a, dict) and isinstance(got, dict):
            if set(got) <= set(a) and all(val_ok(got[k], v if isinstance(v, list) else [v]) for k, v in got.items()) and \
               all(k in got for k, v in a.items() if isinstance(v, list) and "" not in v): return True; continue
        if isinstance(a, (int, float)) and isinstance(got, str):
            try:
                if abs(float(got) - float(a)) < 1e-9: return True
            except Exception: pass
    return False
def call_ok(call, gt):
    (fname, params), = gt.items()
    if safe(call[0]) != safe(fname): return False
    args = call[1]
    for k in args:
        if k not in params: return False
    for k, allowed in params.items():
        if k not in args:
            if "" not in allowed: return False
        elif not val_ok(args[k], allowed): return False
    return True
def match(calls, gts):
    if len(calls) != len(gts): return False
    used = set()
    for gt in gts:
        hit = next((i for i, c in enumerate(calls) if i not in used and call_ok(c, gt)), None)
        if hit is None: return False
        used.add(hit)
    return True
def ask(base, model, q, timeout=120):
    tools = [{"type": "function", "function": {"name": safe(f["name"]), "description": f.get("description", "")[:1000], "parameters": fix(f["parameters"])}} for f in q["function"]]
    msgs = q["question"][0]
    body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": "auto", "temperature": 0, "max_tokens": 800}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]
    out = []
    for c in m.get("tool_calls") or []:
        try: a = json.loads(c["function"]["arguments"] or "{}")
        except Exception: a = None
        out.append((c["function"]["name"], a if isinstance(a, dict) else {}))
    return out, (m.get("content") or "")[:300]
def run_item(base, model, cat, q, gt):
    try: calls, text = ask(base, model, q)
    except Exception as e: return {"id": q["id"], "cat": cat, "ok": False, "error": f"API_ERROR {e}"[:200]}
    ok = (len(calls) == 0) if cat in ("irrelevance",) else match(calls, gt)
    return {"id": q["id"], "cat": cat, "ok": ok, "calls": calls, "text": text if not calls else "", "gt": gt}
