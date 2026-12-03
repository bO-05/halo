"""Offline single-turn tool-calling eval (IDTC v0) against an OpenAI-compatible server.
usage: python run_idtc.py --model NAME --base http://127.0.0.1:8081/v1 --lang id,en --out results/x.json
"""
import argparse, json, re, time, sys, urllib.request, collections
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tools import SYSTEM, TOOLS
from items import ITEMS
SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

def norm(s): return re.sub(r"\s+", " ", str(s).strip().lower())
def digits(s): return re.sub(r"\D", "", str(s))
def as_num(v):
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)): return float(v)
    s = str(v).strip()
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None
def norm_time(v):
    m = re.fullmatch(r"(\d{1,2})[:.](\d{2})(:00)?", str(v).strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else norm(v)

def arg_ok(key, exp, got):
    if isinstance(exp, list): return any(arg_ok(key, e, got) for e in exp)
    if isinstance(exp, (int, float)):
        n = as_num(got); return n is not None and abs(n - exp) < 1e-6
    if isinstance(exp, str) and exp.startswith("~"):
        return any(tok in norm(got) for tok in exp[1:].split("|"))
    if key in ("account_number", "customer_id", "phone_number"):
        return digits(got) == exp and not str(got).strip().startswith("+")
    if key in ("time", "scheduled_time"): return norm_time(got) == exp
    return norm(got) == norm(exp)

def call(base, model, prompt, timeout, extra):
    body = {"model": model, "temperature": 0, "max_tokens": 600,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "tools": TOOLS, "tool_choice": "auto", **extra}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]

def score(expected, msg):
    raw_calls = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    calls, invalid = [], 0
    for c in raw_calls:
        try: calls.append((c["function"]["name"], json.loads(c["function"].get("arguments") or "{}")))
        except Exception: invalid += 1
    # unparsed tool-call markup left in content counts as an invalid call
    if not raw_calls and re.search(r"<tool_call>|\"name\"\s*:\s*\"(%s)\"" % "|".join(SCHEMA), content): invalid += 1
    r = {"n_calls": len(calls), "invalid": invalid, "calls": calls, "content": content[:300]}
    if not expected:
        r.update(kind="no_tool", success=(not calls and not invalid and bool(content.strip())),
                 error=None if (not calls and not invalid) else "SPURIOUS_CALL")
        return r
    etool, eargs = expected[0]
    r["kind"] = "tool"
    r["emitted_valid"] = bool(calls)
    match = [a for n, a in calls if n == etool]
    r["tool_ok"] = bool(match)
    got = match[0] if match else {}
    per = {k: (k in got and arg_ok(k, v, got[k])) for k, v in eargs.items()}
    r["args"] = per; r["got_args"] = got
    r["fields_ok"] = sum(per.values()); r["fields_n"] = len(per)
    # precision side: scored fields the model filled (wrong or right) vs right
    r["fields_filled"] = sum(1 for k in eargs if k in got)
    wrong_extra = [n for n, _ in calls if n != etool]
    r["success"] = bool(match) and all(per.values()) and not wrong_extra and not invalid
    if invalid and not calls: r["error"] = "INVALID_CALL"
    elif not calls: r["error"] = "NO_CALL"
    elif not match: r["error"] = "WRONG_TOOL"
    elif not all(per.values()): r["error"] = "BAD_ARGS"
    elif wrong_extra: r["error"] = "EXTRA_TOOL"
    else: r["error"] = None
    return r

def summarize(rows):
    tool = [r for r in rows if r["kind"] == "tool"]; nt = [r for r in rows if r["kind"] == "no_tool"]
    fo = sum(r["fields_ok"] for r in tool); fn = sum(r["fields_n"] for r in tool); ff = sum(r["fields_filled"] for r in tool)
    P = fo / ff if ff else 0; R = fo / fn if fn else 0
    s = {"n": len(rows), "n_tool": len(tool), "n_no_tool": len(nt),
         "valid_call_rate": sum(r["emitted_valid"] for r in tool) / len(tool),
         "tool_name_acc": sum(r["tool_ok"] for r in tool) / len(tool),
         "arg_exact": sum(r["tool_ok"] and r["fields_ok"] == r["fields_n"] for r in tool) / len(tool),
         "field_P": P, "field_R": R, "field_F1": 2 * P * R / (P + R) if P + R else 0,
         "abstain_acc": sum(r["success"] for r in nt) / len(nt) if nt else None,
         "task_success": sum(r["success"] for r in rows) / len(rows),
         "errors": dict(collections.Counter(r["error"] for r in rows if r["error"]))}
    bad = collections.Counter(); tagfail = collections.Counter(); tagn = collections.Counter()
    for r in tool:
        for k, ok in r["args"].items():
            if not ok and r["tool_ok"]: bad[k] += 1
    for r in rows:
        for t in r["tags"]: tagn[t] += 1; tagfail[t] += (not r["success"])
    s["bad_arg_keys"] = dict(bad.most_common())
    s["fail_rate_by_tag"] = {t: f"{tagfail[t]}/{tagn[t]}" for t in sorted(tagn, key=lambda t: -tagfail[t] / tagn[t])}
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--base", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--lang", default="id,en"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--extra", default="{}", help="extra JSON merged into request body")
    a = ap.parse_args(); extra = json.loads(a.extra)
    out = {"model": a.model, "system": SYSTEM, "results": {}, "summary": {}}
    items = ITEMS[: a.limit] if a.limit else ITEMS
    for lang in a.lang.split(","):
        rows = []; t0 = time.time()
        for iid, tags, pid, pen, exp in items:
            prompt = pid if lang == "id" else pen
            try: msg = call(a.base, a.model, prompt, a.timeout, extra)
            except Exception as e: msg = {"content": f"API_ERROR {e}"}
            r = score(exp, msg); r.update(id=iid, tags=tags, prompt=prompt, expected=exp)
            rows.append(r)
            print(f"[{lang}] {iid} {'OK ' if r['success'] else 'ERR'} {r['error'] or ''} {json.dumps(r['calls'], ensure_ascii=False)[:160]}", flush=True)
        out["results"][lang] = rows
        out["summary"][lang] = summarize(rows); out["summary"][lang]["seconds"] = round(time.time() - t0)
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out["summary"], indent=1, ensure_ascii=False))
