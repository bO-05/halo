"""v4 pipeline: specs_v4 (code gold) -> writer (Qwen3-30B-A3B) user turn -> deterministic verifier -> checker gpt-oss-120b runs the
FULL trajectory against the spec's mock tools; every turn must match the gold step (turn-level verification) -> final answer
written by the writer, must contain the code-computed values -> row = system, user, (assistant call, tool result)*, assistant answer.
usage: python gen/generate_v4.py --n 9000 --seed 41 --out data/v4_gen"""
import argparse, json, os, re, sys, random, collections, ast, operator
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "idkit"))
import nebius, specs_v4 as S4
import generate as G
from rules import anchor_line
import datetime as dt
WRITER, CHECKER = G.WRITER, G.CHECKER
SYS_NODATE = {"id": ["Kamu asisten toko dan pribadi yang menjawab dalam Bahasa Indonesia. Panggil tool hanya jika jawaban butuh data atau aksi; jangan mengarang data.",
                     "Anda asisten AI dengan akses tool. Gunakan tool yang sesuai untuk data dan tindakan; jika tidak perlu tool, jawab langsung."],
              "en": ["You are an assistant with tool access. Use tools for data and actions; never make data up.", "You are a helpful agent. Call a tool only when the answer needs it."]}
INSTR = {"id": " Jika perlu tanggal absolut, panggil {h} lebih dulu.", "en": " If you need an absolute date, call {h} first."}

def system_for(spec, r):
    L = spec["lang"] if r.random() < .85 else ("en" if spec["lang"] == "id" else "id")
    if spec["sys"] == "date": return r.choice(G.SYS_VARIANTS[L]).format(a=anchor_line(dt.date.fromisoformat(spec["anchor"]), L))
    s = r.choice(SYS_NODATE[L])
    if spec["sys"] == "nodate_instr": s += INSTR[L].format(h=spec["helper"])
    return s

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.Mod: operator.mod}
def safe_eval(e):
    e = str(e).replace("×", "*").replace("x", "*") if re.fullmatch(r"[\d\s\.\,\+\-\*/\(\)x×%]+", str(e)) else str(e)
    e = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", e)
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp): return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp): return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("bad expr")
    return ev(ast.parse(e, mode="eval"))

def _core(x):
    x = re.sub(r"\s+", " ", str(x).strip().lower().strip(".?!,"))
    return re.sub(r"^(tanggal|tgl\.?|hari|pada|on|the|di) ", "", re.sub(r"^(tanggal|tgl\.?|hari|pada|on|the|di) ", "", x))
def val_ok(m, v):
    if isinstance(m, tuple) or (isinstance(m, list) and m and m[0] == "#"):
        try: return abs(safe_eval(v) - m[1]) < 0.01 + abs(m[1]) * 1e-6
        except Exception: return False
    if isinstance(m, list): return any(val_ok(x, v) for x in m)
    if isinstance(m, str):
        sv = str(v).strip().lower()
        if m.startswith("="): return _core(sv) == _core(m[1:])
        if m.startswith("~"): return any(p in sv for p in m[1:].split("|"))
        return sv == m.lower()
    if isinstance(m, bool): return v is m
    if isinstance(m, (int, float)):
        try: return abs(float(v) - m) < 1e-6
        except Exception: return False
    return v == m

def match_call(st, name, args, spec):
    if name != st["tool"]: return False
    for k, m in st["match"].items():
        if k not in args or not val_ok(m, args[k]): return False
    allowed = set(st["args"]) | set(spec.get("allow_extra", {}).get(name, []))
    if spec.get("strict_keys"): allowed = set(st["args"])
    extra = [k for k in args if k not in allowed and args[k] not in (None, "", [])]
    return not extra

# Verifier-only policy hint (never written into the training rows): makes the checker follow the conventions the gold encodes,
# so agreement means the gold is the right trajectory under that policy, turn by turn.
CHECK_HINT = ("\n\n[Policy] If a date-resolver tool is offered, call it first for every date phrase, passing the user's phrase verbatim (date words only, "
              "no time), then use the date it returns. If a calculator tool is offered, do every arithmetic step with it, using plain numbers from the "
              "user or from earlier tool results. Leave optional parameters out unless the user stated them; copy names and product names verbatim; "
              "use enum values exactly. Call one tool per turn when a later call needs an earlier result.")
def run_checker(spec, system, user):
    """Turn-by-turn: each emitted call must match the next gold step; the mock returns that step's result."""
    hint = CHECK_HINT if spec["kind"] != "notool" else ""
    msgs = ([{"role": "system", "content": (system + hint).strip()}] if (system or hint) else []) + [{"role": "user", "content": user}]
    tools = [S4.ALL[t] for t in spec["tools"]]; i = 0; calls = []
    for _ in range(6):
        r = nebius.chat(CHECKER, msgs, tag="checker_v4", tools=tools, tool_choice="auto", temperature=0, max_tokens=1500, reasoning_effort="low")
        m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
        if not tc: return (i == len(spec["steps"])), calls, (m.get("content") or ""), "stopped_at_%d" % i
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tc})
        for c in tc:
            try: a = json.loads(c["function"]["arguments"] or "{}")
            except Exception: a = {}
            calls.append([c["function"]["name"], a])
            if i >= len(spec["steps"]) or not match_call(spec["steps"][i], c["function"]["name"], a, spec):
                return False, calls, "", f"turn{i}_mismatch"
            res = spec["steps"][i]["result"]; i += 1
            msgs.append({"role": "tool", "tool_call_id": c.get("id", "x"), "content": json.dumps(res, ensure_ascii=False)})
    return False, calls, "", "too_many_turns"

FINAL_SYS = """You write the assistant's final reply in a tool-using chat app for Indonesian users. For each item you get the user's message and the
tool results the assistant received. Write ONE short, natural reply (1-3 sentences) in the given language that answers the user from those results.
Include every string in "must_include" verbatim. Do not invent facts that are not in the tool results. Indonesian: natural, polite, no fillers like 'dong', 'sih', 'btw'.
For items with no tool results ("no_tool": true), the reply is already given; skip them.
Return JSON: {"items": [{"sid": <int>, "reply": "..."}]}"""
def final_batch(items, seed):
    payload = [{"sid": x["sid"], "language": "Indonesian" if x["lang"] == "id" else "English", "user": x["user"], "tool_results": x["results"], "must_include": x["must"]} for x in items]
    r = nebius.chat(WRITER, [{"role": "system", "content": FINAL_SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    tag="final_v4", temperature=0.7, max_tokens=2500, seed=seed, response_format={"type": "json_object"})
    try: return {int(x["sid"]): x.get("reply", "") for x in json.loads(r["choices"][0]["message"]["content"])["items"]}
    except Exception: return {}

def build_row(spec, system, user, final):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    for j, st in enumerate(spec["steps"]):
        cid = f"call_{j}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": st["tool"], "arguments": st["args"]}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": st["tool"], "content": json.dumps(st["result"], ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": final})
    return msgs

def process(spec, w, seed):
    r = random.Random(seed * 100003 + spec["sid"]); rec = {"sid": spec["sid"], "family": spec["family"]}
    user = (w or {}).get("user", ""); assistant = (w or {}).get("assistant", "")
    try:
        from strip_tics import strip_preserving_must
        if user: user = strip_preserving_must(user, spec["must"], spec["lang"])
        if assistant: assistant = strip_preserving_must(assistant, [], spec["lang"])
    except Exception: pass
    v = G.verify(spec, user)
    if spec["kind"] == "notool" and not (assistant or "").strip(): v = v or "no_assistant"
    if v: rec.update(status="rejected_verifier", reason=v); return rec
    system = system_for(spec, r); ok, calls, final, why = run_checker(spec, system, user)
    rec.update(user=user, system=system, checker_calls=calls)
    if spec["kind"] == "notool":
        if calls: rec.update(status="rejected_checker", reason="checker_called_tool"); return rec
        rec.update(status="pending_final", final=assistant); return rec
    if not ok: rec.update(status="rejected_checker", reason=why); return rec
    rec.update(status="pending_final"); return rec

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--out", default="data/v4_gen"); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    r = random.Random(a.seed); specs = [S4.sample_spec_v4(r, i) for i in range(a.n)]; SP = {s["sid"]: s for s in specs}
    cand = os.path.join(a.out, "candidates.jsonl"); done = set()
    if os.path.exists(cand): done = {json.loads(l)["sid"] for l in open(cand)}
    todo = [s for s in specs if s["sid"] not in done]
    print(f"specs {len(specs)} todo {len(todo)} spent ${nebius.total():.3f}", flush=True)
    todo = [s for i in range(0, len(todo), 256) for s in sorted(todo[i:i + 256], key=lambda s: s["lang"])]
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    def do_batch(b):
        try: ws = G.writer_batch(b, a.seed * 7919 + b[0]["sid"])
        except nebius.BudgetExceeded: raise
        except Exception: ws = {}
        out = []
        for s in b:
            try: out.append(process(s, ws.get(s["sid"]), a.seed))
            except nebius.BudgetExceeded: raise
            except Exception as e: out.append({"sid": s["sid"], "family": s["family"], "status": "error", "reason": str(e)[:200]})
        pend = [x for x in out if x["status"] == "pending_final" and SP[x["sid"]]["kind"] != "notool"]
        if pend:
            try: fins = final_batch([{"sid": x["sid"], "lang": SP[x["sid"]]["lang"], "user": x["user"], "results": [st["result"] for st in SP[x["sid"]]["steps"]],
                                      "must": SP[x["sid"]]["final_must"]} for x in pend], a.seed * 31 + b[0]["sid"])
            except nebius.BudgetExceeded: raise
            except Exception: fins = {}
            miss = [x for x in pend if not fins.get(x["sid"])]
            if miss:
                try: fins.update(final_batch([{"sid": x["sid"], "lang": SP[x["sid"]]["lang"], "user": x["user"], "results": [st["result"] for st in SP[x["sid"]]["steps"]],
                                               "must": SP[x["sid"]]["final_must"]} for x in miss], a.seed * 37 + b[0]["sid"]))
                except nebius.BudgetExceeded: raise
                except Exception: pass
            for x in pend: x["final"] = fins.get(x["sid"], "")
        for x in out:
            if x["status"] != "pending_final": continue
            s = SP[x["sid"]]; f = (x.get("final") or "").strip()
            from tics import hits
            wrong_lang = s["lang"] == "en" and re.search(r"\b(adalah|untuk|sudah|dengan|yang|tidak|bisa|kamu|anda|saya|akan)\b", f.lower())
            if not f or wrong_lang or any(m.lower() not in f.lower() for m in s["final_must"]) or set(hits(f, s["lang"])) & {"asap", "plis", "sih", "btw", "dong", "gmn"}:
                x.update(status="rejected_final", reason="final_missing_value" if f else "no_final"); continue
            x.update(status="kept", row={"prompt": build_row(s, x["system"], x["user"], f), "tools": [S4.ALL[t] for t in s["tools"]],
                     "meta": {"lang": s["lang"], "register": s["register"], "kind": s["kind"], "tags": s["tags"] + ["family:" + s["family"]], "anchor": s["anchor"],
                              "writer": WRITER, "verdict": "checker_turnwise_agrees", "sid": s["sid"], "seed": a.seed, "sys_mode": s["sys"]}})
        return out
    stats = collections.Counter()
    with ThreadPoolExecutor(a.workers) as ex, open(cand, "a") as f:
        try:
            for recs in ex.map(do_batch, batches):
                for rec in recs: f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); stats[rec["status"]] += 1
                f.flush()
                if sum(stats.values()) % 400 < 8: print(dict(stats), f"${nebius.total():.3f}", flush=True)
        except nebius.BudgetExceeded as e: print("BUDGET STOP", e, flush=True)
    with open(os.path.join(a.out, "kept.jsonl"), "w") as g:
        for l in open(cand):
            rec = json.loads(l)
            if rec.get("status") == "kept": g.write(json.dumps(rec["row"], ensure_ascii=False) + "\n")
    print("final", dict(stats), f"spent ${nebius.total():.3f}")
