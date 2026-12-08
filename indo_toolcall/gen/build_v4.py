"""v4 = v3 rows + v4 synthetic (chains verified turn by turn) + v4 relevance/irrelevance (English, BFCL-style) + When2Call (EN + ID translation)
+ Nemotron-Agentic-v1 multi-step + Hammer 'no tool fits' rows; then Hammer-style function masking on 15% of tool-calling rows;
then exact + MinHash dedupe against heval eval_v1 / IDTC / TUGAS / BFCL / When2Call-eval and within train (dedupe_and_export.py).
Rows whose tool lists contain an eval-only (heval) tool name or a TUGAS tool name are dropped (keeps the 'eval tools never trained' claim)."""
import json, os, sys, random, glob, collections, string, subprocess, re
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(ROOT, "idkit"))
import tools as TL
def L(p): return [json.loads(l) for l in open(os.path.join(ROOT, p)) if l.strip()]
TUGAS_TOOLS = {t["function"]["name"] if "function" in t else t["name"] for t in []}
sys.path.insert(0, os.path.join(ROOT, "tugas-benchmark", "src"))
TUGAS_TOOLS = set(re.findall(r'name="(\w+)"', open(os.path.join(ROOT, "tugas-benchmark", "src", "tugas", "tools.py")).read()))
assert {"parse_tanggal", "hitung", "cek_booking"} <= TUGAS_TOOLS, TUGAS_TOOLS
BANNED = set(TL.EVAL_ONLY) | TUGAS_TOOLS
def tools_of(r): return json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
def norm_row(r, source):
    r = json.loads(json.dumps(r)); m = r.get("meta", {})
    for msg in r["prompt"]:
        for c in msg.get("tool_calls") or []:
            if isinstance(c["function"]["arguments"], str):
                try: c["function"]["arguments"] = json.loads(c["function"]["arguments"])
                except Exception: pass
    r["tools"] = tools_of(r)
    # tool messages: always carry name + tool_call_id
    last = []
    for msg in r["prompt"]:
        if msg.get("tool_calls"): last = list(msg["tool_calls"])
        if msg["role"] == "tool":
            c = last.pop(0) if last else None
            msg.setdefault("tool_call_id", c["id"] if c else "call_0"); msg.setdefault("name", c["function"]["name"] if c else "tool")
    r["meta"] = {"lang": m.get("lang", "en"), "kind": m.get("kind", "single"), "tags": list(m.get("tags", [])), "source": m.get("source", source),
                 "verdict": m.get("verdict", ""), "anchor": m.get("anchor") or "", "masked": False}
    return r
RNG = random.Random(4242)
def rid(prefix, n): return prefix + "".join(RNG.choice(string.ascii_lowercase + string.digits) for _ in range(n))
def mask(r):
    """Hammer function masking: random tool + parameter names (descriptions kept), applied consistently to schemas, calls, tool messages, system text."""
    tl = r["tools"]
    if len({t["function"]["name"] for t in tl}) != len(tl): return None
    fmap = {t["function"]["name"]: rid("fn_", 6) for t in tl}; pmap = {}
    for t in tl:
        props = t["function"].get("parameters", {}).get("properties", {})
        pmap[t["function"]["name"]] = {p: rid("arg_", 4) for p in props}
    new = []
    for t in tl:
        f = t["function"]; pm = pmap[f["name"]]; par = dict(f.get("parameters", {}))
        par["properties"] = {pm[k]: v for k, v in par.get("properties", {}).items()}; par["required"] = [pm.get(k, k) for k in par.get("required", [])]
        new.append({"type": "function", "function": {"name": fmap[f["name"]], "description": f.get("description", ""), "parameters": par}})
    for msg in r["prompt"]:
        for c in msg.get("tool_calls") or []:
            n = c["function"]["name"]; pm = pmap.get(n, {})
            if n not in fmap or not isinstance(c["function"]["arguments"], dict): return None
            c["function"]["arguments"] = {pm.get(k, k): v for k, v in c["function"]["arguments"].items()}; c["function"]["name"] = fmap[n]
        if msg["role"] == "tool" and msg.get("name") in fmap: msg["name"] = fmap[msg["name"]]
        if msg["role"] in ("system", "assistant") and msg.get("content"):
            for a, b in fmap.items():
                if a in msg["content"]: msg["content"] = re.sub(r"\b" + re.escape(a) + r"\b", b, msg["content"])
    r["tools"] = new; r["meta"]["masked"] = True; r["meta"]["tags"] = r["meta"]["tags"] + ["v4:masked"]
    return r
if __name__ == "__main__":
    src = collections.OrderedDict()
    src["v3"] = [norm_row(x, "v3") for x in L("data/final_v3/train.jsonl") + L("data/final_v3/validation.jsonl")]
    src["v4_gen"] = [norm_row(x, "v4_synthetic") for p in sorted(glob.glob(os.path.join(ROOT, "data/v4_gen*/kept.jsonl"))) for x in L(os.path.relpath(p, ROOT))]
    src["v4_irrel"] = [norm_row(x, "v4_irrel") for x in L("data/v4_irrel/kept.jsonl")]
    r = random.Random(7)
    w2c = L("data/v4_ext/w2c.jsonl"); en = [x for x in w2c if x["meta"]["lang"] == "en"]; idr = [x for x in w2c if x["meta"]["lang"] == "id"]
    V4B = os.environ.get("V4B") == "1"
    if V4B:  # v4b: When2Call text answers ("I'm sorry for the inconvenience, but I'm unable...") taught over-refusal (IFEval 83->53) and over-asking (BFCL AST 94->61); keep its tool-call rows only
        has_call = lambda x: any(m.get("tool_calls") for m in x["prompt"])
        en, idr = [x for x in en if has_call(x)], [x for x in idr if has_call(x)]
    src["w2c"] = [norm_row(x, "when2call") for x in en[:1600] + idr[:1000]]
    src["nemotron"] = [norm_row(x, "nemotron") for x in L("data/v4_ext/nemotron.jsonl")]
    src["nofit"] = [norm_row(x, "v4_nofit") for x in (L("data/v4_ext/nofit.jsonl") if os.path.exists(os.path.join(ROOT, "data/v4_ext/nofit.jsonl")) else [])][:(800 if V4B else 1200)]
    if os.environ.get("V4C") == "1" and os.path.exists(os.path.join(ROOT, "data/v4c_w2c/kept.jsonl")):  # v4c: When2Call abstain/ask rows, rewritten without canned refusals
        wn = L("data/v4c_w2c/kept.jsonl"); en_n = [x for x in wn if x["meta"]["lang"] == "en"][:800]; id_n = [x for x in wn if x["meta"]["lang"] == "id"][:500]
        src["w2c_neutral"] = [norm_row(x, "when2call_neutral") for x in en_n + id_n]
    if V4B and os.path.exists(os.path.join(ROOT, "data/v4b_distill/kept.jsonl")):  # v4b: base-model self-distillation anchor (no tools) keeps general instruction following
        src["base_distill"] = [norm_row(x, "base_distill") for x in L("data/v4b_distill/kept.jsonl")]
    stats = {}; allr = []
    for k, rows in src.items():
        ok = [x for x in rows if not ({t["function"]["name"] for t in x["tools"]} & BANNED)]
        stats[k] = {"in": len(rows), "dropped_banned_tool_names": len(rows) - len(ok)}; allr += ok
    if os.environ.get("V4B") == "1":  # v4b: no canned-refusal style anywhere in the targets
        REF = re.compile(r"^\s*(I'm sorry for the inconvenience|Apologies, (but )?I'm unable|I'm sorry, but I'm unable|I'm sorry, I'm unable|Unfortunately, I'm unable)", re.I)
        before = len(allr); allr = [x for x in allr if not any(m["role"] == "assistant" and isinstance(m.get("content"), str) and REF.match(m["content"]) for m in x["prompt"])]
        stats["v4b_refusal_style_dropped"] = before - len(allr)
    n_mask = 0
    for i, x in enumerate(allr):
        if any(m.get("tool_calls") for m in x["prompt"]) and r.random() < .15:
            y = mask(json.loads(json.dumps(x)))
            if y: allr[i] = y; n_mask += 1
    os.makedirs(os.path.join(ROOT, os.environ.get("MERGED_DIR", "data/v4_merged")), exist_ok=True); raw = os.path.join(ROOT, os.environ.get("MERGED_DIR", "data/v4_merged"), "all.jsonl")
    with open(raw, "w") as f:
        for x in allr: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"sources": stats, "masked": n_mask, "pre_dedupe": len(allr), "kind": collections.Counter(x["meta"]["kind"] for x in allr),
                      "lang": collections.Counter(x["meta"]["lang"] for x in allr)}, default=str, indent=1))
    subprocess.check_call([sys.executable, os.path.join(ROOT, "gen/dedupe_and_export.py"), raw, "--out", os.path.join(ROOT, os.environ.get("OUT_DIR", "data/final_v4"))])
