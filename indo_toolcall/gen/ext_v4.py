"""Outside data for v4 (all CC-BY-4.0, attribution in the dataset card):
  w2c       nvidia/When2Call train_sft: 2,400 English ask/refuse rows + 1,400 translated to Indonesian (Qwen3-30B-A3B on Nebius; tool schemas stay English)
  nemotron  nvidia/Nemotron-Agentic-v1 tool_calling (first 80 MB shard read): multi-step rows, reasoning traces dropped
  nofit     Hammer-style 'no tool fits': single-call rows with the gold tool removed; reply written by Qwen3-30B-A3B, checked by gpt-oss-120b (no call)
usage: python gen/ext_v4.py w2c|nemotron|nofit"""
import json, os, sys, random, re, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, ".."); sys.path.insert(0, HERE)
EXT = os.path.join(ROOT, "data/ext"); OUT = os.path.join(ROOT, "data/v4_ext"); os.makedirs(OUT, exist_ok=True)
TMAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number", "number": "number", "bool": "boolean", "boolean": "boolean",
        "list": "array", "array": "array", "dict": "object", "object": "object", "tuple": "array", "any": "string"}
def fix_schema(p):
    if isinstance(p, dict):
        p = dict(p)
        if isinstance(p.get("type"), str):
            t = p["type"].split(",")[0].strip().lower(); t = re.sub(r"[\[\(].*", "", t)
            p["type"] = TMAP.get(t, "string")
        if "properties" in p: p["properties"] = {k: fix_schema(v) for k, v in p["properties"].items()}
        if "items" in p: p["items"] = fix_schema(p["items"])
    return p
def w2c_tool(s):
    f = json.loads(s) if isinstance(s, str) else s
    par = fix_schema(f.get("parameters") or {"type": "object", "properties": {}}); par["type"] = "object"
    if "required" in f and "required" not in par: par["required"] = f["required"]
    par.setdefault("properties", {}); par.setdefault("required", [])
    return {"type": "function", "function": {"name": f["name"], "description": f.get("description", ""), "parameters": par}}

TR_SYS = """Translate each item's user message and assistant reply from English into natural Indonesian as an Indonesian app user would write
(user: casual or polite everyday Indonesian; assistant: polite, clear). Keep names, numbers, codes, product names and technical identifiers unchanged.
Return JSON: {"items": [{"i": <int>, "user": "...", "assistant": "..."}]}"""
def w2c():
    import nebius
    rows = [json.loads(l) for l in open(os.path.join(EXT, "when2call_train_sft.jsonl"))]
    r = random.Random(17); r.shuffle(rows); en, idr = rows[:2400], rows[2400:3800]
    out = []
    for x in en:
        try: out.append({"prompt": x["messages"], "tools": [w2c_tool(t) for t in x["tools"]], "meta": {"lang": "en", "kind": "notool", "tags": ["ext:when2call", "family:w2c"], "source": "nvidia/When2Call (CC-BY-4.0)"}})
        except Exception: pass
    def tr(batch):
        payload = [{"i": i, "user": x["messages"][0]["content"], "assistant": x["messages"][1]["content"]} for i, x in batch]
        try:
            res = nebius.chat("Qwen/Qwen3-30B-A3B-Instruct-2507", [{"role": "system", "content": TR_SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                              tag="w2c_translate", temperature=0.3, max_tokens=4000, response_format={"type": "json_object"})
            return {int(y["i"]): y for y in json.loads(res["choices"][0]["message"]["content"])["items"]}
        except Exception: return {}
    idx = list(enumerate(idr)); batches = [idx[i:i + 10] for i in range(0, len(idx), 10)]
    with ThreadPoolExecutor(16) as ex:
        for b, res in zip(batches, ex.map(tr, batches)):
            for i, x in b:
                y = res.get(i)
                if not y or not y.get("user") or not y.get("assistant"): continue
                try: out.append({"prompt": [{"role": "user", "content": y["user"]}, {"role": "assistant", "content": y["assistant"]}], "tools": [w2c_tool(t) for t in x["tools"]],
                                 "meta": {"lang": "id", "kind": "notool", "tags": ["ext:when2call_id", "family:w2c"], "source": "nvidia/When2Call (CC-BY-4.0), translated by Qwen3-30B-A3B"}})
                except Exception: pass
    with open(os.path.join(OUT, "w2c.jsonl"), "w") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("w2c", collections.Counter(x["meta"]["lang"] for x in out), f"${nebius.total():.3f}")

def nemotron(n_multi=2000, n_single=400):
    import ast
    lines = open(os.path.join(EXT, "nemotron_tool_calling_head.jsonl")).read().split("\n")[:-1]
    r = random.Random(19); multi, single = [], []
    for l in lines:
        try: d = json.loads(l)
        except Exception: continue
        msgs, ok, last_calls = [], True, []
        for m in d["messages"]:
            if m["role"] == "system":
                if m.get("content"): msgs.append({"role": "system", "content": m["content"]})
                continue
            if m["role"] == "assistant":
                tc = m.get("tool_calls")
                if isinstance(tc, str): tc = None if tc in ("None", "") else ast.literal_eval(tc)
                mm = {"role": "assistant", "content": m.get("content") or ""}
                if tc:
                    calls = []
                    for j, c in enumerate(tc):
                        a = c["function"]["arguments"]; a = json.loads(a) if isinstance(a, str) else a
                        calls.append({"id": c.get("id") or f"call_{j}", "type": "function", "function": {"name": c["function"]["name"], "arguments": a}})
                    mm["tool_calls"] = calls; last_calls = list(calls)
                msgs.append(mm)
            elif m["role"] == "tool":
                if not last_calls: ok = False; break
                c = last_calls.pop(0); cont = m["content"]
                if not isinstance(cont, str): cont = json.dumps(cont, ensure_ascii=False)
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": cont})
            else: msgs.append({"role": m["role"], "content": m.get("content") or ""})
        if not ok or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls"): continue
        if sum(len(json.dumps(x)) for x in msgs) > 9000 or len(msgs) > 16: continue
        ncall = sum(1 for x in msgs if x.get("tool_calls"))
        if sum(1 for x in msgs if x["role"] == "user") != 1: continue   # single user turn only
        row = {"prompt": msgs, "tools": d["tools"], "meta": {"lang": "en", "kind": "chain" if ncall > 1 else "single", "tags": ["ext:nemotron", "family:nemotron"],
               "source": "nvidia/Nemotron-Agentic-v1 tool_calling (CC-BY-4.0)", "uuid": d["uuid"]}}
        (multi if ncall > 1 else single if ncall == 1 else []).append(row)
    r.shuffle(multi); r.shuffle(single); out = multi[:n_multi] + single[:n_single]
    with open(os.path.join(OUT, "nemotron.jsonl"), "w") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("nemotron multi", len(multi), "single", len(single), "kept", len(out))

NOFIT_SYS = """For each item the user asked for something, but the assistant has NO tool that can do it (the available tool names are listed).
Write the assistant's short reply (1-2 sentences) in the given language: say plainly it cannot do that here with the available tools, and, if useful,
what the user could do instead. Never pretend to have done the action. Indonesian: natural and polite, no fillers ('dong', 'sih', 'btw').
Return JSON: {"items": [{"i": <int>, "reply": "..."}]}"""
def nofit(n=1600):
    import nebius
    src = [json.loads(l) for l in open(os.path.join(ROOT, "data/final_v3/train.jsonl"))]
    v4 = os.path.join(ROOT, "data/v4_gen/kept.jsonl")
    if os.path.exists(v4): src += [json.loads(l) for l in open(v4)]
    def single_name(x):
        calls = [c["function"]["name"] for m in x["prompt"] if m["role"] == "assistant" for c in (m.get("tool_calls") or [])]
        return calls[0] if len(calls) == 1 else None
    r = random.Random(23); cand = [x for x in src if x["meta"].get("lang") in ("id", "en") and single_name(x) and "source" not in x["meta"]]; r.shuffle(cand)
    cand = cand[:int(n * 1.4)]
    items = []
    for x in cand:
        g = single_name(x); tools = x["tools"] if isinstance(x["tools"], list) else json.loads(x["tools"])
        rest = [t for t in tools if t["function"]["name"] != g]
        if not rest: continue
        pre = []
        for m in x["prompt"]:
            if m["role"] in ("system", "user"): pre.append(m)
            else: break
        items.append((x, g, rest, pre))
    def work(batch):
        payload = [{"i": i, "language": "Indonesian" if x["meta"]["lang"] == "id" else "English", "user": pre[-1]["content"], "available_tools": [t["function"]["name"] for t in rest], "missing_capability": g}
                   for i, (x, g, rest, pre) in batch]
        try:
            res = nebius.chat("Qwen/Qwen3-30B-A3B-Instruct-2507", [{"role": "system", "content": NOFIT_SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                              tag="nofit_reply", temperature=0.7, max_tokens=2500, response_format={"type": "json_object"})
            reps = {int(y["i"]): y.get("reply", "") for y in json.loads(res["choices"][0]["message"]["content"])["items"]}
        except Exception: return []
        out = []
        for i, (x, g, rest, pre) in batch:
            rep = (reps.get(i) or "").strip()
            if not rep or g in rep: continue
            try:
                c = nebius.chat("openai/gpt-oss-120b", pre, tag="nofit_check", tools=rest, tool_choice="auto", temperature=0, max_tokens=800, reasoning_effort="low")
                if c["choices"][0]["message"].get("tool_calls"): continue
            except Exception: continue
            out.append({"prompt": pre + [{"role": "assistant", "content": rep}], "tools": rest,
                        "meta": {"lang": x["meta"]["lang"], "kind": "notool", "tags": ["v4:nofit", "family:nofit", "removed:" + g], "anchor": x["meta"].get("anchor"), "verdict": "checker_no_call"}})
        return out
    idx = list(enumerate(items)); batches = [idx[i:i + 8] for i in range(0, len(idx), 8)]; out = []
    with ThreadPoolExecutor(16) as ex:
        for o in ex.map(work, batches): out += o
    out = out[:n]
    with open(os.path.join(OUT, "nofit.jsonl"), "w") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("nofit", len(out), collections.Counter(x["meta"]["lang"] for x in out), f"${nebius.total():.3f}")

if __name__ == "__main__":
    {"w2c": w2c, "nemotron": nemotron, "nofit": nofit}[sys.argv[1]]()
