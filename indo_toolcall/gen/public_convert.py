"""Convert permissive public function-calling data to Halo SFT rows (English, kind=public).
Sources (both Apache-2.0): NousResearch/hermes-function-calling-v1 (func-calling-singleturn), Team-ACE/ToolACE (data.json)."""
import json, re, ast, random, sys, os
OUT = "data/public/public_kept.jsonl"
SYS = ["You are a helpful assistant with access to tools. Call a tool when it is needed; otherwise answer directly.",
       "You are a function-calling assistant. Use the provided functions when appropriate and fill arguments exactly."]
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "any": "string", "int": "integer", "bool": "boolean", "str": "string"}
def fix_schema(x):
    if isinstance(x, dict):
        y = {}
        for k, v in x.items():
            if k == "type" and isinstance(v, str): y[k] = TYPE_MAP.get(v, v)
            elif k == "required" and v is None: continue
            else: y[k] = fix_schema(v)
        return y
    if isinstance(x, list): return [fix_schema(v) for v in x]
    return x
def clean_name(n): return re.sub(r"[^A-Za-z0-9_\-]", "_", n.strip())[:64]
def as_tool(f):
    f = fix_schema(f); f = f.get("function", f)
    params = f.get("parameters") or {"type": "object", "properties": {}}
    params.setdefault("type", "object"); params.setdefault("properties", {})
    return {"type": "function", "function": {"name": clean_name(f["name"]), "description": (f.get("description") or "")[:600], "parameters": params}}
def row(system, user, tools, calls=None, text=None, src="", sid=0):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if calls:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]})
    else:
        msgs.append({"role": "assistant", "content": text})
    return {"prompt": msgs, "tools": tools, "meta": {"lang": "en", "register": "en", "kind": "public", "tags": ["public", src], "source": src,
            "license": "apache-2.0", "verdict": "public", "sid": sid}}

def hermes(path, r, n):
    d = json.load(open(path)); out = []
    for i, x in enumerate(d):
        conv = x["conversations"]
        try:
            sysm = next(c["value"] for c in conv if c["from"] == "system")
            user = next(c["value"] for c in conv if c["from"] == "human")
            gpt = next(c["value"] for c in conv if c["from"] == "gpt")
            tools = [as_tool(t) for t in json.loads(x["tools"])]
        except Exception: continue
        calls = []
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", gpt, re.S):
            try:
                o = ast.literal_eval(m.group(1)) if "'" in m.group(1)[:20] else json.loads(m.group(1))
                calls.append((clean_name(o["name"]), o.get("arguments") or {}))
            except Exception: calls = None; break
        names = {t["function"]["name"] for t in tools}
        if not calls or any(c[0] not in names for c in calls) or len(user) > 2500: continue
        out.append(row(random.Random(i).choice(SYS), user, tools, calls, src="hermes-fc-v1", sid=300000 + i))
    r.shuffle(out); return out[:n]

def toolace(path, r, n):
    d = json.load(open(path)); out = []
    for i, x in enumerate(d):
        conv = x["conversations"]
        if len(conv) < 2 or conv[0]["from"] != "user" or conv[1]["from"] != "assistant": continue
        j = x["system"].find("[{")
        try: raw = json.JSONDecoder().raw_decode(x["system"][j:])[0]
        except Exception: continue
        try: tools = [as_tool(t) for t in raw]
        except Exception: continue
        names = {t["function"]["name"] for t in tools}
        user, ans = conv[0]["value"], conv[1]["value"].strip()
        if len(user) > 2500: continue
        if ans.startswith("[") and ans.endswith("]"):
            txt = ans
            for t in sorted(raw, key=lambda t: -len(t["name"])):
                if t["name"] != clean_name(t["name"]): txt = txt.replace(t["name"] + "(", clean_name(t["name"]) + "(")
            try:
                tree = ast.parse(txt, mode="eval").body
                calls = []
                for c in tree.elts:
                    nm = c.func.id if isinstance(c.func, ast.Name) else ast.unparse(c.func)
                    calls.append((clean_name(nm), {k.arg: ast.literal_eval(k.value) for k in c.keywords}))
            except Exception: continue
            if not calls or any(c[0] not in names for c in calls): continue
            out.append(row(random.Random(i).choice(SYS), user, tools, calls, src="toolace", sid=320000 + i))
        elif r.random() < .35:  # clarification / irrelevance text answers (kept at a lower rate)
            out.append(row(random.Random(i).choice(SYS), user, tools, None, ans[:1200], src="toolace", sid=320000 + i))
    r.shuffle(out); return out[:n]

if __name__ == "__main__":
    r = random.Random(3)
    h = hermes("data/public/hermes_func-calling-singleturn.json", r, 1500)
    t = toolace("data/public/toolace_data.json", r, 1700)
    with open(OUT, "w") as f:
        for x in h + t: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    import collections
    print("hermes", len(h), "toolace", len(t), "toolace_text", sum(1 for x in t if "tool_calls" not in x["prompt"][-1]),
          "parallel", sum(1 for x in h + t if len(x["prompt"][-1].get("tool_calls") or []) > 1))
