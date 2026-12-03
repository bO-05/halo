"""English function-relevance data (BFCL-style schemas): DeepSeek-V4.1-Flash writes a function + a near-miss question it CANNOT answer
+ a question it CAN answer (with gold args). gpt-oss-120b checks: no call on the near-miss / unrelated pairings, identical call on the
relevant one. Rows: near-miss (own function), unrelated (another domain's function), relevant (call).
usage: python gen/gen_irrel_v4.py --n-items 600 --out data/v4_irrel"""
import argparse, json, os, re, sys, random, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE)
import nebius
GEN, CHECKER = "deepseek-ai/DeepSeek-V4.1-Flash-1017", "openai/gpt-oss-120b"
DOMAINS = """geometry; algebra; statistics; probability; physics kinematics; thermodynamics; electrical circuits; chemistry stoichiometry; biology genetics;
astronomy; geology; weather data; climate history; personal finance loans; investing returns; taxes; currency; cryptocurrency; real estate; insurance;
e-commerce orders; inventory; shipping logistics; flights; hotels; car rental; public transit; maps and distance; restaurants; recipes and nutrition;
fitness and calories; medical dosage; hospital appointments; pharmacy; sports statistics; football leagues; tennis rankings; chess; music charts;
movies; books and libraries; museums; history events; law and court cases; patents; HR payroll; project management; calendar scheduling; email;
messaging; social media analytics; web search; translation; text analysis; image processing; video streaming; gaming; education grades;
university admissions; agriculture crops; gardening; pets and veterinary; energy usage; solar panels; water utilities; telecom plans; smart home devices;
cybersecurity; databases; cloud computing; software versioning; DNS and networking; unit conversion; time zones; event ticketing; charity donations;
elections and polls; population demographics; traffic fines; parking; manufacturing quality; supply chain; marine and fishing; aviation weather""".replace("\n", " ").split("; ")
SYS = """You create evaluation-quality training data for function-calling relevance. For each domain, produce ONE item:
- "function": a realistic function in JSON-schema style: {"name": snake_case or dotted like "finance.loan_payment", "description": "...", "parameters": {"type": "object", "properties": {...with types string/integer/number/boolean/array and descriptions...}, "required": [...]}}
- "near_miss_question": a concrete user request (with specific values) in the SAME domain that this function CANNOT fulfil: it needs a different computation, different data, or an action the function does not perform. Do not make it answerable by bending the function's parameters.
- "near_miss_reply": the assistant's reply without any tool: if the request is a simple fact or calculation, answer it directly and correctly in 1-3 sentences; otherwise say briefly that none of the available functions can do this and what would be needed.
- "relevant_question": a concrete request this function answers exactly, giving every required value.
- "relevant_args": the exact arguments for that request (JSON object, values typed per schema).
Vary phrasing (questions, imperatives, polite requests), length and number formats. Do not copy well-known benchmark questions.
Return JSON: {"items": [{"domain": "...", "function": {...}, "near_miss_question": "...", "near_miss_reply": "...", "relevant_question": "...", "relevant_args": {...}}]}"""
def gen_batch(doms, seed):
    r = nebius.chat(GEN, [{"role": "system", "content": SYS}, {"role": "user", "content": json.dumps({"domains": doms})}], tag="irrel_gen",
                    temperature=0.9, max_tokens=6000, seed=seed, response_format={"type": "json_object"})
    try: return json.loads(r["choices"][0]["message"]["content"])["items"]
    except Exception: return []
def as_tool(f):
    p = dict(f.get("parameters") or {"type": "object", "properties": {}})
    p["type"] = "object"; p.setdefault("properties", {}); p.setdefault("required", [])
    return {"type": "function", "function": {"name": f["name"], "description": f.get("description", ""), "parameters": p}}
def norm(v):
    if isinstance(v, str): return v.strip().lower()
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return round(float(v), 6)
    if isinstance(v, list): return [norm(x) for x in v]
    if isinstance(v, dict): return {k: norm(x) for k, x in v.items()}
    return v
def check(tools, q, system):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    r = nebius.chat(CHECKER, msgs, tag="irrel_check", tools=tools, tool_choice="auto", temperature=0, max_tokens=1200, reasoning_effort="low")
    tc = r["choices"][0]["message"].get("tool_calls") or []
    out = []
    for c in tc:
        try: out.append([c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")])
        except Exception: out.append([c["function"]["name"], None])
    return out
SYSTEMS = [None, None, None, "You are a helpful assistant with access to functions. Use them only when they fit the request.", "You are a helpful assistant."]
def row(s, q, tl, final=None, call=None, tags=(), kind="notool", verdict=""):
    msgs = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}]
    if call: msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": call[0], "arguments": call[1]}}]})
    else: msgs.append({"role": "assistant", "content": final})
    return {"prompt": msgs, "tools": tl, "meta": {"lang": "en", "kind": kind, "tags": list(tags) + ["family:irrel"], "source": "v4_irrel", "verdict": verdict}}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-items", type=int, default=600); ap.add_argument("--seed", type=int, default=43); ap.add_argument("--out", default="data/v4_irrel")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); r = random.Random(a.seed)
    jobs = [[r.choice(DOMAINS) for _ in range(5)] for _ in range(max(1, a.n_items // 5))]
    items = []
    with ThreadPoolExecutor(12) as ex:
        for b in ex.map(lambda x: gen_batch(x[1], a.seed * 1000 + x[0]), enumerate(jobs)): items += [it for it in b if isinstance(it, dict) and isinstance(it.get("function"), dict)]
    items = [it for it in items if it["function"].get("name") and it.get("near_miss_question") and it.get("relevant_question") and it.get("near_miss_reply") and isinstance(it.get("relevant_args"), dict)]
    json.dump(items, open(os.path.join(a.out, "items.json"), "w"), ensure_ascii=False)
    print("items", len(items), f"${nebius.total():.3f}", flush=True)
    def work(k):
        it = items[k]; rr = random.Random(a.seed * 7 + k); own = as_tool(it["function"]); st = collections.Counter(); rows = []
        others = [as_tool(items[j]["function"]) for j in rr.sample(range(len(items)), min(3, len(items))) if items[j]["domain"] != it["domain"] and items[j]["function"]["name"] != it["function"]["name"]]
        try:
            tl = [own] + others[:rr.randint(0, 1)]; rr.shuffle(tl); s = rr.choice(SYSTEMS)
            if not check(tl, it["near_miss_question"], s): rows.append(row(s, it["near_miss_question"], tl, final=it["near_miss_reply"], tags=["v4:irrel_near"], verdict="checker_no_call")); st["near_kept"] += 1
            else: st["near_rej"] += 1
            if others and rr.random() < .6:
                tl = others[:rr.randint(1, 3)]; s = rr.choice(SYSTEMS)
                if not check(tl, it["near_miss_question"], s): rows.append(row(s, it["near_miss_question"], tl, final=it["near_miss_reply"], tags=["v4:irrel_unrelated"], verdict="checker_no_call")); st["unrel_kept"] += 1
                else: st["unrel_rej"] += 1
            tl = [own] + others[:rr.randint(0, 2)]; rr.shuffle(tl); s = rr.choice(SYSTEMS); got = check(tl, it["relevant_question"], s)
            if len(got) == 1 and got[0][0] == own["function"]["name"] and norm(got[0][1]) == norm(it["relevant_args"]):
                rows.append(row(s, it["relevant_question"], tl, call=(own["function"]["name"], it["relevant_args"]), tags=["v4:relevant"], kind="single", verdict="checker_agrees")); st["rel_kept"] += 1
            else: st["rel_rej"] += 1
        except nebius.BudgetExceeded: raise
        except Exception as e: st["error"] += 1
        return rows, st
    allrows, st = [], collections.Counter()
    with ThreadPoolExecutor(24) as ex:
        for rows, s in ex.map(work, range(len(items))): allrows += rows; st.update(s)
    with open(os.path.join(a.out, "kept.jsonl"), "w") as f:
        for x in allrows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("final", dict(st), len(allrows), f"${nebius.total():.3f}")
