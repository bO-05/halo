"""Seeded synthetic data pipeline (Nebius Token Factory).
  1 specs (code, seeded)  2 writer: Qwen3-30B-A3B-Instruct-2507 writes the user turn around required phrases
  3 deterministic verifier (phrases verbatim, no stray numbers/date/time words)
  4 checker: gpt-oss-120b solves the row with the tools (mock tool results); agreement with code gold -> keep
  5 disagreement -> judge DeepSeek-V4.1-Flash decides whether the code gold is correct; keep only if yes
usage: python gen/generate.py --n 500 --seed 1 --out data/pilot   (resumable; writes candidates.jsonl, kept.jsonl)"""
import argparse, json, os, re, sys, random, copy, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "idkit"))
import nebius, specs as SP, tools as TL
from rules import anchor_line, HARI, DAYS
from score import score_item
WRITER, CHECKER, JUDGE = "Qwen/Qwen3-30B-A3B-Instruct-2507", "openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V4.1-Flash-1017"

SYS_VARIANTS = {
 "id": ["Kamu asisten pribadi untuk pengguna di Indonesia. Hari ini {a}, zona waktu WIB. Gunakan tool bila perlu aksi atau data; isi argumen persis sesuai format di deskripsinya. Kalau informasi wajib kurang atau tidak perlu tool, jawab dengan teks.",
        "Anda adalah asisten AI. Tanggal hari ini: {a}. Panggil tool yang tersedia jika permintaan butuh tindakan, dan tanyakan kembali jika data yang wajib belum lengkap."],
 "en": ["You are a helpful assistant for a user in Indonesia. Today is {a}, timezone Asia/Jakarta. Call tools when an action or lookup is needed, filling arguments exactly in the documented format. If required details are missing or no tool is needed, reply in text.",
        "You are an AI assistant with tool access. Current date: {a}. Use tools for actions; ask a follow-up question when required arguments are missing."]}
REG_DESC = {"formal": "formal, polite Indonesian (mohon, tolong, saya)", "casual": "casual everyday Indonesian chat (aku/kamu, ya, deh)",
            "slang": "Jakarta slang WhatsApp style (gue/lo, yg, udah, gak; short, maybe no punctuation)",
            "codemix": "natural Indonesian with a few English words mixed in the way young urban Indonesians type (e.g. meeting, booking, cancel, update) - do not overdo it",
            "en": "natural English"}
WRITER_SYS = """You write realistic user messages sent to a personal-assistant app in Indonesia. For each spec, write ONE user message.
Rules:
- Language exactly as the spec says (Indonesian or English). For Indonesian, pick a natural register: formal, casual, or lightly informal — vary openings and sentence shape across the batch. Do not reuse the same opening.
- Include EVERY phrase in "must_include" verbatim: same spelling, digits, punctuation and capitalisation; never translate, reformat or abbreviate them.
- Do NOT add any other numbers, amounts, dates, times, day names or times of day (no "pagi/siang/sore/malam", "morning", "tonight" unless inside a must_include phrase).
- The message must ask for exactly the described request, nothing more.
- Do NOT use these fillers, even once: asap, plis, sih, btw, literally, gmn, "Bapak/Ibu" or "Bapak / Ibu" as a greeting or opener, and "dong" / "ya dong" / "dong ya" / "dong sih" as padding. Write natural casual Indonesian without those tics. English should also avoid asap/btw padding.
- For "no tool" specs you MUST also write "assistant": a short, helpful reply in the same language (ask for the missing details, or answer directly), without those fillers. Such specs have empty must_include.
- For specs about a saved contact, refer to the person only by the given name (do not invent a number or account).
Return JSON: {"items": [{"sid": <int>, "user": "...", "assistant": "..." (only for no-tool)}]}"""

def writer_batch(batch, seed):
    payload = [{"sid": s["sid"], "language": "Indonesian" if s["lang"] == "id" else "English", "register": REG_DESC[s["register"]],
                "request": s["intent"] if s["kind"] != "notool" else "no tool: " + s["intent"], "must_include": s["must"]} for s in batch]
    r = nebius.chat(WRITER, [{"role": "system", "content": WRITER_SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    tag="writer", temperature=0.9, max_tokens=3000, seed=seed, response_format={"type": "json_object"})
    try: return {int(x["sid"]): x for x in json.loads(r["choices"][0]["message"]["content"])["items"]}
    except Exception: return {}

DATE_TIME_WORDS = r"\b(hari ini|besok|lusa|minggu|bulan|tanggal|tgl|pagi|siang|sore|malam|subuh|today|tomorrow|tonight|week|month|morning|afternoon|evening|night|noon|" + \
    "|".join(h.lower() for h in HARI) + "|" + "|".join(d.lower() for d in DAYS) + r")\b"
def verify(spec, user):
    if not user or len(user) > 400: return "empty_or_long"
    low = user.lower()
    for p in spec["must"]:
        if p.lower() not in low: return "missing:" + p
    rest = low
    for p in sorted(spec["must"], key=len, reverse=True): rest = rest.replace(p.lower(), " ")
    if spec["lang"] == "en" and re.search(r"\b(tolong|dong|aku|saya|mau|buat|gimana|nggak|ya|deh|sih|kak)\b", rest): return "wrong_language"
    from tics import hits
    tich = hits(user, spec["lang"])
    if set(tich) & {"asap", "plis", "sih", "btw", "bapak_ibu", "dong", "gmn", "please_id"}:
        return "tics_remain:" + ",".join(tich)
    if spec["kind"] != "notool":
        if re.search(r"\d", rest): return "stray_number"
        if re.search(DATE_TIME_WORDS, rest): return "stray_datetime"
    return None

def mock(name, args, spec):
    c = spec.get("contact")
    if name == "lookup_contact":
        return c if c and c["name"].lower() in str(args.get("name", "")).lower() else {"error": "contact not found"}
    return {"status": "success"}

def system_for(spec, r):
    L = spec["lang"] if r.random() < .8 else ("en" if spec["lang"] == "id" else "id")
    import datetime as dt
    return r.choice(SYS_VARIANTS[L]).format(a=anchor_line(dt.date.fromisoformat(spec["anchor"]), L))

def run_checker(spec, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]; tools = [TL.T[t] for t in spec["tools"]]; calls = []
    for _ in range(4):
        r = nebius.chat(CHECKER, msgs, tag="checker", tools=tools, tool_choice="auto", temperature=0, max_tokens=1500, reasoning_effort="low")
        m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
        if not tc: return calls, m.get("content") or ""
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tc})
        for c in tc:
            try: a = json.loads(c["function"]["arguments"] or "{}")
            except Exception: a = {}
            calls.append([c["function"]["name"], a])
            msgs.append({"role": "tool", "tool_call_id": c.get("id", "x"), "content": json.dumps(mock(c["function"]["name"], a, spec), ensure_ascii=False)})
    return calls, ""

JUDGE_SYS = """You verify labels for a tool-calling dataset. Given the current date, the user's message, the available tool names, and a PROPOSED
sequence of tool calls, decide if the proposed calls are exactly what a careful assistant should do (correct tools, every argument value correct).
Conventions for Indonesian: comma is the decimal separator and dot the thousands separator (2,5 juta = 2500000; Rp1.500 = 1500); rb/ribu/k/rebu = thousand,
jt/juta = million, goceng = 5000, ceban = 10000; 'setengah N' = (N-1):30 (setengah delapan pagi = 07:30); 'jam N kurang seperempat' = (N-1):45;
pagi = morning, siang = around noon to 14:59, sore = 15:00-18:00, malam = evening/night; '<Hari> ini' = that weekday later in the current Monday-Sunday week;
'<Hari> depan' / 'hari <Hari> minggu depan' / '<Day> next week' = that weekday in the next Monday-Sunday week; 'seminggu lagi' = +7 days;
'tgl D/M' is day/month; a date without a year is the next occurrence; phone numbers must be local 08... digits only; a contact's number/account comes from lookup_contact.
If the user omits required information, the right answer is no tool call. Answer JSON only: {"proposed_correct": true|false, "reason": "<short>"}"""
def judge(spec, system, user, gold_calls, alt_calls):
    body = {"date_context": system, "user": user, "tools": spec["tools"], "contact_record_if_looked_up": spec.get("contact"),
            "proposed": [[c["tool"], c["args"]] for c in gold_calls], "another_model_did": alt_calls}
    r = nebius.chat(JUDGE, [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": json.dumps(body, ensure_ascii=False)}],
                    tag="judge", temperature=0, max_tokens=8000)
    txt = r["choices"][0]["message"].get("content") or ""
    m = re.search(r"\{.*\}", txt, re.S)
    try: return json.loads(m.group(0))
    except Exception: return {"proposed_correct": False, "reason": "unparseable"}

def build_row(spec, system, user, assistant):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if spec["kind"] == "notool": msgs.append({"role": "assistant", "content": assistant}); return msgs
    calls = spec["calls"]; i = 0
    if calls[0]["tool"] == "lookup_contact":  # dependent: lookup -> result -> action
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "lookup_contact", "arguments": calls[0]["args"]}}]})
        msgs.append({"role": "tool", "tool_call_id": "call_0", "name": "lookup_contact", "content": json.dumps(spec["contact"], ensure_ascii=False)})
        calls = calls[1:]; i = 1
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i+j}", "type": "function", "function": {"name": c["tool"], "arguments": c["args"]}} for j, c in enumerate(calls)]})
    return msgs

def process(spec, w, seed):
    r = random.Random(seed * 100003 + spec["sid"]); rec = {"sid": spec["sid"], "spec": spec}
    user = (w or {}).get("user", ""); assistant = (w or {}).get("assistant", "")
    try:
        from strip_tics import strip_preserving_must
        user = strip_preserving_must(user, spec["must"], spec["lang"]) if user else user
        assistant = strip_preserving_must(assistant, [], spec["lang"]) if assistant else assistant
    except Exception:
        pass
    rec["user"] = user; rec["assistant"] = assistant
    v = verify(spec, user)
    if spec["kind"] == "notool" and not (assistant or "").strip(): v = v or "no_assistant"
    if v: rec.update(status="rejected_verifier", reason=v); return rec
    system = system_for(spec, r); rec["system"] = system
    calls, final = run_checker(spec, system, user); rec["checker_calls"] = calls
    item = {"expected": [(c["tool"], c["spec"]) for c in spec["calls"]]}
    sc = score_item(item, calls, 0, final or "x")
    if sc["success"]: rec.update(status="kept", verdict="checker_agrees")
    elif spec["kind"] == "notool": rec.update(status="rejected_checker", reason="checker_called_tool")
    else:
        j = judge(spec, system, user, spec["calls"], calls); rec["judge"] = j
        rec.update(status="kept" if j.get("proposed_correct") is True else "rejected_judge", verdict="judge_" + str(j.get("proposed_correct")))
    if rec["status"] == "kept":
        rec["row"] = {"prompt": build_row(spec, system, user, assistant), "tools": [TL.T[t] for t in spec["tools"]],
                      "meta": {"lang": spec["lang"], "register": spec["register"], "kind": spec["kind"], "tags": spec["tags"], "anchor": spec["anchor"],
                               "writer": WRITER, "verdict": rec["verdict"], "sid": spec["sid"], "seed": seed}}
    return rec

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--out", default="data/pilot"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--mix", default="default", choices=["default", "enboost", "v3boost"])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    r = random.Random(a.seed); sampler = SP.sample_spec_enboost if a.mix == "enboost" else SP.sample_spec
    if a.mix == "v3boost":
        import specs_v3; sampler = specs_v3.sample_spec_v3
    all_specs = [sampler(r, i) for i in range(a.start + a.n)][a.start:]
    cand_path = os.path.join(a.out, "candidates.jsonl"); done = set()
    if os.path.exists(cand_path): done = {json.loads(l)["sid"] for l in open(cand_path)}
    todo = [s for s in all_specs if s["sid"] not in done]
    print(f"specs {len(all_specs)} todo {len(todo)} spent so far ${nebius.total():.3f}", flush=True)
    todo = [s for i in range(0, len(todo), 256) for s in sorted(todo[i:i + 256], key=lambda s: s["lang"])]  # language-homogeneous writer batches
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    def do_batch(b):
        try: ws = writer_batch(b, a.seed * 7919 + b[0]["sid"])
        except nebius.BudgetExceeded: raise
        except Exception as e: ws = {}
        out = []
        for s in b:
            try: out.append(process(s, ws.get(s["sid"]), a.seed))
            except nebius.BudgetExceeded: raise
            except Exception as e: out.append({"sid": s["sid"], "spec": s, "status": "error", "reason": str(e)[:200]})
        return out
    stats = collections.Counter()
    with ThreadPoolExecutor(a.workers) as ex, open(cand_path, "a") as f:
        try:
            for recs in ex.map(do_batch, batches):
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); stats[rec["status"]] += 1
                f.flush()
                if sum(stats.values()) % 200 < 8: print(dict(stats), f"${nebius.total():.3f}", flush=True)
        except nebius.BudgetExceeded as e:
            print("BUDGET STOP", e, flush=True)
    # rebuild kept.jsonl from all candidates
    with open(os.path.join(a.out, "kept.jsonl"), "w") as g:
        for l in open(cand_path):
            rec = json.loads(l)
            if rec.get("status") == "kept": g.write(json.dumps(rec["row"], ensure_ascii=False) + "\n")
    print("final", dict(stats), f"spent ${nebius.total():.3f}")
