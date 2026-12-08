"""v4c: rewrite When2Call text answers (cannot_answer / request_for_info) in a neutral, non-apologetic style, same language and intent.
Writer Qwen3-30B-A3B (Nebius). Out: data/v4c_w2c/kept.jsonl"""
import json, os, re, sys, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); import nebius
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = re.compile(r"(I'm sorry|I am sorry|apolog|unfortunately|I'm unable|I am unable|inconvenience|mohon maaf atas ketidaknyamanan)", re.I)
IDW = re.compile(r"\b(yang|untuk|dengan|tidak|bisa|saya|anda|kamu|apakah|mohon)\b", re.I)
SYS = ("You rewrite one assistant reply from a tool-use dataset. Keep its intent exactly: either (a) the available tools cannot do what the user asks, "
       "or (b) a required detail is missing and the assistant asks for it. Write in the same language as the user ({lang}). Be direct and helpful: "
       "for (a) say plainly which part the available tools do not cover and, if sensible, what you can do instead; for (b) ask only for the missing "
       "detail(s). No apology openers, no 'I'm unable', no 'inconvenience'. 1-2 sentences. Output JSON {{\"intent\": \"a\"|\"b\", \"reply\": \"...\"}}.")
def one(x):
    msgs = x["prompt"]; u = next(m["content"] for m in msgs if m["role"] == "user"); old = msgs[-1]["content"]; lang = x["meta"]["lang"]
    tools = ", ".join(t["function"]["name"] + ": " + t["function"].get("description", "")[:120] for t in x["tools"])
    try:
        r = nebius.chat("Qwen/Qwen3-30B-A3B-Instruct-2507", [{"role": "system", "content": SYS.format(lang="Indonesian" if lang == "id" else "English")},
            {"role": "user", "content": json.dumps({"tools": tools, "user": u, "original_reply": old}, ensure_ascii=False)}], tag="v4c_w2c_rewrite",
            temperature=0.4, max_tokens=300, response_format={"type": "json_object"})
        o = json.loads(r["choices"][0]["message"]["content"]); rep = o["reply"].strip()
    except Exception as e: return None, "error"
    if REF.search(rep) or not 10 < len(rep) < 500: return None, "style"
    if (lang == "id") != bool(IDW.search(rep)): return None, "lang"
    y = json.loads(json.dumps(x)); y["prompt"][-1]["content"] = rep
    y["meta"]["tags"] = y["meta"]["tags"] + ["v4c:w2c_neutral", "w2c_intent:" + ("cannot_answer" if o.get("intent") == "a" else "request_for_info")]
    return y, "ok"
if __name__ == "__main__":
    rows = [json.loads(l) for l in open(os.path.join(R, "data/v4_ext/w2c.jsonl"))]
    rows = [x for x in rows if not any(m.get("tool_calls") for m in x["prompt"]) and x["prompt"][-1]["role"] == "assistant"]
    os.makedirs(os.path.join(R, "data/v4c_w2c"), exist_ok=True); st = collections.Counter()
    with ThreadPoolExecutor(24) as ex, open(os.path.join(R, "data/v4c_w2c/kept.jsonl"), "w") as f:
        for y, why in ex.map(one, rows):
            st[why] += 1
            if y: f.write(json.dumps(y, ensure_ascii=False) + "\n")
    print(dict(st), "spent", round(nebius.total(), 2))
