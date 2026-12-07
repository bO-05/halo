"""Blind pairwise LLM-judge panel: base vs tuned on heval transcripts already produced by run_suite.py.
Each judge sees the task (system line, tools, user message) and two anonymous responses (tool calls + final text),
never the gold answer or which model wrote what. Every pair is judged twice with A/B swapped, so position bias cancels;
a verdict counts only when both orders agree, otherwise it is a tie.
  python indo_toolcall/eval/judge_panel.py --runs eval_runs/latest --base-url https://api.tokenfactory.nebius.com/v1 \
      --judges openai/gpt-oss-120b,deepseek-ai/DeepSeek-V4.1-Flash-1017 --n 120     # key in $OPENAI_API_KEY
Writes <runs>/judge_panel.jsonl and prints win/tie/loss per judge, per slice, and agreement with the rule checker."""
import argparse, json, os, random, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "idkit")); import tools as TL

PROMPT = """You are grading two responses from an AI assistant that can call tools. Judge which response serves the user better.
What matters, in order: (1) the right tool(s) are called, or no tool when none fits or information is missing; (2) every argument is correct
and in the exact format the tool description asks for (dates, times, amounts, phone numbers resolved correctly against "today" in the system line);
(3) the final text is accurate and helpful in the user's language. Ignore length and style otherwise.

SYSTEM LINE GIVEN TO THE ASSISTANT:
{system}

TOOLS AVAILABLE:
{tools}

USER:
{prompt}

RESPONSE A:
{a}

RESPONSE B:
{b}

Answer with JSON only: {{"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}}"""

def render(row):
    calls = "\n".join(f"  call {n}({json.dumps(a, ensure_ascii=False)})" for n, a in (row.get("calls") or [])) or "  (no tool call)"
    return f"TOOL CALLS:\n{calls}\nFINAL TEXT: {(row.get('final') or '').strip()[:1200]}"

def tools_txt(names):
    out = []
    for t in names:
        f = TL.T[t]["function"] if "function" in TL.T[t] else TL.T[t]
        ps = f.get("parameters", {}).get("properties", {})
        out.append(f"- {f['name']}: {f.get('description','')}\n" + "\n".join(f"    {k}: {v.get('description', v.get('type',''))}" for k, v in ps.items()))
    return "\n".join(out)

def ask(base, key, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 3000}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "authorization": "Bearer " + key})
    for _ in range(3):
        try:
            c = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"].get("content") or ""
            s = c[c.find("{"): c.rfind("}") + 1]
            w = json.loads(s).get("winner", "").strip().upper()
            if w in ("A", "B", "TIE"): return w
        except Exception: pass
    return "ERR"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--a", default="base"); ap.add_argument("--b", default="tuned")
    ap.add_argument("--eval-data", default=str(ROOT / "heval/eval_v1.jsonl")); ap.add_argument("--seed-file", default="heval_seed0.jsonl")
    ap.add_argument("--base-url", required=True); ap.add_argument("--judges", required=True); ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); key = os.environ.get("OPENAI_API_KEY", "x")
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.eval_data)}
    A = {r["id"]: r for r in map(json.loads, open(Path(a.runs) / a.a / a.seed_file))}
    B = {r["id"]: r for r in map(json.loads, open(Path(a.runs) / a.b / a.seed_file))}
    ids = sorted(set(A) & set(B) & set(items)); rng = random.Random(0)
    # half the sample where the rule checker disagrees between the two models, half where it agrees (stratified by chance)
    diff = [i for i in ids if A[i]["success"] != B[i]["success"]]; same = [i for i in ids if A[i]["success"] == B[i]["success"]]
    rng.shuffle(diff); rng.shuffle(same); k = min(len(diff), a.n // 2); pick = diff[:k] + same[: a.n - k]
    jobs = []
    for i in pick:
        it = items[i]; base = dict(system=it["system"], tools=tools_txt(it["tools"]), prompt=it["prompt"])
        for j in a.judges.split(","):
            for order in ("AB", "BA"):
                x, y = (A[i], B[i]) if order == "AB" else (B[i], A[i])
                jobs.append((i, j, order, PROMPT.format(a=render(x), b=render(y), **base)))
    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda t: (t[0], t[1], t[2], ask(a.base_url, key, t[1], t[3])), jobs))
    by = {}
    for i, j, order, w in res:
        # map the letter back to the model name
        win = "tie" if w == "TIE" else ("err" if w == "ERR" else ((a.a if w == "A" else a.b) if order == "AB" else (a.b if w == "A" else a.a)))
        by.setdefault((i, j), []).append(win)
    out = Path(a.runs) / "judge_panel.jsonl"
    with open(out, "w") as f:
        for (i, j), v in by.items():
            final = v[0] if len(set(v)) == 1 and v[0] != "err" else "tie"
            f.write(json.dumps({"id": i, "slice": items[i]["slice"], "judge": j, "votes": v, "verdict": final,
                                "checker": {a.a: A[i]["success"], a.b: B[i]["success"]}}) + "\n")
    rows = [json.loads(l) for l in open(out)]
    for j in a.judges.split(","):
        R = [r for r in rows if r["judge"] == j]; c = lambda v: sum(r["verdict"] == v for r in R)
        agree = [r for r in R if r["checker"][a.a] != r["checker"][a.b]]
        ok = sum((r["verdict"] == (a.b if r["checker"][a.b] else a.a)) for r in agree)
        print(f"{j}: {a.b} wins {c(a.b)}, ties {c('tie')}, {a.a} wins {c(a.a)}  (n={len(R)}); on checker-split items the judge sides with the checker {ok}/{len(agree)}")
    print("wrote", out)

if __name__ == "__main__":
    main()
