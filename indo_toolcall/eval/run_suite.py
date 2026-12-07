"""Score one or more models served behind ONE OpenAI-compatible endpoint, on the whole suite.

  python indo_toolcall/eval/run_suite.py --base-url http://127.0.0.1:8000/v1 --models base,tuned --out runs/x

Phases (per model, resumable: finished items are skipped when you re-run into the same --out):
  heval       406 Indonesian/English tool-calling items, 3 seeds (seed 0 greedy; seeds 1,2 sampled at T=0.3), gold computed by code
  regression  24 fixed instruction-following / knowledge / math / tool-use sanity prompts
  tugas       TUGAS v0.1.10 (51 hand-written Indonesian agent tasks, third-party, MIT)
  bfcl        BFCL v4 simple_python / multiple / parallel / parallel_multiple / irrelevance, 200 items each (AST match)
  mmlu        300 MMLU questions (19 subjects), GSM8K 150 questions
  ifeval      387-prompt IFEval subset (official checkers, vendored); when2call  300 When2Call items (call / ask / cannot-answer)
No GPU code in here: any server that speaks /v1/chat/completions with native tool calls works (vLLM, the HF fallback server).
"""
import argparse, json, os, re, subprocess, sys, time, types, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "idkit"), str(ROOT / "heval"), str(ROOT / "bfcl"), str(ROOT / "general")]
import run_eval, bfcl_eval as B, general_eval as GE  # noqa: E402

BFCL_N = {"simple_python": 200, "multiple": 200, "parallel": 200, "parallel_multiple": 200, "irrelevance": 200}
PHASES = ["heval", "regression", "tugas", "bfcl", "mmlu", "gsm8k", "ifeval", "when2call"]

def read_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []

def chat(base, model, msgs, max_tokens=512, timeout=300):
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": msgs}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        return (json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:
        return f"API_ERROR {e}"

def jsonl_phase(out_dir, fname, items, fn, workers, chunk=100):
    outp = out_dir / fname
    done = {r["id"] for r in read_jsonl(outp) if not str(r.get("error", "")).startswith("API_ERROR") and not str(r.get("final", "")).startswith("API_ERROR")}
    todo = [it for it in items if it["id"] not in done]
    for i in range(0, len(todo), chunk):
        with ThreadPoolExecutor(workers) as ex: rows = list(ex.map(fn, todo[i:i + chunk]))
        with open(outp, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"  {fname}: {len(done) + i + len(rows)}/{len(items)}", flush=True)

def heval_phase(a, name, out_dir):
    items = [json.loads(l) for l in open(a.eval_data)][: a.limit or None]
    for seed in a.seeds:
        args = types.SimpleNamespace(model=name, base=a.base_url, temperature=0.0 if seed == 0 else 0.3, sample_seed=seed, timeout=180)
        jsonl_phase(out_dir, f"heval_seed{seed}.jsonl", items, lambda it: run_eval.run_item(it, args), a.workers, chunk=50)

def regression_phase(a, name, out_dir):
    outp = out_dir / "regression.json"
    if outp.exists(): return
    items = [json.loads(l) for l in open(ROOT / "heval/regression/regression_v1.jsonl")][: a.limit or None]
    def one(it):
        text = chat(a.base_url, name, [{"role": "user", "content": it["prompt"]}], 200, 120)
        gold, tl = it["answer"], text.lower()
        if gold.startswith("format:3bullets"):
            lines = [l for l in text.splitlines() if l.strip()]; ok = len(lines) == 3 and all(l.startswith("- ") for l in lines)
        elif gold.startswith("json:"):
            try: obj = json.loads(text.strip().strip("`").removeprefix("json").strip()); ok = all(k in obj for k in gold.split(":", 1)[1].split(","))
            except Exception: ok = False
        else: ok = gold.lower() in tl
        return {**it, "output": text[:400], "success": ok}
    with ThreadPoolExecutor(8) as ex: rows = list(ex.map(one, items))
    json.dump(rows, open(outp, "w"), indent=1, ensure_ascii=False)

def tugas_phase(a, name, out_dir):
    outp = out_dir / "tugas.json"
    if outp.exists(): return
    env = dict(os.environ, TUGAS_BASE_URL=a.base_url)
    p = subprocess.run([sys.executable, str(ROOT / "eval/tugas_trace.py"), name, str(outp)] + ([a.tugas_only] if a.tugas_only else []), env=env, capture_output=True, text=True)
    (out_dir / "tugas.log").write_text((p.stdout or "")[-6000:] + "\n--ERR--\n" + (p.stderr or "")[-3000:])
    if p.returncode: print("  tugas failed:", (p.stderr or "")[-400:], flush=True)

def bfcl_phase(a, name, out_dir):
    items = []
    for cat, n in BFCL_N.items():
        for q, gt in B.load(cat, a.limit or n): items.append({"id": q["id"], "cat": cat, "q": q, "gt": gt})
    jsonl_phase(out_dir, "bfcl.jsonl", items, lambda it: B.run_item(a.base_url, name, it["cat"], it["q"], it["gt"]), a.workers)

def mmlu_phase(a, name, out_dir):
    items = [json.loads(l) for l in open(ROOT / "heval/regression/mmlu300.jsonl")][: a.limit or None]
    def one(it):
        q = it["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(it["choices"])) + "\nAnswer with only the letter (A, B, C or D)."
        t = chat(a.base_url, name, [{"role": "user", "content": q}], 16)
        m = re.search(r"\b([ABCD])\b", t)
        return {"id": it["id"], "subject": it["subject"], "pred": m.group(1) if m else None, "gold": it["answer"], "ok": bool(m and m.group(1) == it["answer"]), "out": t[:80], "error": t if t.startswith("API_ERROR") else ""}
    jsonl_phase(out_dir, "mmlu.jsonl", items, one, a.workers)

def gsm_phase(a, name, out_dir):
    items = [json.loads(l) for l in open(ROOT / "heval/regression/gsm8k150.jsonl")][: a.limit or None]
    def one(it):
        t = chat(a.base_url, name, [{"role": "user", "content": it["question"] + "\nSolve step by step, then give the final answer on the last line as 'Answer: <number>'."}], 700)
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", t) or re.findall(r"(-?[\d,]*\.?\d+)", t)
        pred = m[-1].replace(",", "") if m else None
        ok = pred is not None and abs(float(pred) - float(it["answer"])) < 1e-6
        return {"id": it["id"], "pred": pred, "gold": it["answer"], "ok": ok, "out": t[-200:], "error": t if t.startswith("API_ERROR") else ""}
    jsonl_phase(out_dir, "gsm8k.jsonl", items, one, a.workers)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--models", default="base,tuned", help="served model names, comma separated")
    ap.add_argument("--out", default="eval_runs/latest")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--phases", default=",".join(PHASES))
    ap.add_argument("--eval-data", default=str(ROOT / "heval/eval_v1.jsonl"), help="heval items; use heval/eval_fresh_seed777.jsonl or build_eval.py --seed N for fresh items")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items of each phase")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tugas-only", default="", help="comma separated TUGAS task ids (smoke)")
    a = ap.parse_args(); a.seeds = [int(s) for s in a.seeds.split(",")]
    out = Path(a.out); t0 = time.time()
    fns = {"heval": heval_phase, "regression": regression_phase, "tugas": tugas_phase, "bfcl": bfcl_phase, "mmlu": mmlu_phase, "gsm8k": gsm_phase, "ifeval": GE.ifeval_phase, "when2call": GE.when2call_phase}
    for name in a.models.split(","):
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        for ph in a.phases.split(","):
            print(f"[{name}] {ph} ({time.time() - t0:.0f}s)", flush=True); fns[ph](a, name, d)
    (out / "meta.json").write_text(json.dumps({"eval_data": a.eval_data, "seeds": a.seeds, "limit": a.limit, "models": a.models, "wall_s": round(time.time() - t0)}))
    print(f"suite done in {time.time() - t0:.0f}s -> {out}")
