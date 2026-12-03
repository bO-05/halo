"""v4 eval phases on top of eval_v3: heval (3 seeds), regression24, TUGAS, BFCL subset, MMLU300, GSM8K150. Chunked + committed + resumable."""
import json, os, sys, time, types, urllib.request, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/bfcl")
import eval_inner_base as E
W = Path("/workspace")
BFCL_N = {"simple_python": 200, "multiple": 200, "parallel": 200, "parallel_multiple": 200, "irrelevance": 200}

def chat(name, msgs, max_tokens=512):
    body = {"model": name, "temperature": 0, "max_tokens": max_tokens, "messages": msgs}
    req = urllib.request.Request(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try: return (json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"].get("content") or "").strip()
    except Exception as e: return f"API_ERROR {e}"

def jsonl_phase(name, out_dir, volume, fname, items, fn, workers=24, chunk=100, deadline=None):
    outp = out_dir / fname
    done = {r["id"] for r in E.read_jsonl(outp) if not str(r.get("error", "")).startswith("API_ERROR")}
    todo = [it for it in items if it["id"] not in done]
    for i in range(0, len(todo), chunk):
        if deadline and time.time() > deadline: return False
        with ThreadPoolExecutor(workers) as ex: rows = list(ex.map(fn, todo[i:i + chunk]))
        with open(outp, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        volume.commit(); print(f"[{name}] {fname}: {len(done)+i+len(rows)}/{len(items)}", flush=True)
    return True

def bfcl_phase(name, out_dir, volume, deadline):
    import bfcl_eval as B
    items = []
    for cat, n in BFCL_N.items():
        for q, gt in B.load(cat, n):
            items.append({"id": q["id"], "cat": cat, "q": q, "gt": gt})
    base = f"http://127.0.0.1:{E.PORT}/v1"
    return jsonl_phase(name, out_dir, volume, "bfcl.jsonl", items, lambda it: B.run_item(base, name, it["cat"], it["q"], it["gt"]), deadline=deadline)

def mmlu_phase(name, out_dir, volume, deadline):
    items = [json.loads(l) for l in open(W / "heval/regression/mmlu300.jsonl")]
    def one(it):
        q = it["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(it["choices"])) + "\nAnswer with only the letter (A, B, C or D)."
        t = chat(name, [{"role": "user", "content": q}], 16)
        m = re.search(r"\b([ABCD])\b", t); return {"id": it["id"], "subject": it["subject"], "pred": m.group(1) if m else None, "gold": it["answer"], "ok": bool(m and m.group(1) == it["answer"]), "out": t[:80], "error": t if t.startswith("API_ERROR") else ""}
    return jsonl_phase(name, out_dir, volume, "mmlu.jsonl", items, one, deadline=deadline)

def gsm_phase(name, out_dir, volume, deadline):
    items = [json.loads(l) for l in open(W / "heval/regression/gsm8k150.jsonl")]
    def one(it):
        t = chat(name, [{"role": "user", "content": it["question"] + "\nSolve step by step, then give the final answer on the last line as 'Answer: <number>'."}], 700)
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", t) or re.findall(r"(-?[\d,]*\.?\d+)", t)
        pred = m[-1].replace(",", "") if m else None
        ok = pred is not None and abs(float(pred) - float(it["answer"])) < 1e-6
        return {"id": it["id"], "pred": pred, "gold": it["answer"], "ok": ok, "out": t[-200:], "error": t if t.startswith("API_ERROR") else ""}
    return jsonl_phase(name, out_dir, volume, "gsm8k.jsonl", items, one, deadline=deadline)

def run(name, adapter, deadline_s, seeds, volume):
    t0 = time.time(); deadline = t0 + deadline_s
    out_dir = Path(f"/mnt/halo/eval/v4/{name}"); out_dir.mkdir(parents=True, exist_ok=True)
    prog = out_dir / "progress.json"
    def mark(**k):
        k.update(t=time.time(), elapsed=round(time.time() - t0)); prog.write_text(json.dumps(k)); volume.commit()
    proc, startup = E.start_vllm(name, adapter); mark(stage="vllm_up", startup_s=round(startup))
    try:
        E.heval_phase(name, seeds[0], 0.0, out_dir, volume, deadline); mark(stage="heval_seed0")
        E.regression_phase(name, out_dir, volume); mark(stage="regression24")
        E.tugas_phase(name, out_dir, volume); mark(stage="tugas")
        bfcl_phase(name, out_dir, volume, deadline); mark(stage="bfcl")
        mmlu_phase(name, out_dir, volume, deadline); mark(stage="mmlu")
        gsm_phase(name, out_dir, volume, deadline); mark(stage="gsm8k")
        for sd in seeds[1:]:
            ok = E.heval_phase(name, sd, 0.3, out_dir, volume, deadline); mark(stage=f"heval_seed{sd}" + ("" if ok else "_partial"))
            if not ok: break
        mark(stage="finished"); return {"startup_s": startup, "wall_s": time.time() - t0}
    finally:
        proc.terminate()
