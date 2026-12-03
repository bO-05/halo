"""v5 eval suite = v4 suite (heval eval_v1 x3 seeds, regression24, TUGAS, BFCL subset, MMLU300, GSM8K150)
+ fresh heval sets (judge method: new generator seeds 777 and 31337, greedy) + When2Call (1,000 items: 300 llm_judge + 700 mcq questions,
generation mode; text answers are classified afterwards) + optional samples (T=0.8, for v5 preference data). Results: /mnt/halo/eval/v5/<name>/"""
import json, os, sys, time, types, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace")
import eval_v3 as E, eval_v4 as E4
W = Path("/workspace")

def heval_file_phase(name, fname_items, tag, seed, temp, out_dir, volume, deadline, n_samples=1):
    import run_eval
    items = [json.loads(l) for l in open(W / "heval" / fname_items)]
    if n_samples > 1: items = [{**it, "id": f"{it['id']}#s{k}", "_orig": it["id"]} for it in items for k in range(n_samples)]
    outp = out_dir / f"{tag}.jsonl"
    done = {r["id"] for r in E.read_jsonl(outp) if not str(r.get("final", "")).startswith("API_ERROR")}
    todo = [it for it in items if it["id"] not in done]
    for i in range(0, len(todo), 64):
        if time.time() > deadline: return False
        batch = todo[i:i + 64]
        def one(it):
            a = types.SimpleNamespace(model=name, base=f"http://127.0.0.1:{E.PORT}/v1", temperature=temp, sample_seed=seed + (__import__("zlib").crc32(it["id"].encode()) % 1000 if n_samples > 1 else 0), timeout=180)
            r = run_eval.run_item(it, a); r["id"] = it["id"]; return r
        with ThreadPoolExecutor(24) as ex: rows = list(ex.map(one, batch))
        with open(outp, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        volume.commit(); print(f"[{name}] {tag}: {len(done)+i+len(batch)}/{len(items)}", flush=True)
    return True

def w2c_phase(name, out_dir, volume, deadline):
    items = [json.loads(l) for l in open(W / "heval/when2call/w2c_eval1000.jsonl")]
    def one(it):
        body = {"model": name, "temperature": 0, "max_tokens": 400, "messages": [{"role": "user", "content": it["question"]}], "tools": it["tools"], "tool_choice": "auto"}
        req = urllib.request.Request(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try:
            m = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]
            tc = [[c["function"]["name"], c["function"]["arguments"]] for c in (m.get("tool_calls") or [])]
            return {"id": it["id"], "correct": it["correct"], "calls": tc, "text": (m.get("content") or "")[:1500], "pred_call": bool(tc), "error": ""}
        except Exception as e:
            return {"id": it["id"], "correct": it["correct"], "calls": [], "text": "", "pred_call": None, "error": f"API_ERROR {e}"}
    return E4.jsonl_phase(name, out_dir, volume, "when2call.jsonl", items, one, deadline=deadline)

def run(name, adapter, deadline_s, seeds, volume, phases="all", samples=0):
    t0 = time.time(); deadline = t0 + deadline_s
    out_dir = Path(f"/mnt/halo/eval/v5/{name}"); out_dir.mkdir(parents=True, exist_ok=True)
    prog = out_dir / "progress.json"
    def mark(**k):
        k.update(t=time.time(), elapsed=round(time.time() - t0)); prog.write_text(json.dumps(k)); volume.commit()
    ph = set(phases.split(",")) if phases != "all" else {"heval", "fresh", "w2c", "regression", "tugas", "bfcl", "mmlu", "gsm8k"}
    proc, startup = E.start_vllm(name, adapter); mark(stage="vllm_up", startup_s=round(startup))
    try:
        if "fresh" in ph:
            heval_file_phase(name, "eval_fresh_s31337.jsonl", "fresh31337_seed0", 0, 0.0, out_dir, volume, deadline); mark(stage="fresh31337")
            heval_file_phase(name, "eval_fresh_s777.jsonl", "fresh777_seed0", 0, 0.0, out_dir, volume, deadline); mark(stage="fresh777")
        if "w2c" in ph: w2c_phase(name, out_dir, volume, deadline); mark(stage="w2c")
        if "heval" in ph: E.heval_phase(name, seeds[0], 0.0, out_dir, volume, deadline); mark(stage="heval_seed0")
        if "regression" in ph: E.regression_phase(name, out_dir, volume); mark(stage="regression24")
        if "tugas" in ph: E.tugas_phase(name, out_dir, volume); mark(stage="tugas")
        if "bfcl" in ph: E4.bfcl_phase(name, out_dir, volume, deadline); mark(stage="bfcl")
        if "mmlu" in ph: E4.mmlu_phase(name, out_dir, volume, deadline); mark(stage="mmlu")
        if "gsm8k" in ph: E4.gsm_phase(name, out_dir, volume, deadline); mark(stage="gsm8k")
        if "heval" in ph:
            for sd in seeds[1:]:
                ok = E.heval_phase(name, sd, 0.3, out_dir, volume, deadline); mark(stage=f"heval_seed{sd}")
                if not ok: break
        if samples:
            heval_file_phase(name, "eval_fresh_s31337.jsonl", f"samples_T08_x{samples}", 1000, 0.8, out_dir, volume, deadline, n_samples=samples); mark(stage="samples")
        mark(stage="finished"); return {"startup_s": startup, "wall_s": time.time() - t0}
    finally:
        proc.terminate()
