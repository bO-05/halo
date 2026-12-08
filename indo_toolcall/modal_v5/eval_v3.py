"""In-container: serve one model with vLLM (base, or base+LoRA 'tuned'), run chunked/resumable evals,
commit the Modal volume after every chunk. Results: /mnt/halo/eval/v3/<name>/*."""
import argparse, json, os, subprocess, sys, time, threading, types, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path("/workspace")
sys.path.insert(0, str(W / "idkit")); sys.path.insert(0, str(W / "heval"))
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PORT = 8000

def start_vllm(name, adapter):
    cmd = ["vllm", "serve", MODEL, "--served-model-name", name if not adapter else "base",
           "--port", str(PORT), "--max-model-len", "8192", "--gpu-memory-utilization", "0.88",
           "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--dtype", "bfloat16", "--max-num-seqs", "32"]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "256", "--lora-modules", f"{name}={adapter}"]
    log = open(f"/tmp/vllm_{name}.log", "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1200:
        if p.poll() is not None:
            raise RuntimeError("vllm died:\n" + Path(f"/tmp/vllm_{name}.log").read_text()[-3000:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); return p, time.time() - t0
        except Exception:
            time.sleep(3)
    raise RuntimeError("vllm start timeout:\n" + Path(f"/tmp/vllm_{name}.log").read_text()[-3000:])

def read_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []

def heval_phase(name, seed, temp, out_dir, volume, deadline, workers=16, chunk=50):
    import run_eval
    items = [json.loads(l) for l in open(W / "heval" / "eval_v1.jsonl")]
    outp = out_dir / f"heval_seed{seed}.jsonl"
    done = {r["id"] for r in read_jsonl(outp) if not str(r.get("final", "")).startswith("API_ERROR")}
    a = types.SimpleNamespace(model=name, base=f"http://127.0.0.1:{PORT}/v1", temperature=temp, sample_seed=seed, timeout=180)
    todo = [it for it in items if it["id"] not in done]
    t0 = time.time()
    for i in range(0, len(todo), chunk):
        if time.time() > deadline:
            return False
        batch = todo[i:i + chunk]
        with ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(lambda it: run_eval.run_item(it, a), batch))
        with open(outp, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        volume.commit()
        print(f"[{name}] heval seed{seed}: {len(done)+i+len(batch)}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
    return True

def regression_phase(name, out_dir, volume):
    outp = out_dir / "regression.json"
    if outp.exists(): return True
    items = [json.loads(l) for l in open(W / "heval" / "regression" / "regression_v1.jsonl")]
    def one(it):
        body = {"model": name, "temperature": 0, "max_tokens": 200, "messages": [{"role": "user", "content": it["prompt"]}]}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try: text = (json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"].get("content") or "").strip()
        except Exception as e: text = f"API_ERROR {e}"
        gold = it["answer"]; tl = text.lower()
        if gold.startswith("format:3bullets"):
            lines = [l for l in text.splitlines() if l.strip()]; ok = len(lines) == 3 and all(l.startswith("- ") for l in lines)
        elif gold.startswith("json:"):
            try:
                obj = json.loads(text.strip().strip("`").removeprefix("json").strip()); ok = all(k in obj for k in gold.split(":", 1)[1].split(","))
            except Exception: ok = False
        else:
            ok = gold.lower() in tl
        return {**it, "output": text[:400], "success": ok}
    with ThreadPoolExecutor(8) as ex: rows = list(ex.map(one, items))
    json.dump(rows, open(outp, "w"), indent=1, ensure_ascii=False); volume.commit(); print(f"[{name}] regression done acc={sum(r['success'] for r in rows)/len(rows):.3f}", flush=True)
    return True

def tugas_phase(name, out_dir, volume):
    outp = out_dir / "tugas.json"
    if outp.exists(): return True
    env = dict(os.environ, TUGAS_BASE_URL=f"http://127.0.0.1:{PORT}/v1", PYTHONPATH=str(W / "tugas-benchmark" / "src"))
    p = subprocess.run([sys.executable, str(W / "tugas_trace.py"), name, str(outp)], cwd=str(W), env=env, capture_output=True, text=True)
    (out_dir / "tugas.log").write_text((p.stdout or "")[-6000:] + "\n--ERR--\n" + (p.stderr or "")[-3000:])
    volume.commit(); print(f"[{name}] tugas rc={p.returncode}", flush=True)
    return outp.exists()

def summarize_all(name, out_dir, volume):
    from score import summarize
    s = {"name": name, "heval": {}}
    for p in sorted(out_dir.glob("heval_seed*.jsonl")):
        rows = [r for r in read_jsonl(p)]
        seed = p.stem.replace("heval_seed", "")
        s["heval"][seed] = {"n": len(rows), "complete": len({r["id"] for r in rows}) >= 406, "summary": summarize(rows) if rows else None}
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1, default=str)); volume.commit()

def run(name, adapter, deadline_s, seeds, volume, probe_n=0):
    t0 = time.time(); deadline = t0 + deadline_s
    out_dir = Path(f"/mnt/halo/eval/v3/{name}"); out_dir.mkdir(parents=True, exist_ok=True)
    prog = out_dir / "progress.json"
    def mark(**k):
        k.update(t=time.time(), elapsed=round(time.time() - t0)); prog.write_text(json.dumps(k)); volume.commit()
    proc, startup = start_vllm(name, adapter)
    mark(stage="vllm_up", startup_s=round(startup))
    try:
        if probe_n:  # quick throughput probe
            import run_eval
            items = [json.loads(l) for l in open(W / "heval" / "eval_v1.jsonl")][:probe_n]
            a = types.SimpleNamespace(model=name, base=f"http://127.0.0.1:{PORT}/v1", temperature=0, sample_seed=0, timeout=180)
            t1 = time.time()
            with ThreadPoolExecutor(16) as ex: rows = list(ex.map(lambda it: run_eval.run_item(it, a), items))
            return {"startup_s": startup, "probe_s": time.time() - t1, "n": len(rows), "ok": sum(r["success"] for r in rows),
                    "api_errors": sum(str(r.get("final", "")).startswith("API_ERROR") for r in rows), "sample": rows[0]["calls"]}
        heval_phase(name, seeds[0], 0.0 if seeds[0] == 0 else 0.3, out_dir, volume, deadline); mark(stage="heval_seed0_done")
        regression_phase(name, out_dir, volume); mark(stage="regression_done")
        tugas_phase(name, out_dir, volume); mark(stage="tugas_done")
        for sd in seeds[1:]:
            ok = heval_phase(name, sd, 0.3, out_dir, volume, deadline); mark(stage=f"heval_seed{sd}_{'done' if ok else 'partial_deadline'}")
            if not ok: break
        summarize_all(name, out_dir, volume); mark(stage="finished")
        return {"startup_s": startup, "wall_s": time.time() - t0}
    finally:
        proc.terminate()
