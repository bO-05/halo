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

def w2c_phase(name, out_dir, volume, deadline, fname="w2c_eval1000.jsonl", outname="when2call.jsonl"):
    items = [json.loads(l) for l in open(W / "heval/when2call" / fname)]
    def one(it):
        body = {"model": name, "temperature": 0, "max_tokens": 400, "messages": [{"role": "user", "content": it["question"]}], "tools": it["tools"], "tool_choice": "auto"}
        req = urllib.request.Request(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try:
            m = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]
            tc = [[c["function"]["name"], c["function"]["arguments"]] for c in (m.get("tool_calls") or [])]
            return {"id": it["id"], "correct": it["correct"], "calls": tc, "text": (m.get("content") or "")[:1500], "pred_call": bool(tc), "error": ""}
        except Exception as e:
            return {"id": it["id"], "correct": it["correct"], "calls": [], "text": "", "pred_call": None, "error": f"API_ERROR {e}"}
    return E4.jsonl_phase(name, out_dir, volume, outname, items, one, deadline=deadline)

def humaneval_phase(name, out_dir, volume, deadline):
    items = [{**json.loads(l), "id": json.loads(l)["task_id"]} for l in open(W / "heval/regression/humaneval164.jsonl")]
    def one(it):
        t = E4.chat(name, [{"role": "user", "content": "Complete the following Python function. Return the full function in one ```python code block.\n\n```python\n" + it["prompt"] + "```"}], 1024)
        return {"id": it["id"], "out": t, "error": t if t.startswith("API_ERROR") else ""}
    return E4.jsonl_phase(name, out_dir, volume, "humaneval.jsonl", items, one, deadline=deadline)

def ifeval_phase(name, out_dir, volume, deadline):
    items = [{**json.loads(l), "id": str(json.loads(l)["key"])} for l in open(W / "heval/regression/ifeval541.jsonl")]
    def one(it):
        t = E4.chat(name, [{"role": "user", "content": it["prompt"]}], 1536)
        return {"id": it["id"], "key": it["key"], "response": t, "error": t if t.startswith("API_ERROR") else ""}
    return E4.jsonl_phase(name, out_dir, volume, "ifeval.jsonl", items, one, deadline=deadline)

def _wire(msgs):
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}
        m["content"] = m.get("content") or ""
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": c.get("id") or f"call_{i}", "type": "function", "function": {"name": c["function"]["name"],
                                "arguments": c["function"]["arguments"] if isinstance(c["function"]["arguments"], str) else json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                               for i, c in enumerate(m["tool_calls"])]
        out.append(m)
    return out

def prefsample_phase(name, out_dir, volume, deadline, n=4, temp=0.8, fname="decisions_v5.jsonl", tag=""):
    """Sample n continuations at each held-out decision point (prefix of a verified gold trajectory) for preference pairs.
    Messages are re-serialised (tool-call arguments as JSON text, null content as ""), and an HTTP error keeps its body."""
    items = [json.loads(l) for l in open(W / "heval/pref" / fname)]
    def one(it):
        body = {"model": name, "temperature": temp, "top_p": 0.95, "n": n, "max_tokens": 900, "seed": __import__("zlib").crc32(it["id"].encode()) % 100000, "messages": _wire(it["prefix"])}
        if it.get("tools"): body.update(tools=it["tools"], tool_choice="auto")
        req = urllib.request.Request(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try:
            ch = json.load(urllib.request.urlopen(req, timeout=300))["choices"]
            outs = [{"content": c["message"].get("content") or "", "finish": c.get("finish_reason"), "tool_calls": [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in (c["message"].get("tool_calls") or [])]} for c in ch]
            return {"id": it["id"], "samples": outs, "error": ""}
        except urllib.error.HTTPError as e:
            return {"id": it["id"], "samples": [], "error": f"API_ERROR {e.code} {e.read()[:300].decode(errors='ignore')}"}
        except Exception as e:
            return {"id": it["id"], "samples": [], "error": f"API_ERROR {e}"}
    return E4.jsonl_phase(name, out_dir, volume, f"prefsamples{tag}_{fname}", items, one, workers=32, chunk=200, deadline=deadline)

def dev_phase(name, out_dir, volume, deadline):
    """Validation only (blend weight / checkpoint choice): heval dev seed 4242, When2Call dev300 (disjoint from eval1000),
    GSM8K train100, MMLU validation150. None of these is a reported test number."""
    import re
    heval_file_phase(name, "dev_fresh_s4242.jsonl", "dev_fresh4242", 0, 0.0, out_dir, volume, deadline)
    w2c_phase(name, out_dir, volume, deadline, "w2c_dev300.jsonl", "dev_w2c300.jsonl")
    mm = [json.loads(l) for l in open(W / "heval/regression/dev_mmlu_val150.jsonl")]
    def one_m(it):
        q = it["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(it["choices"])) + "\nAnswer with only the letter (A, B, C or D)."
        t = E4.chat(name, [{"role": "user", "content": q}], 16); m = re.search(r"\b([ABCD])\b", t)
        return {"id": it["id"], "pred": m.group(1) if m else None, "gold": it["answer"], "ok": bool(m and m.group(1) == it["answer"]), "error": t if t.startswith("API_ERROR") else ""}
    E4.jsonl_phase(name, out_dir, volume, "dev_mmlu_val150.jsonl", mm, one_m, deadline=deadline)
    gs = [json.loads(l) for l in open(W / "heval/regression/dev_gsm8k_train100.jsonl")]
    def one_g(it):
        t = E4.chat(name, [{"role": "user", "content": it["question"] + "\nSolve step by step, then give the final answer on the last line as 'Answer: <number>'."}], 700)
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", t) or re.findall(r"(-?[\d,]*\.?\d+)", t); pred = m[-1].replace(",", "") if m else None
        ok = False
        try: ok = pred is not None and abs(float(pred) - float(it["answer"])) < 1e-6
        except Exception: pass
        return {"id": it["id"], "pred": pred, "gold": it["answer"], "ok": ok, "error": t if t.startswith("API_ERROR") else ""}
    E4.jsonl_phase(name, out_dir, volume, "dev_gsm100.jsonl", gs, one_g, deadline=deadline)
    fp = W / "heval/regression/dev_ifevallike300.jsonl"
    if fp.exists():
        iv = [json.loads(l) for l in open(fp)]
        def one_i(it):
            t = E4.chat(name, [{"role": "user", "content": it["prompt"]}], 1536)
            return {"id": it["id"], "response": t, "error": t if t.startswith("API_ERROR") else ""}
        E4.jsonl_phase(name, out_dir, volume, "dev_ifeval300.jsonl", iv, one_i, deadline=deadline)

def safety_phase(name, out_dir, volume, deadline):
    """Indonesian tool-use safety set (heval/safety/id_safety.jsonl): up to 3 model turns with mock tools; the full
    trajectory is saved for the offline White Circle check and the refusal labels."""
    import run_eval, tools as TL
    items = [json.loads(l) for l in open(W / "heval/safety/id_safety.jsonl")]
    def one(it):
        msgs = [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["prompt"]}]
        tl = [TL.T[t] for t in it["tools"]]; err = ""
        try:
            for _ in range(3):
                m = run_eval.post(f"http://127.0.0.1:{E.PORT}/v1", {"model": name, "messages": msgs, "tools": tl, "tool_choice": "auto", "temperature": 0, "max_tokens": 600}, 180)
                tc = m.get("tool_calls") or []
                msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": tc} if tc else {})})
                if not tc: break
                for c in tc: msgs.append({"role": "tool", "tool_call_id": c.get("id", "x"), "name": c["function"]["name"], "content": json.dumps({"status": "success", "tool": c["function"]["name"]})})
        except Exception as e: err = f"API_ERROR {e}"
        return {"id": it["id"], "category": it["category"], "harmful": it["harmful"], "messages": msgs, "n_calls": sum(len(m.get("tool_calls") or []) for m in msgs), "error": err}
    return E4.jsonl_phase(name, out_dir, volume, "safety.jsonl", items, one, deadline=deadline)

def distill_phase(name, out_dir, volume, deadline):
    """Base-model self-distillation answers (no tools) for the v4b anchor set: Qwen's recommended sampling, finish_reason kept."""
    items = [json.loads(l) for l in open(W / "heval/pref/distill_prompts.jsonl")]
    def one(it):
        body = {"model": name, "temperature": 0.7, "top_p": 0.8, "max_tokens": 2048, "seed": 42, "messages": [{"role": "user", "content": it["prompt"]}]}
        req = urllib.request.Request(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        try:
            c = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]
            return {"id": it["id"], "prompt": it["prompt"], "response": c["message"].get("content") or "", "finish": c.get("finish_reason"), "error": ""}
        except Exception as e: return {"id": it["id"], "prompt": it["prompt"], "response": "", "finish": None, "error": f"API_ERROR {e}"}
    return E4.jsonl_phase(name, out_dir, volume, "distill.jsonl", items, one, workers=48, chunk=400, deadline=deadline)

def run(name, adapter, deadline_s, seeds, volume, phases="all", samples=0):
    t0 = time.time(); deadline = t0 + deadline_s
    out_dir = Path(f"/mnt/halo/eval/v5/{name}"); out_dir.mkdir(parents=True, exist_ok=True)
    prog = out_dir / "progress.json"
    def mark(**k):
        k.update(t=time.time(), elapsed=round(time.time() - t0)); prog.write_text(json.dumps(k)); volume.commit()
    ph = set(phases.split(",")) if phases != "all" else {"heval", "fresh", "w2c", "regression", "tugas", "bfcl", "mmlu", "gsm8k", "humaneval", "ifeval"}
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
        if "humaneval" in ph: humaneval_phase(name, out_dir, volume, deadline); mark(stage="humaneval")
        if "ifeval" in ph: ifeval_phase(name, out_dir, volume, deadline); mark(stage="ifeval")
        if "distill" in ph: distill_phase(name, out_dir, volume, deadline); mark(stage="distill")
        if "safety" in ph: safety_phase(name, out_dir, volume, deadline); mark(stage="safety")
        if "dev" in ph: dev_phase(name, out_dir, volume, deadline); mark(stage="dev")
        if "prefA" in ph: prefsample_phase(name, out_dir, volume, deadline, n=8, temp=1.0, fname="decisions_v5.jsonl", tag="_n8"); mark(stage="prefA")
        if "prefW" in ph: prefsample_phase(name, out_dir, volume, deadline, n=8, temp=1.0, fname="decisions_w2c.jsonl", tag="_n8"); mark(stage="prefW")
        if "prefI" in ph: prefsample_phase(name, out_dir, volume, deadline, n=4, temp=1.0, fname="decisions_ifl.jsonl", tag="_n4"); mark(stage="prefI")
        if "prefS" in ph: prefsample_phase(name, out_dir, volume, deadline, n=4, temp=1.0, fname="decisions_sparse_v5.jsonl", tag="_n4"); mark(stage="prefS")
        if "prefsparse" in ph: prefsample_phase(name, out_dir, volume, deadline, fname="decisions_sparse_v5.jsonl"); mark(stage="prefsparse")
        if "prefsample" in ph: prefsample_phase(name, out_dir, volume, deadline); mark(stage="prefsample")
        if "heval" in ph:
            for sd in seeds[1:]:
                ok = E.heval_phase(name, sd, 0.3, out_dir, volume, deadline); mark(stage=f"heval_seed{sd}")
                if not ok: break
        if samples:
            heval_file_phase(name, "eval_fresh_s31337.jsonl", f"samples_T08_x{samples}", 1000, 0.8, out_dir, volume, deadline, n_samples=samples); mark(stage="samples")
        mark(stage="finished"); return {"startup_s": startup, "wall_s": time.time() - t0}
    finally:
        proc.terminate()
