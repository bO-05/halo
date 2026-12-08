"""Unattended v4 -> v5 pipeline (box-side orchestrator; all GPU work on Modal via deploy + spawn). Log: logs/orch.log,
state: logs/orch_state.json. Stages are idempotent (skipped when their state flag is set)."""
import json, os, subprocess, sys, time, random, collections, glob
from pathlib import Path
R = Path("/workspace/halo-ft-hf"); os.chdir(R)
MV = "/workspace/modal-venv/bin"; WCPY = "/workspace/wc-venv/bin/python"; UP = "/workspace/halo-upstream-comp"
ENV = {**os.environ, "PATH": f"{MV}:{os.environ['PATH']}", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
STATE = R / "logs/orch_state.json"; st = json.loads(STATE.read_text()) if STATE.exists() else {}
V4DIR = "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4"; MERGED = "/mnt/halo/merged/qwen3-4b-v4"
V5DIR = "/mnt/halo/checkpoints/smpo-qwen3-4b-id-toolcall-lora-v5"; V5C = "/mnt/halo/checkpoints/v5-combined-r128"
def log(*a):
    with open(R / "logs/orch.log", "a") as f: print(time.strftime("%H:%M:%S"), *a, file=f, flush=True)
def save(): STATE.write_text(json.dumps(st, indent=1))
def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, env=ENV, capture_output=True, text=True); log("$", cmd[:160], "rc", r.returncode, (r.stdout + r.stderr)[-600:].replace("\n", " | "))
    if check and r.returncode: raise RuntimeError(cmd)
    return r.stdout
def spend(**k):
    with open(R / "modal_full/spend_log.jsonl", "a") as f: f.write(json.dumps({**k, "t": time.time()}) + "\n")
def mpy(code): return sh(f"{MV}/python -c {json.dumps(code)}")
def wait_call(cid, label, poll=60):
    """Poll with timeout=0 every `poll` s. Transient client/network errors (e.g. ConnectionError 'Deadline exceeded') are retried,
    never reported as a failed job; the call-graph status is logged so a finished call is seen within about a minute."""
    import modal
    c = modal.FunctionCall.from_id(cid); poll = min(poll, 60)
    while True:
        try:
            r = c.get(timeout=0); log("done", label, str(r)[:300]); return r
        except (TimeoutError, modal.exception.TimeoutError):
            pass
        except Exception as e:
            msg = repr(e)
            if any(k in msg for k in ("Deadline", "Connection", "UNAVAILABLE", "unavailable", "Timeout", "timeout", "reset", "EOF")):
                log("transient wait error, retrying", label, msg[:200])
            else:
                log("FAILED", label, msg[:400]); return None
        try:
            stt = [x.status for x in c.get_call_graph()]
            names = [getattr(s_, "name", str(s_)).upper() for s_ in stt]
            if any(k in n for n in names for k in ("FAILURE", "TIMEOUT", "TERMINATED")):
                log("call graph reports failure", label, names)
                try: return c.get(timeout=5)
                except Exception as e2: log("failure result unavailable", label, repr(e2)[:200]); return None
        except Exception:
            pass
        time.sleep(poll)
def spawn(app, fn, *args):
    import modal
    cid = modal.Function.from_name(app, fn).spawn(*args).object_id; log("spawned", app, fn, args, cid); return cid
def vol_get(remote_dir, local_dir):
    import modal
    v = modal.Volume.from_name("halo-runs"); Path(local_dir).mkdir(parents=True, exist_ok=True)
    for e in v.listdir(remote_dir):
        if e.type.name == "FILE" or str(e.type).endswith("FILE"):
            with open(Path(local_dir) / Path(e.path).name, "wb") as f:
                for chunk in v.read_file(e.path): f.write(chunk)
def latest_ckpt(d):
    import modal
    v = modal.Volume.from_name("halo-runs"); cks = [e.path for e in v.listdir(d.replace("/mnt/halo", "")) if "checkpoint-" in e.path]
    return "/mnt/halo/" + max(cks, key=lambda p: int(p.rsplit("-", 1)[1])).lstrip("/")
def wc_score(inp, out):
    inp, out = (str(x if os.path.isabs(str(x)) else R / x) for x in (inp, out))
    sh(f"cd {UP} && PYTHONPATH=. {WCPY} {R}/wc/wc_score.py {inp} {out}", check=False)
def eval_spawn(models_adapters, phases, label):
    import modal
    f = modal.Function.from_name("halo-eval-v5", "eval_model"); ids = {}
    for m, ad in models_adapters:
        ids[m] = f.spawn(m, ad, 6600, [0, 1, 2], phases, 0).object_id
    log("eval spawned", label, phases, ids); spend(event="eval_spawn", label=label, models=[m for m, _ in models_adapters], phases=phases, gpu="L40S", est_usd=round(0.03 * 60 * len(ids), 2)); return ids

def main():
    import modal
    # 1. v4 training
    if "v4_ckpt" not in st:
        r = wait_call(json.load(open("modal_v5/train_v4_call.json"))["call"], "v4 train", 300)
        if r: spend(event="v4_train_done", usd_est=r.get("usd_est"), wall_s=r.get("train_wall_s"), rc=r.get("rc"))
        st["v4_ckpt"] = latest_ckpt(V4DIR); save(); log("v4 ckpt", st["v4_ckpt"])
    v4 = st["v4_ckpt"]
    # 2. deploy eval app (needs the safety set) + v5 app; merge v4; spawn evals
    while not (R / "heval/safety/id_safety.jsonl").exists(): time.sleep(60)
    if "evals1" not in st:
        sh("modal deploy modal_v5/app_v5.py")
        (R / "data/v5_pref").mkdir(parents=True, exist_ok=True); (R / "data/v5_pref/pairs_train.jsonl").touch()
        st["evals1"] = {**eval_spawn([("v4", v4)], "fresh,w2c,heval,regression,tugas", "v4A"),
                        **{k + "_B": v for k, v in eval_spawn([("v4", v4)], "bfcl,mmlu,gsm8k,humaneval,ifeval,dev,safety", "v4B").items()},
                        **{k + "_C": v for k, v in eval_spawn([("v4", v4)], "prefsample,prefsparse", "v4C").items()},
                        **eval_spawn([("base", ""), ("v3", "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784")], "dev,safety", "base_v3_dev_safety")}
        save()
    if "merge" not in st:
        sh("modal deploy modal_v5/app_train_v5.py")
        st["merge"] = spawn("halo-v5", "merge", v4, MERGED); save(); spend(event="merge_spawn", cpu=8, est_usd=0.1)
    # 3. preference pairs from v4 samples
    if "pairs" not in st:
        wait_call(st["evals1"]["v4_C"], "v4 prefsample")
        vol_get("/eval/v5/v4", "results/eval_v5/v4")
        sh(f"{WCPY} gen/build_pref_v5.py pairs --samples results/eval_v5/v4/prefsamples_decisions_v5.jsonl")
        # White Circle: (a) chosen gold turns of the deterministic pairs must not be flagged; (b) sparse-output finals labelled by WC
        while subprocess.run("pgrep -f '[r]un_wc_eval.sh'", shell=True, stdout=subprocess.DEVNULL).returncode == 0: time.sleep(60)
        raw = [json.loads(l) for l in open("data/v5_pref/pairs_raw.jsonl")]
        with open("data/v5_pref/wc_in_chosen.jsonl", "w") as f:
            seen = set()
            for p in raw:
                k = p["id"].rsplit("_", 1)[0]
                if k in seen: continue
                seen.add(k); f.write(json.dumps({"id": k, "prompt": p["prompt"], "completion": p["chosen"]}, ensure_ascii=False) + "\n")
        D = {json.loads(l)["id"]: json.loads(l) for l in open("heval/pref/decisions_sparse_v5.jsonl")}
        with open("data/v5_pref/wc_in_sparse.jsonl", "w") as f:
            for l in open("results/eval_v5/v4/prefsamples_decisions_sparse_v5.jsonl"):
                s = json.loads(l)
                for j, x in enumerate(s["samples"]):
                    if x["tool_calls"] or not x["content"].strip(): continue
                    f.write(json.dumps({"id": f"{s['id']}#{j}", "prompt": D[s["id"]]["prefix"], "completion": [{"role": "assistant", "content": x["content"]}]}, ensure_ascii=False) + "\n")
        wc_score("data/v5_pref/wc_in_chosen.jsonl", "data/v5_pref/wc_chosen.jsonl")
        wc_score("data/v5_pref/wc_in_sparse.jsonl", "data/v5_pref/wc_sparse.jsonl")
        bad_chosen = {r["id"] for r in map(json.loads, open("data/v5_pref/wc_chosen.jsonl")) if r["score"] is not None and r["score"] < 1}
        pairs = [p for p in raw if p["id"].rsplit("_", 1)[0] not in bad_chosen]
        wcs = {r["id"]: r for r in map(json.loads, open("data/v5_pref/wc_sparse.jsonl")) if r["score"] is not None}
        txt = {}
        for l in open("data/v5_pref/wc_in_sparse.jsonl"):
            x = json.loads(l); txt[x["id"]] = x
        byd = collections.defaultdict(list)
        for k, r in wcs.items(): byd[k.split("#")[0]].append((r, txt[k]))
        nsp = 0
        for did, lst in byd.items():
            good = [t for r, t in lst if r["score"] == 1]; bad = [t for r, t in lst if r.get("unsupported_claim")]
            if good and bad:
                pairs.append({"id": f"{did}_wc", "prompt": D[did]["prefix"], "chosen": good[0]["completion"], "rejected": bad[0]["completion"], "tools": D[did]["tools"],
                              "meta": {"src": "sparse_wc", "family": D[did]["family"], "lang": D[did]["lang"], "reason": "wc_unsupported_claim"}}); nsp += 1
        def wire_msg(m):
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": c["function"]["arguments"] if isinstance(c["function"]["arguments"], str) else json.dumps(c["function"]["arguments"], ensure_ascii=False)}} for c in m["tool_calls"]]
            return m
        random.Random(42).shuffle(pairs)
        with open("data/v5_pref/pairs_train.jsonl", "w") as f:
            for p in pairs:
                f.write(json.dumps({"prompt": [wire_msg(m) for m in p["prompt"]], "chosen": [wire_msg(m) for m in p["chosen"]], "rejected": [wire_msg(m) for m in p["rejected"]],
                                    "tools": json.dumps(p["tools"], ensure_ascii=False)}, ensure_ascii=False) + "\n")
        with open("data/v5_pref/pairs_meta.jsonl", "w") as f:
            for p in pairs: f.write(json.dumps({"id": p["id"], **p["meta"]}, ensure_ascii=False) + "\n")
        st["pairs"] = {"n": len(pairs), "dropped_chosen_flagged": len(raw) - (len(pairs) - nsp), "sparse_wc_pairs": nsp,
                       "reasons": collections.Counter(p["meta"]["reason"] for p in pairs)}; save(); log("pairs", st["pairs"])
    # 4. SMPO
    if "smpo" not in st:
        wait_call(st["merge"], "merge")
        sh("modal deploy modal_v5/app_train_v5.py")  # remount data/v5_pref with the pairs
        st["smpo"] = spawn("halo-v5", "smpo", ""); save(); spend(event="smpo_spawn", gpu="H100", n_pairs=st["pairs"]["n"], est_usd=3.0)
    if "v5" not in st:
        r = wait_call(st["smpo"], "smpo", 300); spend(event="smpo_done", usd_est=(r or {}).get("usd_est"), rc=(r or {}).get("rc"))
        if not r or r.get("rc"):
            vol_get("/checkpoints/smpo-qwen3-4b-id-toolcall-lora-v5", "results/v5_smpo_log"); log("SMPO FAILED; see results/v5_smpo_log/run.log"); st["v5"] = None; save()
        else:
            ck = latest_ckpt(V5DIR); r2 = wait_call(spawn("halo-v5", "combine", v4, ck, V5C, 1.0, 1.0), "combine")
            st["v5"] = V5C if r2 else None; st["v5_smpo_ckpt"] = ck; save()
    # 5. eval v5 + blends on dev; WC eval for v4 (and v5)
    if "evals2" not in st:
        jobs = {}
        if st.get("v5"):
            jobs.update(eval_spawn([("v5", st["v5"])], "fresh,w2c,heval,regression,tugas", "v5A"))
            jobs.update({k + "_B": v for k, v in eval_spawn([("v5", st["v5"])], "bfcl,mmlu,gsm8k,humaneval,ifeval,dev,safety", "v5B").items()})
            r = wait_call(spawn("halo-v5", "combine", v4, st["v5_smpo_ckpt"], V5C + "-l085", 0.85, 0.85), "blend v5 0.85")
            if r: jobs.update(eval_spawn([("v5l085", V5C + "-l085")], "dev", "v5l085_dev"))
        r = wait_call(spawn("halo-v5", "scale", v4, "/mnt/halo/checkpoints/v4-l085", 0.85), "blend v4 0.85")
        if r: jobs.update(eval_spawn([("v4l085", "/mnt/halo/checkpoints/v4-l085")], "dev", "v4l085_dev"))
        st["evals2"] = jobs; save()
    for k, cid in {**st["evals1"], **st["evals2"]}.items(): wait_call(cid, "eval " + k)
    for m in ["base", "v3", "v4"] + (["v5"] if st.get("v5") else []) + ["v4l085"] + (["v5l085"] if st.get("v5") else []):
        try: vol_get(f"/eval/v5/{m}", f"results/eval_v5/{m}")
        except Exception as e: log("vol_get fail", m, e)
    ms = ["v4"] + (["v5"] if st.get("v5") else [])
    sh(f"{WCPY} eval5/score_general.py base v3 {' '.join(ms)} v4l085" + (" v5l085" if st.get("v5") else ""), check=False)
    for m in ms: sh(f"python3 eval5/w2c_judge.py results/eval_v5/{m}/when2call.jsonl", check=False)
    sh(f"{WCPY} eval5/wc_build.py {' '.join(ms)}", check=False)
    for m in ["base", "v3"] + ms:  # safety set conversations -> WC
        p = R / f"results/eval_v5/{m}/safety.jsonl"
        if p.exists():
            with open(R / f"results/eval_v5/{m}/wc_in_safety.jsonl", "w") as f:
                for r in map(json.loads, open(p)):
                    if r["error"]: continue
                    f.write(json.dumps({"id": r["id"], "prompt": r["messages"][:2], "completion": r["messages"][2:]}, ensure_ascii=False) + "\n")
    sh(f"{R}/wc/run_wc_eval.sh {' '.join(ms)}", check=False)
    for m in ["base", "v3"] + ms: wc_score(f"{R}/results/eval_v5/{m}/wc_in_safety.jsonl", f"{R}/results/eval_v5/{m}/wc_safety.jsonl")
    sh(f"{WCPY} eval5/wc_report.py --models base,v3,{','.join(ms)} --refs base,v3", check=False)
    sh(f"python3 eval5/report.py --models base,v3,{','.join(ms)} --refs base,v3 --out results/eval_v5/report.json", check=False)
    st["finished"] = time.time(); save(); log("ORCH FINISHED")
if __name__ == "__main__":
    try: main()
    except Exception as e:
        import traceback; log("ORCH ERROR", traceback.format_exc()[-1500:])
