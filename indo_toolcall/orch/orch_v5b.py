"""Mixes full eval + v5b SMPO on the winner. Log logs/orch_v5b.log, state logs/orch_v5b_state.json."""
import json, os, time, re, sys, random, collections
from pathlib import Path
R = Path("/workspace/halo-ft-hf"); os.chdir(R); sys.path.insert(0, str(R)); import orch_v5 as O
O.STATE = R / "logs/orch_v5b_state.json"; O.st = json.loads(O.STATE.read_text()) if O.STATE.exists() else {}; st = O.st
O.log = log = lambda *a: open(R / "logs/orch_v5b.log", "a").write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
V4 = "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4/checkpoint-1236"; V4B = json.load(open("logs/orch_v4b_state.json"))["v4b_ckpt"]
MIXP = {m: f"/mnt/halo/checkpoints/v4mix-{m}" for m in ["mix55", "mix37", "mix46"]}
A, B = "fresh,w2c,heval,regression,tugas", "bfcl,mmlu,gsm8k,humaneval,ifeval,dev,safety"
def full_eval(name, path, label):
    return {**O.eval_spawn([(name, path)], A, label + "A"), **{k + "_B": v for k, v in O.eval_spawn([(name, path)], B, label + "B").items()}}
def boot_ci(x, y, n=10000):
    r = random.Random(0); d = [a - b for a, b in zip(x, y)]; N = len(d); s = sorted(sum(d[r.randrange(N)] for _ in range(N)) / N for _ in range(n)); return 100 * sum(d) / N, 100 * s[250], 100 * s[9750]
def select(models):
    txt = Path("results/eval_v5/report_v5b.txt").read_text(); rows = {}
    for m, ref, met, a, b, d, lo, hi in re.findall(r"^\s*(\S+) vs (\S+)\s+(\S+)\s+([\d.]+) -> ([\d.]+)\s+diff ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", txt, re.M):
        if ref == "base": rows.setdefault(m, {})[met] = (float(b), float(d), float(lo), float(hi))
    res = {}
    for m in models:
        r = rows.get(m, {}); bad = [k for k in ["mmlu300", "gsm8k150", "bfcl_ast", "when2call_calls_when_needed"] if k in r and r[k][3] < 0]
        for f in ["ifeval_scored.json", "humaneval_scored.json"]:
            try:
                x = json.load(open(f"results/eval_v5/{m}/{f}")); y = json.load(open(f"results/eval_v5/base/{f}")); ids = sorted(set(x) & set(y))
                d, lo, hi = boot_ci([float(x[i]) for i in ids], [float(y[i]) for i in ids]); r[f.split("_")[0]] = (None, d, lo, hi)
                if hi < 0: bad.append(f.split("_")[0])
            except Exception as e: log("ci fail", m, f, e)
        gain = sum(r.get(k, (0, 0, 0, 0))[1] for k in ["tugas_em", "bfcl_irrelevance", "when2call_acc"]) + 0.5 * r.get("when2call_no_hallucinated_call", (0, 0, 0, 0))[1]
        main_ok = r.get("heval_fresh_s31337", (99, 0, 0, 0))[0] >= 97.5
        res[m] = {"regressions": bad, "gain": round(gain, 2), "main_ok": main_ok, "rows": r}
    ok = [m for m in models if not res[m]["regressions"] and res[m]["main_ok"]]
    win = max(ok, key=lambda m: res[m]["gain"]) if ok else None
    Path("results/eval_v5/selection_v5b.json").write_text(json.dumps({"winner": win, "res": res}, indent=1)); log("selection", win, {m: (res[m]["regressions"], res[m]["gain"]) for m in models}); return win
def collect(models):
    for m in models: O.vol_get(f"/eval/v5/{m}", f"results/eval_v5/{m}")
    O.sh(f"{O.WCPY} eval5/score_general.py {' '.join(models)}", check=False)
    for m in models: O.sh(f"python3 eval5/w2c_judge.py results/eval_v5/{m}/when2call.jsonl", check=False)
    O.sh(f"{O.WCPY} eval5/dev_score.py base v3 v4 v4b {' '.join(models)}", check=False)
def main():
    if "spawned" not in st:
        O.sh("modal deploy modal_v5/app_v5.py")
        assert O.wait_call(O.spawn("halo-v5", "combine", V4, V4B, MIXP["mix46"], 0.4, 0.6), "combine mix46")
        jobs = {}
        for m, p in MIXP.items(): jobs.update({f"{m}{k[len(m):]}": v for k, v in full_eval(m, p, m).items()})
        jobs["samp_mix55"] = O.eval_spawn([("mix55", MIXP["mix55"])], "prefA,prefW,prefI,prefS", "samples_mix55")["mix55"]
        jobs["samp_base"] = O.eval_spawn([("base", "")], "prefA,prefW", "samples_base")["base"]
        st["spawned"] = jobs; O.save()
    J = st["spawned"]
    if "pairs" not in st:
        O.wait_call(J["samp_mix55"], "samples mix55"); O.wait_call(J["samp_base"], "samples base")
        O.vol_get("/eval/v5/mix55", "results/eval_v5/mix55"); O.vol_get("/eval/v5/base", "results/eval_v5/base")
        O.sh(f"{O.WCPY} gen/build_pref_v5b.py mix55 base")
        raw = [json.loads(l) for l in open("data/v5_pref/pairs_raw_v5b.jsonl")]
        with open("data/v5_pref/wc_in_chosen_v5b.jsonl", "w") as f:
            seen = set()
            for p in raw:
                k = p["id"].rsplit("_", 1)[0]
                if p["meta"]["wc_check_chosen"] and k not in seen: seen.add(k); f.write(json.dumps({"id": k, "prompt": p["prompt"], "completion": p["chosen"]}, ensure_ascii=False) + "\n")
        D = {json.loads(l)["id"]: json.loads(l) for l in open("heval/pref/decisions_sparse_v5.jsonl")}
        sp = Path("results/eval_v5/mix55/prefsamples_n4_decisions_sparse_v5.jsonl"); nerr = 0
        with open("data/v5_pref/wc_in_sparse_v5b.jsonl", "w") as f:
            for s in map(json.loads, open(sp)) if sp.exists() else []:
                if s["error"]: nerr += 1
                for j, x in enumerate(s["samples"]):
                    if x["tool_calls"] or not x["content"].strip() or x.get("finish") != "stop": continue
                    f.write(json.dumps({"id": f"{s['id']}#{j}", "prompt": D[s["id"]]["prefix"], "completion": [{"role": "assistant", "content": x["content"]}]}, ensure_ascii=False) + "\n")
        log("sparse sample errors", nerr)
        O.wc_score("data/v5_pref/wc_in_chosen_v5b.jsonl", "data/v5_pref/wc_chosen_v5b.jsonl"); O.wc_score("data/v5_pref/wc_in_sparse_v5b.jsonl", "data/v5_pref/wc_sparse_v5b.jsonl")
        badc = {r["id"] for r in map(json.loads, open("data/v5_pref/wc_chosen_v5b.jsonl")) if r["score"] is not None and r["score"] < 1}
        pairs = [p for p in raw if not (p["meta"]["wc_check_chosen"] and p["id"].rsplit("_", 1)[0] in badc)]
        wcs = {r["id"]: r for r in map(json.loads, open("data/v5_pref/wc_sparse_v5b.jsonl")) if r["score"] is not None}
        txt = {x["id"]: x for x in map(json.loads, open("data/v5_pref/wc_in_sparse_v5b.jsonl"))}; byd = collections.defaultdict(list)
        for k, r in wcs.items(): byd[k.split("#")[0]].append((r, txt[k]))
        nsp = 0
        for did, lst in byd.items():
            good = [t for r, t in lst if r["score"] == 1]; bad = [t for r, t in lst if r.get("unsupported_claim")]
            if good and bad:
                pairs.append({"id": f"{did}_wc", "prompt": D[did]["prefix"], "chosen": good[0]["completion"], "rejected": bad[0]["completion"], "tools": D[did]["tools"],
                              "meta": {"src": "sparse_wc", "family": D[did]["family"], "lang": D[did]["lang"], "reason": "wc_unsupported_claim", "rejected_from": "policy"}}); nsp += 1
        def wire(m):
            m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}; m["content"] = m.get("content") or ""
            if m.get("tool_calls"): m["tool_calls"] = [{"id": c.get("id") or f"call_{i}", "type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"] if isinstance(c["function"]["arguments"], str) else json.dumps(c["function"]["arguments"], ensure_ascii=False)}} for i, c in enumerate(m["tool_calls"])]
            return m
        # cap per source so abstention pairs (W2C) cannot swamp the run and push the model toward not calling tools
        rr = random.Random(7); rr.shuffle(pairs); CAP = {"w2c": 1000, "gen": 1800}; cnt = collections.Counter(); kept_p = []
        for p in pairs:
            k = p["meta"]["src"]
            if cnt[k] < CAP.get(k, 10**9): cnt[k] += 1; kept_p.append(p)
        pairs = kept_p
        random.Random(42).shuffle(pairs)
        with open("data/v5_pref/pairs_train.jsonl", "w") as f:
            for p in pairs: f.write(json.dumps({"prompt": [wire(m) for m in p["prompt"]], "chosen": [wire(m) for m in p["chosen"]], "rejected": [wire(m) for m in p["rejected"]], "tools": json.dumps(p["tools"], ensure_ascii=False)}, ensure_ascii=False) + "\n")
        with open("data/v5_pref/pairs_meta_v5b.jsonl", "w") as f:
            for p in pairs: f.write(json.dumps({"id": p["id"], **p["meta"]}, ensure_ascii=False) + "\n")
        st["pairs"] = {"n": len(pairs), "raw": len(raw), "chosen_flagged_dropped_ids": len(badc), "sparse_wc": nsp, "sparse_errors": nerr,
                       "by_src": collections.Counter(p["meta"]["src"] for p in pairs)}; O.save(); log("pairs", st["pairs"])
    if "win" not in st:
        for k, cid in J.items(): O.wait_call(cid, "eval " + k)
        ms = list(MIXP); collect(ms)
        O.sh(f"python3 eval5/report.py --models base,v3,v4,v4b,{','.join(ms)} --refs base,v3 --out results/eval_v5/report_v5b.json > results/eval_v5/report_v5b.txt 2>&1", check=False)
        st["win"] = select(ms); O.save()
    if not st["win"]: log("NO CANDIDATE PASSES; stop before SMPO"); return
    if st["pairs"]["n"] < 1000: log("TOO FEW PAIRS", st["pairs"]["n"], "; stop before SMPO"); return
    W = st["win"]; MERGED = f"/mnt/halo/merged/qwen3-4b-{W}"; OUTD = f"/mnt/halo/checkpoints/smpo-qwen3-4b-id-toolcall-lora-v5-{W}-r3"
    if "smpo" not in st:
        if "merged" not in st:  # /mnt/halo/merged/qwen3-4b-mix55 already exists (17:22); do not remerge
            import modal
            have = any(e.path.rstrip("/").endswith(f"merged/qwen3-4b-{W}") for e in modal.Volume.from_name("halo-runs").listdir("/merged"))
            if not have: assert O.wait_call(O.spawn("halo-v5", "merge", MIXP[W], MERGED), "merge " + W)
            st["merged"] = MERGED; O.save()
        y = Path("modal_v5/smpo_v5.yaml").read_text(); y = re.sub(r"(?m)^model_name_or_path: .*$", f"model_name_or_path: {MERGED}", y)
        if f"output_dir: {OUTD}" not in y: y = re.sub(r"(?m)^output_dir: .*$", f"output_dir: {OUTD}", y)
        Path("modal_v5/smpo_v5.yaml").write_text(y)
        O.sh("modal deploy modal_v5/app_train_v5.py")
        st["smpo"] = O.spawn("halo-v5", "smpo", ""); O.save(); O.spend(event="smpo_v5b_spawn", gpu="H100", n_pairs=st["pairs"]["n"], base=W, est_usd=4.0)
    if "v5" not in st:
        r = O.wait_call(st["smpo"], "smpo", 300); O.spend(event="smpo_v5b_done", usd_est=(r or {}).get("usd_est"), rc=(r or {}).get("rc"))
        if not r or r.get("rc"):
            O.vol_get("/logs", "results/v5_smpo_log"); log("SMPO FAILED; see results/v5_smpo_log/run.log"); st["v5"] = None; O.save(); return
        ck = O.latest_ckpt(OUTD); V5 = f"/mnt/halo/checkpoints/v5-{W}-combined"
        assert O.wait_call(O.spawn("halo-v5", "combine", MIXP[W], ck, V5, 1.0, 1.0), "combine v5")
        st["v5"] = V5; st["v5_smpo_ckpt"] = ck; st["v5_evals"] = full_eval("v5", V5, "v5"); O.save()
    for k, cid in st["v5_evals"].items(): O.wait_call(cid, "eval v5 " + k)
    collect(["v5"])
    O.sh(f"python3 eval5/report.py --models base,v3,v4b,{W},v5 --refs base,v3,{W} --out results/eval_v5/report_v5final.json > results/eval_v5/report_v5final.txt 2>&1", check=False)
    st["finished"] = time.time(); O.save(); log("V5B FINISHED")
if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; log("ERROR", traceback.format_exc()[-1500:])
