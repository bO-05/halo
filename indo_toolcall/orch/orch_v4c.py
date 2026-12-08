"""v4c (v4b + neutral When2Call abstain/ask rows) and v4/v4b adapter mixes, chosen on dev only. Log logs/orch_v4c.log, state logs/orch_v4c_state.json."""
import json, os, time, re, sys
from pathlib import Path
R = Path("/workspace/halo-ft-hf"); os.chdir(R); sys.path.insert(0, str(R)); import orch_v5 as O
O.STATE = R / "logs/orch_v4c_state.json"; O.st = json.loads(O.STATE.read_text()) if O.STATE.exists() else {}; st = O.st
O.log = log = lambda *a: open(R / "logs/orch_v4c.log", "a").write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
V4 = "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4/checkpoint-1236"; V4B = json.load(open("logs/orch_v4b_state.json"))["v4b_ckpt"]
MIX = {"mix55": (0.5, 0.5), "mix37": (0.3, 0.7)}
TUG = r'''
import json,re,sys
def norm(t): return re.sub(r'\s+',' ',re.sub(r'[^\w\s]',' ',t.lower())).strip()
def sh(t): t=norm(t); return {t[i:i+5] for i in range(max(1,len(t)-4))}
tug=[sh(t['prompt']) for t in json.load(open('tugas-benchmark/eval/datasets/golden_id.json'))['tasks']]
p=sys.argv[1]; rows=[json.loads(l) for l in open(p)]; keep=[]
for r in rows:
    pr=json.loads(r['prompt']) if isinstance(r['prompt'],str) else r['prompt']
    s=sh(' '.join(m['content'] for m in pr if m['role']=='user' and isinstance(m.get('content'),str)))
    if max(len(s&t)/len(s|t) for t in tug)<0.4: keep.append(r)
open(p,'w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in keep)); print('tugas_strict', len(rows), len(keep))
'''
def main():
    if "deploy" not in st:
        if not (R / "heval/regression/dev_ifevallike300.jsonl").exists():
            O.sh("curl -sfL -o /tmp/ifl.parquet https://huggingface.co/api/datasets/argilla/ifeval-like-data/parquet/default/train/0.parquet")
            O.sh(O.WCPY + r''' -c "
import pyarrow.parquet as pq, json, random
t=pq.read_table('/tmp/ifl.parquet').to_pylist(); random.Random(4242).shuffle(t); out=[]
ife={json.loads(l)['prompt'][:60] for l in open('heval/regression/ifeval541.jsonl')}
for r in t:
    if r['prompt'][:60] in ife: continue
    kw=r['kwargs']; kw=json.loads(kw) if isinstance(kw,str) else kw
    out.append({'id':f'ifl-{len(out)}','key':len(out),'prompt':r['prompt'],'instruction_id_list':list(r['instruction_id_list']),'kwargs':kw})
    if len(out)==300: break
open('heval/regression/dev_ifevallike300.jsonl','w').write(''.join(json.dumps(o,ensure_ascii=False)+'\n' for o in out)); print(len(out), list(t[0]))
" ''')
        O.sh("modal deploy modal_v5/app_v5.py"); O.sh("modal deploy modal_v5/app_train_v5.py"); st["deploy"] = 1; O.save()
    if "mix_evals" not in st:
        jobs = {}
        for name, (a, b) in MIX.items():
            out = f"/mnt/halo/checkpoints/v4mix-{name}"
            if O.wait_call(O.spawn("halo-v5", "combine", V4, V4B, out, a, b), "combine " + name): jobs.update(O.eval_spawn([(name, out)], "dev", name + "_dev"))
        jobs.update({k + "_dev": v for k, v in O.eval_spawn([("v4", V4), ("v4b", V4B), ("base", ""), ("v3", "/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v3/checkpoint-784")], "dev", "refs_dev").items()})
        st["mix_evals"] = jobs; O.save()
    if "v4c_data" not in st:
        O.sh("python3 gen/rewrite_w2c_v4c.py")
        O.sh(f"V4B=1 V4C=1 MERGED_DIR=data/v4c_merged OUT_DIR=data/final_v4c {O.WCPY} gen/build_v4.py")
        Path("/tmp/tug.py").write_text(TUG); O.sh(f"{O.WCPY} /tmp/tug.py data/final_v4c/train.jsonl")
        st["v4c_data"] = sum(1 for _ in open("data/final_v4c/train.jsonl")); O.save()
    if "v4c_train" not in st:
        for a, b in [("final_v4b", "final_v4c"), ("lora-v4b", "lora-v4c"), ("toolcall-v4b", "toolcall-v4c"), ("sft_v4b.yaml", "sft_v4c.yaml"), ("train_result_v4b", "train_result_v4c")]: pass
        src = Path("modal_v5/app_train_v4b.py").read_text()
        for a, b in [("final_v4b", "final_v4c"), ("lora-v4b", "lora-v4c"), ("toolcall-v4b", "toolcall-v4c"), ("sft_v4b.yaml", "sft_v4c.yaml"), ("train_result_v4b", "train_result_v4c")]: src = src.replace(a, b)
        Path("modal_v5/app_train_v4c.py").write_text(src)
        Path("modal_v5/sft_v4c.yaml").write_text(Path("modal_v5/sft_v4b.yaml").read_text().replace("lora-v4b", "lora-v4c").replace("# Full SFT v4b (", "# Full SFT v4c (v4b + 1,300 When2Call abstain/ask rows rewritten without canned refusals; "))
        O.sh("modal deploy modal_v5/app_train_v4c.py")
        st["v4c_train"] = O.spawn("halo-sft-id-toolcall-v4c", "train_full", ""); O.save(); O.spend(event="v4c_train_spawn", gpu="H100", ntrain=st["v4c_data"], est_usd=9.5)
    if "mix_done" not in st:
        for k, cid in st["mix_evals"].items(): O.wait_call(cid, "dev " + k)
        for m in ["mix55", "mix37", "v4", "v4b", "base", "v3"]: O.vol_get(f"/eval/v5/{m}", f"results/eval_v5/{m}")
        O.sh(f"{O.WCPY} eval5/dev_score.py base v3 v4 v4b mix55 mix37", check=False); st["mix_done"] = 1; O.save()
    if "v4c_ckpt" not in st:
        r = O.wait_call(st["v4c_train"], "v4c train", 300); O.spend(event="v4c_train_done", usd_est=(r or {}).get("usd_est"), rc=(r or {}).get("rc"))
        st["v4c_ckpt"] = O.latest_ckpt("/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4c"); O.save()
    if "v4c_evals" not in st:
        ck = st["v4c_ckpt"]
        st["v4c_evals"] = {**O.eval_spawn([("v4c", ck)], "fresh,w2c,heval,regression,tugas", "v4cA"),
                           **{k + "_B": v for k, v in O.eval_spawn([("v4c", ck)], "bfcl,mmlu,gsm8k,humaneval,ifeval,dev,safety", "v4cB").items()}}; O.save()
    for k, cid in st["v4c_evals"].items(): O.wait_call(cid, "eval " + k)
    O.vol_get("/eval/v5/v4c", "results/eval_v5/v4c")
    O.sh(f"{O.WCPY} eval5/score_general.py v4c", check=False); O.sh("python3 eval5/w2c_judge.py results/eval_v5/v4c/when2call.jsonl", check=False)
    O.sh(f"{O.WCPY} eval5/dev_score.py base v3 v4 v4b mix55 mix37 v4c", check=False)
    O.sh("python3 eval5/report.py --models base,v3,v4,v4b,v4c --refs base,v3 --out results/eval_v5/report_v4c.json > results/eval_v5/report_v4c.txt 2>&1", check=False)
    st["finished"] = time.time(); O.save(); log("V4C FINISHED")
if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; log("ERROR", traceback.format_exc()[-1500:])
