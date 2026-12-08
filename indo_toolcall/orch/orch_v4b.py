"""v4b: base self-distillation anchor + v4 recipe minus When2Call text rows -> SFT on H100 -> eval. Log logs/orch_v4b.log, state logs/orch_v4b_state.json."""
import json, os, subprocess, time, random, re, sys
from pathlib import Path
R = Path("/workspace/halo-ft-hf"); os.chdir(R)
sys.path.insert(0, str(R)); import orch_v5 as O
O.STATE = R / "logs/orch_v4b_state.json"; O.st = json.loads(O.STATE.read_text()) if O.STATE.exists() else {}
st = O.st; log = lambda *a: open(R / "logs/orch_v4b.log", "a").write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
O.log = log
def main():
    if "distill_call" not in st:
        if not (R / "heval/pref/distill_prompts.jsonl").exists():
            O.sh("curl -sfL -o /tmp/tulu_if.parquet https://huggingface.co/api/datasets/allenai/tulu-3-sft-personas-instruction-following/parquet/default/train/0.parquet")
            O.sh(f"""{O.WCPY} -c "
import pyarrow.parquet as pq, json, random
t=pq.read_table('/tmp/tulu_if.parquet').to_pylist(); random.Random(42).shuffle(t)
with open('heval/pref/distill_prompts.jsonl','w') as f:
    for i,r in enumerate(t[:4500]): f.write(json.dumps({{'id':f'tif-{{i}}','prompt':r['prompt']}},ensure_ascii=False)+'\\n')
" """)
        O.sh("modal deploy modal_v5/app_v5.py")
        st["distill_call"] = O.eval_spawn([("base", "")], "distill", "base_distill")["base"]; O.save()
    if "v4b_data" not in st:
        O.wait_call(st["distill_call"], "distill")
        O.vol_get("/eval/v5/base", "results/eval_v5/base")
        (R / "data/v4b_distill").mkdir(parents=True, exist_ok=True); kept = 0
        REF = re.compile(r"^\s*(I'm sorry|I can't|I cannot|Sorry|I am unable|I'm unable)", re.I)
        with open("data/v4b_distill/kept.jsonl", "w") as f:
            for r in map(json.loads, open("results/eval_v5/base/distill.jsonl")):
                if r["error"] or r["finish"] != "stop" or len(r["response"]) < 20 or REF.match(r["response"]) or "<tool_call>" in r["response"]: continue
                f.write(json.dumps({"prompt": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}], "tools": [],
                                    "meta": {"lang": "en", "kind": "notool", "tags": ["v4b:base_distill", "family:base_distill"], "source": "tulu3_personas_if+qwen3_4b_base_answer"}}, ensure_ascii=False) + "\n"); kept += 1
        log("distill kept", kept)
        O.sh(f"V4B=1 MERGED_DIR=data/v4b_merged OUT_DIR=data/final_v4b {O.WCPY} gen/build_v4.py")
        # strict TUGAS decontamination, as for v4
        O.sh(f"""{O.WCPY} -c "
import json,re
def norm(t): return re.sub(r'\\s+',' ',re.sub(r'[^\\w\\s]',' ',t.lower())).strip()
def sh(t): t=norm(t); return {{t[i:i+5] for i in range(max(1,len(t)-4))}}
tug=[sh(t['prompt']) for t in json.load(open('tugas-benchmark/eval/datasets/golden_id.json'))['tasks']]
p='data/final_v4b/train.jsonl'; rows=[json.loads(l) for l in open(p)]; keep=[]
for r in rows:
    pr=json.loads(r['prompt']) if isinstance(r['prompt'],str) else r['prompt']
    s=sh(' '.join(m['content'] for m in pr if m['role']=='user' and isinstance(m.get('content'),str)))
    if max(len(s&t)/len(s|t) for t in tug)<0.4: keep.append(r)
open(p,'w').write(''.join(json.dumps(r,ensure_ascii=False)+'\\n' for r in keep)); print('tugas_strict', len(rows), len(keep))
" """)
        st["v4b_data"] = sum(1 for _ in open("data/final_v4b/train.jsonl")); O.save(); log("v4b train rows", st["v4b_data"])
    if "v4b_train" not in st:
        O.sh("modal deploy modal_v5/app_train_v4b.py")
        st["v4b_train"] = O.spawn("halo-sft-id-toolcall-v4b", "train_full", ""); O.save(); O.spend(event="v4b_train_spawn", gpu="H100", ntrain=st["v4b_data"], est_usd=9.5)
    if "v4b_ckpt" not in st:
        r = O.wait_call(st["v4b_train"], "v4b train", 300); O.spend(event="v4b_train_done", usd_est=(r or {}).get("usd_est"), rc=(r or {}).get("rc"))
        st["v4b_ckpt"] = O.latest_ckpt("/mnt/halo/checkpoints/sft-qwen3-4b-id-toolcall-lora-v4b"); O.save()
    if "v4b_evals" not in st:
        ck = st["v4b_ckpt"]
        st["v4b_evals"] = {**O.eval_spawn([("v4b", ck)], "fresh,w2c,heval,regression,tugas", "v4bA"),
                           **{k + "_B": v for k, v in O.eval_spawn([("v4b", ck)], "bfcl,mmlu,gsm8k,humaneval,ifeval,dev,safety", "v4bB").items()}}; O.save()
    for k, cid in st["v4b_evals"].items(): O.wait_call(cid, "eval " + k)
    O.vol_get("/eval/v5/v4b", "results/eval_v5/v4b")
    O.sh(f"{O.WCPY} eval5/score_general.py base v3 v4 v4b", check=False)
    O.sh("python3 eval5/w2c_judge.py results/eval_v5/v4b/when2call.jsonl", check=False)
    O.sh("python3 eval5/report.py --models base,v3,v4,v4b --refs base,v3 --out results/eval_v5/report_v4b.json > results/eval_v5/report_v4b.txt 2>&1", check=False)
    st["finished"] = time.time(); O.save(); log("V4B FINISHED")
if __name__ == "__main__":
    try: main()
    except Exception:
        import traceback; log("ERROR", traceback.format_exc()[-1500:])
