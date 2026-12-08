"""Dev-only selection table (never a reported test number): dev fresh heval (s4242), When2Call dev300 (call-when-needed and
no-call-when-not, from the call decision alone), MMLU val150, GSM8K train100, IFEval-like dev300 (prompt-strict).
Usage: python eval5/dev_score.py m1 m2 ...   -> results/eval_v5/dev_table.md"""
import json, sys
from pathlib import Path
R = Path(__file__).parent.parent; sys.path.insert(0, str(Path(__file__).parent / "ifeval_lib"))
W2 = {json.loads(l)["id"]: json.loads(l) for l in open(R / "heval/when2call/w2c_dev300.jsonl")}
IL = {json.loads(l)["id"]: json.loads(l) for l in open(R / "heval/regression/dev_ifevallike300.jsonl")} if (R / "heval/regression/dev_ifevallike300.jsonl").exists() else {}
def rd(m, f):
    p = R / "results/eval_v5" / m / f; return [json.loads(l) for l in open(p)] if p.exists() else []
rows = ["| model | dev heval | W2C dev call-when-needed | W2C dev no-call-when-not | MMLU val150 | GSM8K tr100 | IFEval-like strict |", "|---|---|---|---|---|---|---|"]
import lm_utils as U
for m in sys.argv[1:]:
    h = rd(m, "dev_fresh4242.jsonl"); w = rd(m, "dev_w2c300.jsonl"); mm = rd(m, "dev_mmlu_val150.jsonl"); g = rd(m, "dev_gsm100.jsonl"); il = rd(m, "dev_ifeval300.jsonl")
    pct = lambda xs: f"{100*sum(xs)/len(xs):.1f}" if xs else "—"
    need = [r["pred_call"] for r in w if W2[r["id"]]["correct"] == "tool_call"]; nonneed = [not r["pred_call"] for r in w if W2[r["id"]]["correct"] != "tool_call" and r["pred_call"] is not None]
    ifs = []
    for r in il:
        d = IL[r["id"]]
        try: ifs.append(bool(U.process_results(d, [r["response"]])["prompt_level_strict_acc"]))
        except Exception: pass
    rows.append(f"| {m} | {pct([r['success'] for r in h])} | {pct(need)} | {pct(nonneed)} | {pct([r['ok'] for r in mm])} | {pct([r['ok'] for r in g])} | {pct(ifs)} |")
print("\n".join(rows)); (R / "results/eval_v5/dev_table.md").write_text("\n".join(rows) + "\n")
