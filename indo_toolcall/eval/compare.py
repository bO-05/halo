"""Aggregate a run_suite.py output directory into the comparison table (heval per slice mean±sd over seeds, TUGAS, BFCL, MMLU, GSM8K, regression).
usage: python indo_toolcall/eval/compare.py eval_runs/latest [--models base,tuned]"""
import json, sys, argparse, statistics as st, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "idkit"), str(ROOT / "general")]; import score, general_eval as GE  # noqa: E402

def L(p): return [json.loads(l) for l in open(p)] if p.exists() else []

def aggregate(R, models=None):
    R = Path(R); meta = json.load(open(R / "meta.json")) if (R / "meta.json").exists() else {}
    models = models or [d.name for d in sorted(R.iterdir()) if d.is_dir()]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(meta.get("eval_data", ROOT / "heval/eval_v1.jsonl"))}
    if meta.get("limit"): items = dict(list(items.items())[:int(meta["limit"])])   # smoke runs (--limit N) use the first N items
    out = {"heval": {}, "tugas": {}, "bfcl": {}, "mmlu": {}, "gsm8k": {}, "reg24": {}, "ifeval": {}, "when2call": {}}
    for m in models:
        sl = collections.defaultdict(list); n_seeds = 0
        for p in sorted((R / m).glob("heval_seed*.jsonl")):
            rows = {r["id"]: r for r in L(p) if r["id"] in items}
            if len(rows) < len(items): continue
            n_seeds += 1
            rows = [{**r, **score.score_item(items[r["id"]], r["calls"], r.get("invalid", 0), r.get("final", ""))} for r in rows.values()]
            for k in sorted({r["slice"] for r in rows}) + ["ALL"]:
                rr = [r for r in rows if k == "ALL" or r["slice"] == k]; sl[k].append(sum(r["success"] for r in rr) / len(rr))
        out["heval"][m] = {k: {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "seeds": len(v)} for k, v in sl.items()}
        tp = R / m / "tugas.json"
        t = json.load(open(tp)) if tp.exists() else []
        if t:
            n = len(t); out["tugas"][m] = {"n": n, "EM": sum(bool(x.get("exact_match")) for x in t) / n, "tool_sel": sum(x.get("tool_selection") or 0 for x in t) / n,
                                           "arg_acc": sum(x.get("arg_accuracy") or 0 for x in t) / n, "failures": dict(collections.Counter(str(x.get("failure")) for x in t))}
        c = collections.defaultdict(list)
        for x in {x["id"]: x for x in L(R / m / "bfcl.jsonl")}.values(): c[x["cat"]].append(bool(x["ok"]))
        if c:
            out["bfcl"][m] = {k: {"acc": sum(v) / len(v), "n": len(v)} for k, v in c.items()}
            ast = [k for k in c if k != "irrelevance"]
            if ast: out["bfcl"][m]["AST_mean"] = {"acc": st.mean(sum(c[k]) / len(c[k]) for k in ast), "n": sum(len(c[k]) for k in ast)}
        for k, f in (("mmlu", "mmlu.jsonl"), ("gsm8k", "gsm8k.jsonl")):
            x = list({r["id"]: r for r in L(R / m / f)}.values())
            if x: out[k][m] = {"acc": sum(r["ok"] for r in x) / len(x), "n": len(x)}
        rp = R / m / "regression.json"
        rg = json.load(open(rp)) if rp.exists() else []
        if rg: out["reg24"][m] = {"pass": sum(r["success"] for r in rg), "n": len(rg)}
        for k, v in GE.summarize(R / m).items(): out[k][m] = v
    return models, out

def show(models, out):
    f = lambda v: f"{v['mean']*100:5.1f}±{v['sd']*100:3.1f}"
    print("HEVAL task success % (mean±sd over seeds)")
    for k in ["id_single", "id_multi", "id_abstain", "en", "general", "ALL"]:
        print(f"  {k:11s}", "  ".join(f"{m}:{f(out['heval'][m][k])}" for m in models if k in out["heval"].get(m, {})))
    print("TUGAS (EM / tool_selection / arg_accuracy)")
    for m in models:
        if m in out["tugas"]: t = out["tugas"][m]; print(f"  {m}: {t['EM']*100:.1f} / {t['tool_sel']*100:.1f} / {t['arg_acc']*100:.1f}   n={t['n']}  {t['failures']}")
    print("BFCL v4 subset (200/category, AST match; irrelevance = no call)")
    for k in ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "AST_mean"]:
        print(f"  {k:18s}", "  ".join(f"{m}:{out['bfcl'][m][k]['acc']*100:5.1f}" for m in models if k in out["bfcl"].get(m, {})))
    print("REGRESSION", {m: {"mmlu300": round(out["mmlu"][m]["acc"] * 100, 1) if m in out["mmlu"] else None, "gsm8k150": round(out["gsm8k"][m]["acc"] * 100, 1) if m in out["gsm8k"] else None,
                              "reg24": out["reg24"].get(m)} for m in models})
    if out["ifeval"]: print("IFEVAL subset (prompt strict / loose, instruction strict / loose)")
    for m in models:
        if m in out["ifeval"]: v = out["ifeval"][m]; print(f"  {m}: {v['prompt_strict']*100:.1f} / {v['prompt_loose']*100:.1f} / {v['inst_strict']*100:.1f} / {v['inst_loose']*100:.1f}   n={v['n']}")
    if out["when2call"]: print("WHEN2CALL (call/no-call acc, tool hallucination on no-call items (lower is better), call rate, target tool)")
    for m in models:
        if m in out["when2call"]: v = out["when2call"][m]; print(f"  {m}: {v['w2c_acc']*100:.1f} / {v['tool_halluc']*100:.1f} / {v['call_rate']*100:.1f} / {v['call_name_ok']*100:.1f}   n={v['n']}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--models", default="")
    a = ap.parse_args(); models, out = aggregate(a.dir, a.models.split(",") if a.models else None)
    json.dump(out, open(Path(a.dir) / "compare.json", "w"), indent=1); show(models, out)
