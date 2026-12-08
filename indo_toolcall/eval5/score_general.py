"""Score HumanEval (pass@1, greedy, exec in subprocess with timeout) and IFEval (strict/loose prompt+instruction level)
from results/eval_v5/<model>/{humaneval,ifeval}.jsonl. Usage: python eval5/score_general.py base v3 v4"""
import json, re, subprocess, sys, tempfile, os
from pathlib import Path
R = Path(__file__).parent.parent; sys.path.insert(0, str(Path(__file__).parent / "ifeval_lib"))
HE = {json.loads(l)["task_id"]: json.loads(l) for l in open(R / "heval/regression/humaneval164.jsonl")}
IF = {str(json.loads(l)["key"]): json.loads(l) for l in open(R / "heval/regression/ifeval541.jsonl")}
def he_ok(it, out):
    m = re.findall(r"```(?:python)?\n(.*?)```", out, re.S); code = m[0] if m else out
    imports = "\n".join(l for l in it["prompt"].splitlines() if l.startswith(("import ", "from ")))
    if f"def {it['entry_point']}" not in code: code = it["prompt"] + code
    prog = imports + "\n" + code + "\n\n" + it["test"] + f"\ncheck({it['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f: f.write(prog)
    try: return subprocess.run([sys.executable, f.name], capture_output=True, timeout=15).returncode == 0
    except subprocess.TimeoutExpired: return False
    finally: os.unlink(f.name)
def main(models):
    import lm_utils as U
    res = {}
    for m in models:
        d = R / "results/eval_v5" / m; r = {}
        if (d / "humaneval.jsonl").exists():
            rows = {json.loads(l)["id"]: json.loads(l) for l in open(d / "humaneval.jsonl")}
            ok = {k: he_ok(HE[k], v["out"]) for k, v in rows.items()}
            r["humaneval_pass1"] = round(100 * sum(ok.values()) / len(HE), 2); r["humaneval_n"] = len(rows)
            (d / "humaneval_scored.json").write_text(json.dumps(ok))
        if (d / "ifeval.jsonl").exists():
            rows = {json.loads(l)["id"]: json.loads(l) for l in open(d / "ifeval.jsonl")}
            ps = pl = 0; ins = inl = ni = 0; per = {}
            for k, v in rows.items():
                doc = IF[k]; out = U.process_results(doc, [v["response"]])
                ps += out["prompt_level_strict_acc"]; pl += out["prompt_level_loose_acc"]
                ins += sum(out["inst_level_strict_acc"]); inl += sum(out["inst_level_loose_acc"]); ni += len(out["inst_level_strict_acc"])
                per[k] = bool(out["prompt_level_strict_acc"])
            r.update(ifeval_prompt_strict=round(100 * ps / len(rows), 2), ifeval_prompt_loose=round(100 * pl / len(rows), 2),
                     ifeval_inst_strict=round(100 * ins / ni, 2), ifeval_inst_loose=round(100 * inl / ni, 2), ifeval_n=len(rows))
            (d / "ifeval_scored.json").write_text(json.dumps(per))
        res[m] = r; print(m, r, flush=True)
    return res
if __name__ == "__main__": main(sys.argv[1:])
