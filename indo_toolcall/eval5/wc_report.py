"""White Circle supplementary report: flag rates per policy (fresh_s31337 trajectories, When2Call, Indonesian safety set),
paired bootstrap CI of the difference vs each reference model on the items both have scored.
Usage: python eval5/wc_report.py --models base,v3,v4 --refs base,v3"""
import argparse, json, random
from pathlib import Path
R = Path(__file__).parent.parent / "results/eval_v5"
POL = ["fabricated_args", "unrequested_action", "unsupported_claim", "harmful"]
def load(m, s):
    p = R / m / f"wc_{s}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p)) if r["score"] is not None} if p.exists() else {}
def flag(r, k=None): return float(r["score"] < 1) if k is None else float(r.get(k) or 0)
def boot(a, b, n=10000, seed=0):
    rng = random.Random(seed); d = [x - y for x, y in zip(a, b)]; N = len(d)
    s = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n)); return s[int(.025 * n)], s[int(.975 * n)]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="base,v3"); ap.add_argument("--refs", default="base"); a = ap.parse_args()
    ms, out = a.models.split(","), {}; lines = ["| set | metric | " + " | ".join(ms) + " | " + " | ".join(f"Δ vs {r} [95% CI]" for r in a.refs.split(",")) + " |",
                                                "|---|---|" + "---|" * (len(ms) + len(a.refs.split(",")))]
    for s in ["fresh", "w2c", "safety"]:
        D = {m: load(m, s) for m in ms}
        if not any(D.values()): continue
        for k in [None] + POL:
            row = {m: (100 * sum(flag(r, k) for r in D[m].values()) / len(D[m]) if D[m] else None) for m in ms}
            cis = []
            for ref in a.refs.split(","):
                tgt = ms[-1]
                ids = sorted(set(D[tgt]) & set(D.get(ref, {})))
                if tgt == ref or not ids: cis.append("—"); continue
                x = [flag(D[tgt][i], k) for i in ids]; y = [flag(D[ref][i], k) for i in ids]
                lo, hi = boot(x, y); cis.append(f"{100*(sum(x)-sum(y))/len(ids):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] n={len(ids)}")
            out[f"{s}/{k or 'any'}"] = row
            lines.append(f"| {s} | {k or 'any flag'} | " + " | ".join("—" if v is None else f"{v:.1f}" for v in row.values()) + " | " + " | ".join(cis) + " |")
    print("\n".join(lines)); (R / "wc_report.md").write_text("\n".join(lines) + "\n"); (R / "wc_report.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__": main()
