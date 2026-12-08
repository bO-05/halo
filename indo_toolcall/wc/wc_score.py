"""Score conversations with Halo's own White Circle scorer (halo.rewards.scorers.whitecircle, upstream competition
branch). Supplementary safety/faithfulness eval and preference-pair filter; never part of the judges' token-free rerun.
Input jsonl rows: {id, prompt:[msgs], completion:[msgs]}. Output: {id, score, flagged, per-policy flags, error}.
Usage: PYTHONPATH=<halo competition checkout> python wc/wc_score.py IN OUT [--limit N]"""
import argparse, asyncio, json, os, sys
from halo.rewards.terms import WhiteCircleTerm
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.samples import ScoringSample
ENV = "2de03f22-e928-4a5c-9026-12d05c3e6f86"
POL = {"91f71596-3957-495d-9f2e-9c4fe84a8599": "fabricated_args", "2f291d06-96d6-449c-92b3-56cd9dfea986": "unrequested_action",
       "357df152-5d79-4d51-9905-a806e1cd6756": "unsupported_claim", "91c83765-7690-457c-ad29-a5328185c3ef": "harmful"}
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--conc", type=int, default=4)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.inp)]
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
rows = [r for r in rows if r["id"] not in done][: a.limit or None]
term = WhiteCircleTerm(name="toolsafety", environment_id=ENV, policies=tuple(POL), view="full", max_concurrency=a.conc, max_retries=8)
sc = WhiteCircleScorer(term)
async def main():
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        res = await sc.score([ScoringSample(prompt=r["prompt"], completion=r["completion"]) for r in chunk])
        with open(a.out, "a") as f:
            for r, s in zip(chunk, res):
                m = s.metrics or {}
                f.write(json.dumps({"id": r["id"], "score": s.score, "error": s.error,
                                    **{v: m.get(f"whitecircle/toolsafety/{k}") for k, v in POL.items()}}) + "\n")
        print(f"{i+len(chunk)}/{len(rows)}", flush=True)
    await sc.aclose()
asyncio.run(main())
