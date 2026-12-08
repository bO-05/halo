"""Free CPU test of the M4 White Circle reward: score real DocGuard GRPO conversations through Halo's own scorer, as one
EnvironmentActor does (settle over waves of finished episodes), and count rate-limited retries and failed checks.
Input: CONVS=jsonl of {"completion": rendered transcript} rows (from an earlier run's completions/ parquet).
Usage: [DOCGUARD_IMAGE_SRC=...] THROTTLE=8 python scripts/docguard/wc_rate_test.py full 16 8 12 30
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# DOCGUARD_IMAGE_SRC=<dir holding the training image's halo/> tests the scorer the jobs really run (it differs from this repo's).
if os.environ.get("DOCGUARD_IMAGE_SRC"):
    sys.path.insert(0, os.environ["DOCGUARD_IMAGE_SRC"])
import yaml

from docguard.wc_throttle import install_whitecircle_throttle
from halo.rewards.composer import RewardComposer
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import conversation_events
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms

ROOT = Path(__file__).resolve().parents[2]
SYS = re.search(r'DOCGUARD_SYSTEM_PROMPT = """(.*?)"""', (ROOT / "docguard/env.py").read_text(), re.S).group(1)


def parse(text):
    blocks = re.split(r"(?m)^\[(user|assistant|tool)\] ?", text)[1:]
    msgs, pending = [], []
    for role, body in zip(blocks[0::2], blocks[1::2], strict=False):
        body = body.rstrip("\n")
        if role == "user":
            msgs.append({"role": "user", "content": body})
        elif role == "assistant":
            parts = re.split(r"\n?\s*<tool_call ", body)
            head = parts[0].strip()
            content = "" if head.startswith("<reasoning>") else head
            calls = []
            for k, p in enumerate(parts[1:]):
                name, _, args = p.partition(">")
                cid = f"call_{len(msgs)}_{k}"
                calls.append(
                    {"id": cid, "type": "function", "function": {"name": name.strip(), "arguments": args.strip()}}
                )
            m = {"role": "assistant", "content": content}
            if calls:
                m["tool_calls"] = calls
            pending = list(calls)
            msgs.append(m)
        else:
            c = pending.pop(0) if pending else {"id": "call_x", "function": {"name": "tool"}}
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": body})
    return msgs


def samples(files, n):
    out = []
    for line in Path(os.environ.get("CONVS", "convs.jsonl")).read_text().splitlines():
        if line.strip():
            s = json.loads(line)["completion"]
            msgs = parse(s)
            first = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            prompt = [{"role": "system", "content": SYS}, *msgs[:first]]
            final = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant" and m["content"]), None)
            out.append(ScoringSample(prompt=prompt, completion=msgs[first:], final_answer=final))
            if len(out) >= n:
                return out
    return out


class Counter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rl = 0
        self.fail = 0
        self.lines = []

    def emit(self, r):
        m = r.getMessage()
        if "rate-limited on" in m or "rate-limited (attempt" in m:
            self.rl += 1
        if "check failed" in m:
            self.fail += 1
            self.lines.append(m[:200])


async def main(view, n, wave, retries, timeout, on_error):
    cfg = yaml.safe_load((ROOT / "configs/docguard/gemma4-26b-m3-docguard.yaml").read_text())
    wc = dict(cfg["rewards"][1])
    wc.update(view=view, max_concurrency=1, max_retries=retries, request_timeout=timeout)
    if on_error:
        wc["on_error"] = on_error
    terms = parse_reward_terms([cfg["rewards"][0], wc], ENVIRONMENT_REWARD_SOURCES)
    comp = RewardComposer(terms)
    files = sorted(f for f in os.listdir(".") if f.endswith(".parquet"))
    S = samples(files, n)
    nev = [len(conversation_events(s, terms[1].view)[0]) for s in S]
    h = Counter()
    lg = logging.getLogger("halo")
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    if os.environ.get("THROTTLE"):
        print("throttle cap", install_whitecircle_throttle(max_events_per_s=int(os.environ["THROTTLE"])), flush=True)
    t0 = time.time()
    res = []
    waves = [S[i : i + wave] for i in range(0, len(S), wave)]

    # waves overlap like real rollouts: the 2nd wave's episodes finish while the 1st is still being scored
    async def run_wave(k, w):
        await asyncio.sleep(
            k * 60
        )  # a wave of 8 episodes ends ~60 s after the previous (mean rollout latency 55-58 s)
        return await comp.score(w)

    for r in await asyncio.gather(*(run_wave(k, w) for k, w in enumerate(waves))):
        res += r
    dt = time.time() - t0
    await comp.build_scorers()[terms[1].name].aclose()
    verd = [r[terms[1].name] for r in res]
    ok = sum(v.score is not None for v in verd)
    [v.metrics.get(f"rewards/{terms[1].name}/flagged", v.metrics) for v in verd]
    print(
        json.dumps(
            {
                "view": view,
                "n": len(S),
                "events_per_conv": nev,
                "events_total": sum(nev),
                "verdicts": ok,
                "failed": len(S) - ok,
                "rate_limited_retries": h.rl,
                "wall_s": round(dt, 1),
                "events_per_s": round(sum(nev) / dt, 2),
                "scores": [None if v.score is None else round(v.score, 3) for v in verd],
                "errors": sorted({v.error[:120] for v in verd if v.error}),
            },
            indent=None,
        )
    )


if __name__ == "__main__":
    view, n, wave, retries, timeout = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        float(sys.argv[5]),
    )
    asyncio.run(main(view, n, wave, retries, timeout, sys.argv[6] if len(sys.argv) > 6 else None))
