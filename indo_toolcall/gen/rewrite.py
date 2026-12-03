"""Rewrite tic-heavy user turns, keeping code-computed gold labels.
Resumable: appends to data/rewrite_v2/candidates.jsonl; skipped sids already present.
usage: python gen/rewrite.py --workers 32 --out data/rewrite_v2
"""
import argparse, json, os, re, sys, random, collections
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "idkit"))
import nebius, tools as TL
from score import score_item
from tics import hits, user_text
from strip_tics import strip_preserving_must
from generate import verify, mock, run_checker, judge, build_row, WRITER, DATE_TIME_WORDS

REWRITE_SYS = """You rewrite user messages for a personal-assistant app used in Indonesia.
For each item, write ONE new user message that makes the SAME request.
Rules:
- Language exactly as specified (Indonesian or English).
- Sound like a real person: vary openings and sentence shape across the batch. Formal can use "Mohon", "Tolong", "Saya ingin"; casual can use "aku", "ya", short clauses. Do not reuse the same opening in the batch.
- Include EVERY phrase in must_include verbatim — same spelling, digits, punctuation and capitalisation. Never translate, abbreviate, or reformat them.
- Do NOT add any other numbers, amounts, dates, times, day names, or times of day (no pagi/siang/sore/malam, morning, tonight) unless they already appear inside a must_include phrase.
- Do NOT use any of these fillers, even once: asap, plis, sih, btw, literally, gmn, "Bapak/Ibu" or "Bapak / Ibu" as a greeting or opener, and "dong" / "ya dong" / "dong ya" / "dong sih" as padding. Write natural casual Indonesian without those tics.
- For no-tool items you MUST also write "assistant": a short helpful reply in the same language, also without those fillers.
- For saved-contact requests, refer to the person only by the given name (do not invent a number or account).
Return JSON: {"items": [{"sid": <int>, "user": "...", "assistant": "..." (only for no-tool)}]}"""

LISTED = {"asap", "plis", "sih", "btw", "bapak_ibu", "dong"}

def load_index():
    idx = {}
    for shard in ("data/main", "data/main_b", "data/main_c"):
        for line in open(os.path.join(ROOT, shard, "candidates.jsonl")):
            rec = json.loads(line)
            if rec.get("status") != "kept":
                continue
            idx[rec["sid"]] = rec
    return idx

def load_final():
    rows = []
    for split, path in (("train", "data/final_v1/train.jsonl"), ("validation", "data/final_v1/validation.jsonl")):
        for line in open(os.path.join(ROOT, path)):
            r = json.loads(line)
            r["_split"] = split
            rows.append(r)
    return rows

def needs_rewrite(row):
    lang = row["meta"]["lang"]
    return bool(set(hits(user_text(row), lang)) & (LISTED | ({"please_id", "gmn"} if lang == "id" else set())))

def writer_batch(batch, seed):
    payload = []
    for rec in batch:
        spec = rec["spec"]
        payload.append({
            "sid": spec["sid"] if "sid" in spec else rec["sid"],
            "language": "Indonesian" if rec["lang"] == "id" else "English",
            "original": rec["old_user"],
            "request": rec["intent"],
            "must_include": rec["must"],
            "no_tool": rec["kind"] == "notool",
        })
    r = nebius.chat(WRITER, [{"role": "system", "content": REWRITE_SYS},
                             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    tag="rewrite_writer", temperature=0.8, max_tokens=3500, seed=seed,
                    response_format={"type": "json_object"})
    try:
        return {int(x["sid"]): x for x in json.loads(r["choices"][0]["message"]["content"])["items"]}
    except Exception:
        return {}

def process(rec, written, seed):
    spec = rec["spec"]
    sid = rec["sid"]
    user = (written or {}).get("user") or ""
    assistant = (written or {}).get("assistant") or ""
    # For tool rows, keep the original assistant (there isn't one in the user rewrite);
    # for no-tool, require a new assistant (or fall back to the existing one if clean).
    if rec["kind"] == "notool" and not assistant.strip():
        assistant = rec["old_assistant"]
    user = strip_preserving_must(user, rec["must"], rec["lang"])
    if rec["kind"] == "notool" and assistant:
        assistant = strip_preserving_must(assistant, [], rec["lang"])
    out = {"sid": sid, "old_user": rec["old_user"], "user": user, "assistant": assistant, "kind": rec["kind"], "lang": rec["lang"]}
    v = verify(spec, user)
    if rec["kind"] == "notool" and not (assistant or "").strip():
        v = v or "no_assistant"
    # reject if tics remain
    tic = hits(user, rec["lang"])
    if set(tic) & (LISTED | ({"please_id", "gmn"} if rec["lang"] == "id" else set())):
        v = v or "tics_remain:" + ",".join(tic)
    if rec["kind"] == "notool" and hits(assistant, rec["lang"]):
        v = v or "assistant_tics"
    if v:
        out.update(status="rejected_verifier", reason=v)
        return out
    system = rec["system"]
    out["system"] = system
    try:
        calls, final = run_checker(spec, system, user)
    except nebius.BudgetExceeded:
        raise
    out["checker_calls"] = calls
    item = {"expected": [(c["tool"], c["spec"]) for c in spec["calls"]]}
    sc = score_item(item, calls, 0, final or "x")
    if sc["success"]:
        out.update(status="kept", verdict="checker_agrees")
    elif rec["kind"] == "notool":
        out.update(status="rejected_checker", reason="checker_called_tool")
    else:
        j = judge(spec, system, user, spec["calls"], calls)
        out["judge"] = j
        out.update(status="kept" if j.get("proposed_correct") is True else "rejected_judge",
                   verdict="judge_" + str(j.get("proposed_correct")))
    if out["status"] == "kept":
        # Rebuild the Halo row with the new user (and new no-tool assistant), same gold calls/system/tools.
        fake_spec = {**spec, "kind": rec["kind"], "calls": spec["calls"], "contact": spec.get("contact"), "tools": rec["tools_names"]}
        row = {
            "prompt": build_row(fake_spec, system, user, assistant),
            "tools": [TL.T[t] for t in rec["tools_names"]],
            "meta": {**rec["meta"], "writer": "rewrite:" + WRITER, "verdict": out["verdict"],
                     "rewritten": True, "old_tics": rec["old_tics"]},
        }
        out["row"] = row
    return out

def pack(row, cand):
    spec = cand["spec"]
    # verify() expects spec["must"] and spec["kind"]
    spec = {**spec, "must": spec["must"], "kind": spec["kind"], "sid": cand["sid"]}
    system = next(m["content"] for m in row["prompt"] if m["role"] == "system")
    old_asst = ""
    if spec["kind"] == "notool":
        asst = [m for m in row["prompt"] if m["role"] == "assistant"]
        old_asst = asst[-1]["content"] if asst else ""
    tools_names = [t["function"]["name"] for t in json.loads(row["tools"])] if isinstance(row["tools"], str) else [t["function"]["name"] for t in row["tools"]]
    return {
        "sid": cand["sid"], "spec": spec, "lang": spec["lang"], "kind": spec["kind"],
        "must": spec["must"], "intent": spec["intent"], "tools_names": tools_names,
        "system": system, "old_user": user_text(row), "old_assistant": old_asst,
        "old_tics": hits(user_text(row), spec["lang"]), "meta": row["meta"],
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rewrite_v2")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = load_index()
    todo = []
    for row in load_final():
        if not needs_rewrite(row):
            continue
        todo.append(pack(row, idx[row["meta"]["sid"]]))
    if a.limit:
        todo = todo[: a.limit]
    cand_path = os.path.join(a.out, "candidates.jsonl")
    done = set()
    if os.path.exists(cand_path):
        done = {json.loads(l)["sid"] for l in open(cand_path) if l.strip()}
    todo = [t for t in todo if t["sid"] not in done]
    print(f"rewrite todo {len(todo)} already {len(done)} spent ${nebius.total():.3f}", flush=True)
    # language-homogeneous batches of 8
    todo = sorted(todo, key=lambda t: (t["lang"], t["sid"]))
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    stats = collections.Counter()
    def do_batch(b):
        try:
            ws = writer_batch(b, a.seed * 7919 + b[0]["sid"])
        except nebius.BudgetExceeded:
            raise
        except Exception as e:
            ws = {}
            print("writer_fail", type(e).__name__, str(e)[:200], flush=True)
        out = []
        for rec in b:
            try:
                out.append(process(rec, ws.get(rec["sid"]), a.seed))
            except nebius.BudgetExceeded:
                raise
            except Exception as e:
                out.append({"sid": rec["sid"], "status": "error", "reason": str(e)[:240], "old_user": rec["old_user"]})
        return out
    with ThreadPoolExecutor(a.workers) as ex, open(cand_path, "a") as f:
        try:
            for recs in ex.map(do_batch, batches):
                for rec in recs:
                    # don't write the bulky gold tools twice; row is enough when kept
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats[rec["status"]] += 1
                f.flush()
                n = sum(stats.values())
                if n % 200 < 8:
                    print(dict(stats), f"${nebius.total():.3f}", flush=True)
                    json.dump({"stats": dict(stats), "spent": nebius.total()}, open(os.path.join(a.out, "progress.json"), "w"))
        except nebius.BudgetExceeded as e:
            print("BUDGET STOP", e, flush=True)
    kept_path = os.path.join(a.out, "kept.jsonl")
    with open(kept_path, "w") as g:
        for line in open(cand_path):
            rec = json.loads(line)
            if rec.get("status") == "kept" and rec.get("row"):
                g.write(json.dumps(rec["row"], ensure_ascii=False) + "\n")
    print("final", dict(stats), f"spent ${nebius.total():.3f}", flush=True)
    json.dump({"stats": dict(stats), "spent": nebius.total(), "done": True}, open(os.path.join(a.out, "progress.json"), "w"))
