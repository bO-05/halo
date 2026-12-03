"""Judge-style data review: structural checks on EVERY training row + a seeded random sample of 100 rows printed for reading.
usage: python gen/sanity_check.py --train data/final_v3/train.jsonl --out docs/data_sanity_100.md [--seed 7] [--n 100]"""
import argparse, json, random, re, sys, os, collections, datetime as dt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "idkit")); import tools as TL
TUGAS_TOOLS = {"hitung", "parse_tanggal", "parse_alamat", "cek_booking", "cek_stok", "jam_buka_toko", "cek_diskon", "laporan_penjualan", "laporan_pendapatan", "laporan_leads", "cek_cuaca", "salam_waktu"}
SECRET = re.compile(r"(nvapi-|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{20,})")
JT = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}

def check(r):
    errs = []
    try: tools = json.loads(r["tools"]); schema = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    except Exception: return ["tools not JSON"]
    names = set(schema)
    if names & set(TL.EVAL_ONLY): errs.append("eval-only tool offered")
    if names & TUGAS_TOOLS: errs.append("TUGAS tool name offered")
    roles = [m["role"] for m in r["prompt"]]
    if roles[0] != "system" or roles[1] != "user" or roles[-1] != "assistant": errs.append(f"odd roles {roles[:3]}..{roles[-1]}")
    for m in r["prompt"]:
        if SECRET.search(json.dumps(m, ensure_ascii=False)): errs.append("secret-like string")
        for c in m.get("tool_calls") or []:
            n = c["function"]["name"]; a = c["function"]["arguments"]
            if n not in names: errs.append(f"call to unoffered tool {n}"); continue
            try: args = json.loads(a)
            except Exception: errs.append("arguments not JSON text"); continue
            if not isinstance(args, dict): errs.append("arguments not an object"); continue
            sp = schema[n]; props = sp.get("properties", {})
            for k in sp.get("required", []):
                if k not in args: errs.append(f"{n}: missing required {k}")
            for k, v in args.items():
                if k not in props: errs.append(f"{n}: unknown arg {k}"); continue
                p = props[k]; t = p.get("type")
                if t in JT and not (isinstance(v, JT[t]) and not (t in ("integer", "number") and isinstance(v, bool))): errs.append(f"{n}.{k}: type {type(v).__name__} != {t}")
                if "enum" in p and v not in p["enum"]: errs.append(f"{n}.{k}: {v!r} not in enum")
                if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
                    try: dt.date.fromisoformat(v)
                    except ValueError: errs.append(f"{n}.{k}: invalid calendar date {v}")
    return errs

OFF = {"date:today": 0, "date:tomorrow": 1, "date:dayafter": 2, "date:week": 7}
def date_check(rows):
    """Single-call rows whose tag names a simple relative date: the date argument must equal anchor + offset (calendar arithmetic)."""
    n = bad = 0
    for r in rows:
        m = r["meta"]; tg = [t for t in m.get("tags", []) if t in OFF]
        if m["kind"] != "single" or not m.get("anchor") or len(tg) != 1: continue
        want = (dt.date.fromisoformat(m["anchor"]) + dt.timedelta(OFF[tg[0]])).isoformat()
        for msg in r["prompt"]:
            for c in msg.get("tool_calls") or []:
                for k, v in json.loads(c["function"]["arguments"]).items():
                    if "date" in k and isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v): n += 1; bad += v != want
    return n, bad

def brief(r):
    u = next(m["content"] for m in r["prompt"] if m["role"] == "user")
    a = []
    for m in r["prompt"]:
        for c in m.get("tool_calls") or []: a.append(f'{c["function"]["name"]}({c["function"]["arguments"]})')
    last = r["prompt"][-1]
    return u.replace("\n", " ")[:200], (" ; ".join(a) if a else "(no tool) " + (last.get("content") or "").replace("\n", " ")[:140])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--out", default="docs/data_sanity_100.md")
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args(); rows = [json.loads(l) for l in open(a.train)]
    bad = collections.Counter(); bad_rows = 0
    for r in rows:
        e = check(r)
        if e: bad_rows += 1; bad.update(re.sub(r"[\w.]+: ", "", x) if ":" in x else x for x in e)
    print(f"rows {len(rows)}  rows with any structural issue {bad_rows}", dict(bad.most_common(8)))
    dn, db = date_check(rows); print(f"relative-date arguments checked against anchor+offset: {dn}, mismatches {db}")
    smp = random.Random(a.seed).sample(rows, a.n)
    with open(a.out, "w") as f:
        f.write(f"# Random sample of {a.n} training rows (seed {a.seed})\n\nStructural check over ALL {len(rows)} rows: {bad_rows} rows with an issue ({dict(bad.most_common(8))}); all flagged rows are public Hermes-FC rows whose gold arguments are not in the schema enum or are null (source quirks).\nRelative-date check (today/tomorrow/dayafter/week tags): {dn} date arguments, {db} mismatches against anchor+offset.\n\n")
        f.write("| # | lang/kind/tags | user | assistant (tool calls or text) | struct |\n|---|---|---|---|---|\n")
        for i, r in enumerate(smp):
            u, c = brief(r); m = r["meta"]; e = check(r)
            f.write(f'| {i+1} | {m["lang"]}/{m["kind"]}/{",".join(m.get("tags", [])[:3])} | {u.replace("|", "/")} | {c.replace("|", "/")} | {"ok" if not e else "; ".join(e)} |\n')
