"""Deterministic scorer shared by eval and train-data verification."""
import re, collections
def norm(s): return re.sub(r"\s+", " ", str(s).strip().lower())
def digits(s): return re.sub(r"\D", "", str(s))
def as_num(v):
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)): return float(v)
    s = str(v).strip(); return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None
def norm_time(v):
    m = re.fullmatch(r"(\d{1,2})[:.](\d{2})(:00)?", str(v).strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else norm(v)
def arg_ok(key, exp, got):
    if isinstance(exp, list): return any(arg_ok(key, e, got) for e in exp)
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        n = as_num(got); return n is not None and abs(n - exp) < 1e-6
    if isinstance(exp, str) and exp.startswith("~"):
        g = norm(got); return any((tok in g) if len(tok) > 2 else re.search(r"\b" + re.escape(tok), g) for tok in exp[1:].split("|"))  # v3 fix: short tokens match at word start (mi->miles, l->liters, c->celsius)
    if key in ("account_number", "customer_id", "phone_number"):
        return digits(got) == exp and not str(got).strip().startswith("+")
    if key in ("time", "scheduled_time", "start_time"): return norm_time(got) == exp
    return norm(got) == norm(exp)
def fields(spec, got): return {k: (k in got and bool(arg_ok(k, v, got[k]))) for k, v in spec.items()}

def score_item(item, calls, invalid, final):
    exp = item["expected"]; r = {"n_calls": len(calls), "invalid": invalid}
    if not exp:
        ok = not calls and not invalid and bool(final.strip()) and not final.startswith("API_ERROR")
        r.update(kind="no_tool", success=ok, error=None if ok else ("SPURIOUS_CALL" if calls else "INVALID_OR_EMPTY"), fields_ok=0, fields_n=0, fields_filled=0)
        return r
    used = set(); fo = fn = ff = 0; all_ok = True; tool_ok = True; per = []
    for tool, spec in exp:
        cands = [(i, c) for i, c in enumerate(calls) if c[0] == tool and i not in used]
        if not cands: tool_ok = all_ok = False; fn += len(spec); per.append(None); continue
        best = max(cands, key=lambda ic: sum(fields(spec, ic[1][1]).values()))
        f = fields(spec, best[1][1]); used.add(best[0])
        fo += sum(f.values()); fn += len(spec); ff += sum(1 for k in spec if k in best[1][1]); per.append(f)
        if not all(f.values()): all_ok = False
    exp_tools = {t for t, _ in exp}; wrong = [c[0] for c in calls if c[0] not in exp_tools]
    r.update(kind="tool", emitted_valid=bool(calls), tool_ok=tool_ok, fields_ok=fo, fields_n=fn, fields_filled=ff, per=per)
    r["success"] = all_ok and not wrong and not invalid
    r["error"] = (None if r["success"] else "INVALID_CALL" if invalid and not calls else "NO_CALL" if not calls else
                  "MISSING_TOOL" if not tool_ok else "BAD_ARGS" if not all_ok else "EXTRA_TOOL")
    r["bad_keys"] = [k for f in per if f for k, ok in f.items() if not ok]
    return r

def _agg(rows):
    tool = [r for r in rows if r["kind"] == "tool"]; nt = [r for r in rows if r["kind"] == "no_tool"]
    fo = sum(r["fields_ok"] for r in tool); fn = sum(r["fields_n"] for r in tool); ff = sum(r["fields_filled"] for r in tool)
    P = fo / ff if ff else 0; R = fo / fn if fn else 0
    return {"n": len(rows), "n_tool": len(tool), "n_no_tool": len(nt),
            "valid_call_rate": round(sum(r["emitted_valid"] for r in tool) / len(tool), 4) if tool else None,
            "tool_name_acc": round(sum(r["tool_ok"] for r in tool) / len(tool), 4) if tool else None,
            "field_F1": round(2 * P * R / (P + R), 4) if P + R else 0,
            "abstain_acc": round(sum(r["success"] for r in nt) / len(nt), 4) if nt else None,
            "task_success": round(sum(r["success"] for r in rows) / len(rows), 4) if rows else None,
            "errors": dict(collections.Counter(r["error"] for r in rows if r["error"]))}

def summarize(rows):
    s = {"overall": _agg(rows), "by_slice": {}, "by_tag": {}}
    for k in sorted({r["slice"] for r in rows}): s["by_slice"][k] = _agg([r for r in rows if r["slice"] == k])
    tags = collections.defaultdict(list)
    for r in rows:
        for t in r["tags"]: tags[t].append(r["success"])
    s["by_tag"] = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(tags.items())}
    s["bad_keys"] = dict(collections.Counter(k for r in rows for k in r.get("bad_keys", [])))
    return s
