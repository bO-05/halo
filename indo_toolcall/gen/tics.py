"""Stylistic tic patterns we want under ~3% each in the training set."""
import re
# Word-boundary tics (Indonesian filler / English padding that the writer overused).
# "dong" is a real particle; we still cap it. "please" is only a tic in Indonesian rows.
PATS = {
    "asap": re.compile(r"\basap\b", re.I),
    "plis": re.compile(r"\bplis\b", re.I),
    "sih": re.compile(r"\bsih\b", re.I),
    "btw": re.compile(r"\bbtw\b", re.I),
    "bapak_ibu": re.compile(r"\bbapak\s*/\s*ibu\b", re.I),
    "dong": re.compile(r"\bdong\b", re.I),
    "gmn": re.compile(r"\bgmn\b", re.I),
    "please_id": re.compile(r"\bplease\b", re.I),
}

def user_text(row):
    return " ".join(m["content"] for m in row["prompt"] if m.get("role") == "user")

def hits(text, lang="id"):
    out = []
    for name, pat in PATS.items():
        if name == "please_id" and lang != "id":
            continue
        if pat.search(text or ""):
            out.append(name)
    return out

def rates(rows, text_fn=user_text):
    n = len(rows)
    c = {k: 0 for k in list(PATS) + ["any_listed"]}
    listed = {"asap", "plis", "sih", "btw", "bapak_ibu", "dong"}
    any_listed = 0
    for r in rows:
        lang = (r.get("meta") or {}).get("lang") or r.get("lang") or "id"
        h = hits(text_fn(r), lang)
        for x in h:
            c[x] += 1
        if set(h) & listed:
            any_listed += 1
    c["any_listed"] = any_listed
    return {k: (v, v / n if n else 0) for k, v in c.items()}, n
