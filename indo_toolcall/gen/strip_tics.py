"""Deterministic removal of overused fillers, careful not to touch must_include spans."""
import re

def _protect(text, must):
    slots = []
    low = text
    unused = list(must or [])
    # replace longest phrases first so short ones don't eat long ones
    for i, p in enumerate(sorted(unused, key=len, reverse=True)):
        if not p:
            continue
        pat = re.compile(re.escape(p), re.I)
        def repl(m, i=i, p=p):
            slots.append(m.group(0))
            return f"\x00{len(slots)-1}\x00"
        low = pat.sub(repl, low, count=1)  # one occurrence is enough for verbatim include
    return low, slots

def _restore(text, slots):
    for i, p in enumerate(slots):
        text = text.replace(f"\x00{i}\x00", p, 1)
    return text

def strip_tics(text, lang="id"):
    if not text:
        return text
    t = text
    t = re.sub(r"^\s*Bapak\s*/\s*Ibu\b[\s,.:]*", "", t, flags=re.I)
    fillers = r"asap|btw|plis|gmn|literally"
    if lang == "id":
        fillers += r"|please"
        t = re.sub(r"\b(ya\s+)?dong(\s+(ya|sih|please|plis))?\b", " ", t, flags=re.I)
        t = re.sub(r"\bsih\b", " ", t, flags=re.I)
    t = re.sub(r"(?:^|[\s,;:.]+)(?:" + fillers + r")\b", " ", t, flags=re.I)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",{2,}", ",", t)
    t = re.sub(r",\s*([,!?])", r"\1", t)
    t = re.sub(r",\s*\.", ".", t)
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"\s+([!?.,])", r"\1", t)
    t = re.sub(r"^[,.\s]+", "", t).strip()
    return t

def strip_preserving_must(text, must, lang="id"):
    protected, slots = _protect(text, must)
    cleaned = strip_tics(protected, lang)
    return _restore(cleaned, slots)
