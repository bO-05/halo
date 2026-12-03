import os, re, sys, pathlib
ROOT = pathlib.Path("/workspace/halo-submission")
pats = {
 "nvapi": r"nvapi-[A-Za-z0-9_\-]{10,}", "openai/sk": r"\bsk-[A-Za-z0-9_\-]{16,}", "hf_token": r"\bhf_[A-Za-z0-9]{20,}", "github_pat": r"\bgh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}",
 "aws": r"\bAKIA[0-9A-Z]{16}\b", "modal": r"\b(ak|as)-[A-Za-z0-9]{16,}\b", "bearer": r"[Bb]earer\s+[A-Za-z0-9._\-]{20,}", "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
 "jwt": r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
 "assign": r"(?i)\b(api[_-]?key|secret|passwd|password|token)\b\s*[:=]\s*[\"'][A-Za-z0-9._\-/+]{20,}[\"']",
 "nebius_jwt_like": r"\bv1\.[A-Za-z0-9_\-]{30,}",
}
cre = {k: re.compile(v) for k, v in pats.items()}
# env / config secret VALUES (never printed)
vals = {}
for k, v in os.environ.items():
    if re.search(r"KEY|TOKEN|SECRET|PASSWORD|PASS|CREDENTIAL", k, re.I) and len(v) >= 8: vals[f"env:{k}"] = v
for f in ["~/.modal.toml", "~/.cache/huggingface/token", "~/.huggingface/token", "~/.config/gh/hosts.yml", "~/.git-credentials", "~/.netrc"]:
    p = pathlib.Path(os.path.expanduser(f))
    if p.exists():
        for m in re.finditer(r"[A-Za-z0-9_\-\.]{20,}", p.read_text(errors="ignore")): vals[f"file:{f}:{m.start()}"] = m.group(0)
print(f"{len(vals)} secret values loaded from env/config (not printed)")
skip_dirs = {".git"}
nfiles = nbytes = 0; hits = []
for p in ROOT.rglob("*"):
    if not p.is_file() or any(d in p.parts for d in skip_dirs): continue
    nfiles += 1; sz = p.stat().st_size; nbytes += sz
    if p.suffix == ".safetensors":  # scan only the JSON header (text) + a cheap raw check of values
        with open(p, "rb") as f: b = f.read(min(sz, 200000))
    else:
        b = p.read_bytes()
    t = b.decode("utf-8", "ignore")
    for k, r in cre.items():
        for m in r.finditer(t):
            hits.append((str(p.relative_to(ROOT)), k, t[:m.start()].count("\n") + 1, m.group(0)[:6] + "…"))
    for k, v in vals.items():
        if v in t: hits.append((str(p.relative_to(ROOT)), "VALUE:" + k.split(":")[1], 0, "<redacted>"))
print(f"scanned {nfiles} files, {nbytes/1e6:.0f} MB (working tree incl. hf_staging)")
for h in hits[:60]: print("HIT", *h)
print("TOTAL HITS", len(hits))
