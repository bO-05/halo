"""Fill the headline numbers into the docs: docs/src/*.md + docs/numbers.json -> docs/*.md.
Rerun after every new eval: edit numbers.json (or regenerate it), then `python indo_toolcall/docs/render_docs.py`.
Refuses to write a file that would keep an unfilled {{placeholder}}."""
import json, re, sys
from pathlib import Path
D = Path(__file__).resolve().parent
N = {k: v for k, v in json.load(open(D / "numbers.json")).items() if not k.startswith("_")}
bad = 0
for src in sorted((D / "src").glob("*.md")):
    t = src.read_text()
    out = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: str(N.get(m.group(1), m.group(0))), t)
    left = sorted(set(re.findall(r"\{\{([a-z0-9_]+)\}\}", out)))
    if left: print(f"{src.name}: unfilled {left}"); bad = 1; continue
    (D / src.name).write_text(out); print("wrote", src.name)
sys.exit(bad)
