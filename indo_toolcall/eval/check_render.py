"""Load the exported jsonl with `datasets` (as Halo does), parse JSON-text args/tools, and render with the Qwen3-4B-Instruct-2507 chat template."""
import json, sys
from datasets import load_dataset
from transformers import AutoTokenizer
ds = load_dataset("json", data_files=sys.argv[1], split="train")
print(ds.features)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
lens = []
for i, r in enumerate(ds):
    msgs = []
    for m in r["prompt"]:
        m = {k: v for k, v in m.items() if v is not None}
        for c in m.get("tool_calls") or []: c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        msgs.append(m)
    txt = tok.apply_chat_template(msgs, tools=json.loads(r["tools"]), tokenize=False)
    lens.append(len(tok(txt)["input_ids"]))
    if i in (0, 3): print(txt[-900:], "\n-----")
import statistics; print("rows", len(lens), "tokens mean", statistics.mean(lens), "max", max(lens))
