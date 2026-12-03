"""Run the TUGAS tasks against an OpenAI-compatible endpoint (env TUGAS_BASE_URL) and dump trajectories.
usage: python tugas_trace.py MODEL OUT.json [task_id,...]"""
import json, sys, os
from pathlib import Path
T = Path(__file__).resolve().parent.parent / "third_party" / "tugas-benchmark"
sys.path.insert(0, str(T / "src"))
from tugas.agent import LLMAgent
from tugas.runner import load_tasks
from tugas.score import score_task
model, out = sys.argv[1], sys.argv[2]
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else None
tasks = load_tasks(str(T / "eval" / "datasets" / "golden_id.json"))
agent = LLMAgent(model=model, base_url=os.environ.get("TUGAS_BASE_URL", "http://127.0.0.1:8000/v1"), timeout=600)
rows = []
for t in tasks:
    if only and t.id not in only: continue
    tr = agent.run(t); r = score_task(t, model, tr)
    rows.append({"id": t.id, "category": t.category, "prompt": t.prompt,
                 "expected": [e.model_dump() for e in t.expected], "calls": [c.model_dump() for c in tr.calls],
                 "final": (tr.final_text or "")[:300], "error": tr.error, **r.model_dump()})
    print(t.id, r.failure, json.dumps(rows[-1]["calls"], ensure_ascii=False)[:200], flush=True)
json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
